"""Clean the generated code-repair SFT/DPO datasets before training.

Rules
-----
SFT  (sft_code.jsonl -> sft_code_clean.jsonl)
  * keep only records whose repair actually worked (metadata.success_after == True)
  * drop records whose final assistant turn is not valid repair-schema JSON
    (must have diagnosis/repair_type/patches and at least one non-empty diff)
  * SCRUB telegraphing inline comments (e.g. `# BUG: ...`, `# hide tools (wrong
    schema)`) from BOTH the provided source (`relevant_harness_files`) and the
    diff lines, so the model can't cheat by grepping for the planted-bug marker.
    Applied identically to source + diff, and line counts are preserved, so the
    unified diffs still apply.
  * drop exact duplicates (by message signature)

DPO  (dpo_code.jsonl -> dpo_code_clean.jsonl)
  * require `chosen` to be valid repair JSON with a non-empty diff
  * require chosen != rejected
  * same comment scrubbing as SFT (prompt source files + chosen/rejected diffs)
  * drop exact duplicates (by prompt+chosen+rejected signature)

Usage
-----
    python -m gauntlet_tau_harness.repair_data.clean_code_dataset \
        --dir gauntlet_tau_harness/data/training
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

REQUIRED_KEYS = {"diagnosis", "repair_type", "patches"}

# Comments containing any of these (case-insensitive) point a model straight at
# the planted defect. We strip the whole `#...` comment when it matches one.
# Stripping a comment is functionally harmless (real inference inputs won't carry
# these hints anyway), so erring toward over-stripping is safe.
TELEGRAPH_KW = (
    "bug", "fixme", "todo", "hack", "broken", "wrong", "hide tool",
    "ignoring", "ignore the", "deliberate", "naive", "intention",
    "should be", "do not ", "don't", "incorrect", "never surfac",
    "never store", "never expose", "dropped", "not exposed", "not surfaced",
)


def _strip_comment(code: str) -> str:
    """Drop a telegraphing trailing/standalone `#` comment from one code line.

    Keeps the code (line count is preserved) so unified diffs stay valid.
    """
    idx = code.find("#")
    if idx == -1:
        return code
    if any(k in code[idx:].lower() for k in TELEGRAPH_KW):
        return code[:idx].rstrip()
    return code


def _scrub_source(text: str) -> tuple[str, int]:
    out, n = [], 0
    for ln in text.split("\n"):
        s = _strip_comment(ln)
        n += s != ln
        out.append(s)
    return "\n".join(out), n


def _scrub_diff(diff: str) -> tuple[str, int]:
    """Scrub comments inside a unified diff's code lines (not hunk/file headers)."""
    out, n = [], 0
    for ln in diff.split("\n"):
        if ln[:1] in ("+", "-", " ") and not ln.startswith(("+++", "---")):
            code = _strip_comment(ln[1:])
            n += code != ln[1:]
            out.append(ln[0] + code)
        else:
            out.append(ln)
    return "\n".join(out), n


def _scrub_messages(messages: list[dict]) -> int:
    """Scrub user `relevant_harness_files` source + assistant diffs in place."""
    n = 0
    for m in messages:
        if m.get("role") == "user":
            n += _scrub_user_source(m)
        elif m.get("role") == "assistant":
            n += _scrub_assistant_diffs(m)
    return n


def _scrub_user_source(msg: dict) -> int:
    try:
        u = json.loads(msg["content"])
    except Exception:
        return 0
    n = 0
    for f in u.get("relevant_harness_files", []):
        f["content"], c = _scrub_source(f.get("content", ""))
        n += c
    if n:
        msg["content"] = json.dumps(u)
    return n


def _scrub_assistant_diffs(msg: dict) -> int:
    try:
        a = json.loads(msg["content"])
    except Exception:
        return 0
    n = 0
    for p in a.get("patches", []):
        p["unified_diff"], c = _scrub_diff(p.get("unified_diff", ""))
        n += c
    if n:
        msg["content"] = json.dumps(a)
    return n


def _verify_record_messages(messages: list[dict]) -> bool:
    """Every '-'/' ' diff line's code must still exist in the scrubbed source."""
    user = next((m for m in messages if m.get("role") == "user"), None)
    asst = next((m for m in reversed(messages) if m.get("role") == "assistant"), None)
    if not user or not asst:
        return True
    return _verify_diffs_against_source(user["content"], asst["content"])


def _verify_diffs_against_source(user_content: str, asst_content: str) -> bool:
    try:
        files = {f["path"]: f["content"] for f in json.loads(user_content).get("relevant_harness_files", [])}
        patches = json.loads(asst_content).get("patches", [])
    except Exception:
        return True
    for p in patches:
        src = files.get(p.get("path"))
        if src is None:
            continue
        src_lines = set(src.split("\n"))
        for ln in p.get("unified_diff", "").split("\n"):
            if ln[:1] in ("-", " ") and not ln.startswith("---"):
                if ln[1:] and ln[1:] not in src_lines:
                    return False
    return True


def _final_assistant(messages: list[dict]) -> str:
    asst = [m for m in messages if m.get("role") == "assistant"]
    return (asst[-1].get("content") or "") if asst else ""


def _side_content(side) -> str:
    if isinstance(side, list):
        return (side[-1].get("content") or "") if side else ""
    return str(side or "")


def _valid_repair(text: str) -> bool:
    try:
        d = json.loads(text)
    except Exception:
        return False
    if not REQUIRED_KEYS.issubset(d):
        return False
    patches = d.get("patches") or []
    return any((p.get("unified_diff") or "").strip() for p in patches)


def _domain(meta: dict) -> str:
    wid = meta.get("workflow_id") or ""
    parts = wid.split(":")
    return parts[1] if len(parts) > 1 else "?"


def _sig(obj) -> str:
    return hashlib.md5(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _load(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _dump(path: Path, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def clean_sft(src: Path, dst: Path) -> None:
    rows = _load(src)
    kept, seen = [], set()
    drop = Counter()
    scrubbed = bad_verify = 0
    for r in rows:
        meta = r.get("metadata", {})
        if meta.get("success_after") is not True:
            drop["not_success_after"] += 1
            continue
        if not _valid_repair(_final_assistant(r["messages"])):
            drop["invalid_repair_json"] += 1
            continue
        scrubbed += _scrub_messages(r["messages"])   # strip tells before dedup
        if not _verify_record_messages(r["messages"]):
            bad_verify += 1
        s = _sig(r["messages"])
        if s in seen:
            drop["duplicate"] += 1
            continue
        seen.add(s)
        kept.append(r)
    _dump(dst, kept)
    print(f"[SFT] {src.name}: {len(rows)} -> {len(kept)}  ({dst.name})")
    print(f"      dropped: {dict(drop)}")
    print(f"      comments scrubbed: {scrubbed}  | diff/source mismatches: {bad_verify}")
    print(f"      domains: {dict(Counter(_domain(r['metadata']) for r in kept))}")


def _scrub_dpo_record(r: dict) -> int:
    n = 0
    for m in r.get("prompt", []) or []:
        if m.get("role") == "user":
            n += _scrub_user_source(m)
    for side in ("chosen", "rejected"):
        for m in r.get(side, []) or []:
            if m.get("role") == "assistant":
                n += _scrub_assistant_diffs(m)
    return n


def clean_dpo(src: Path, dst: Path) -> None:
    rows = _load(src)
    kept, seen = [], set()
    drop = Counter()
    scrubbed = 0
    for r in rows:
        chosen, rejected = r.get("chosen"), r.get("rejected")
        if not _valid_repair(_side_content(chosen)):
            drop["invalid_chosen"] += 1
            continue
        if _side_content(chosen) == _side_content(rejected):
            drop["chosen_eq_rejected"] += 1
            continue
        scrubbed += _scrub_dpo_record(r)
        s = _sig([r.get("prompt"), r.get("chosen"), r.get("rejected")])
        if s in seen:
            drop["duplicate"] += 1
            continue
        seen.add(s)
        kept.append(r)
    _dump(dst, kept)
    print(f"[DPO] {src.name}: {len(rows)} -> {len(kept)}  ({dst.name})")
    print(f"      dropped: {dict(drop)}")
    print(f"      comments scrubbed: {scrubbed}")
    print(f"      domains: {dict(Counter(_domain(r.get('metadata', {})) for r in kept))}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="gauntlet_tau_harness/data/training")
    ap.add_argument("--sft", default="sft_code.jsonl")
    ap.add_argument("--dpo", default="dpo_code.jsonl")
    args = ap.parse_args()

    d = Path(args.dir)
    sft_src = d / args.sft
    dpo_src = d / args.dpo
    if sft_src.exists():
        clean_sft(sft_src, d / sft_src.name.replace(".jsonl", "_clean.jsonl"))
    if dpo_src.exists():
        clean_dpo(dpo_src, d / dpo_src.name.replace(".jsonl", "_clean.jsonl"))


if __name__ == "__main__":
    main()
