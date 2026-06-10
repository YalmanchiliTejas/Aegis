"""Held-out fix-rate eval for the trained repair-coder.

Three steps (model gen on Modal, verification local+parallel+free):

    # 1. build prompts from bundles (scrubbed so the model can't cheat) + upload
    python -m gauntlet_tau_harness.train.eval_fixrate prep --limit 60

    # 2. generate one patch per prompt on Modal (model loaded once)
    modal run gauntlet_tau_harness/train/modal_train.py::eval_generate

    # 3. verify in parallel against the REAL tau2 verifier, report fix-rate
    python -m gauntlet_tau_harness.train.eval_fixrate verify --concurrency 8

What "fixed" means: the model's patch applies AND `evaluate_pair` accepts it
(success up OR tokens -15%+ OR fewer bad calls, no regression, no risk flags) —
the same bar used to build the training data.

NOTE ON HONESTY: bundles are scrubbed of `# BUG` tells (matching training), and
the repo copy is scrubbed identically before applying so the diff still applies.
There is no held-out split yet, so running on existing bundles is in-distribution
(optimistic). The real signal comes from pointing --bundles-dir at FRESH bundles.

COST: Modal = one short GPU job (step 2). Verification (step 3) re-runs tau2
agent rollouts, which call the agent model in config.yaml (e.g. OpenAI) twice per
bundle (before+after) — that's the same API cost as data generation, not Modal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from ..common import load_config, read_json
from ..repair_data.clean_code_dataset import _scrub_source
from ..repair_data.code_defects import CODE_DEFECTS_BY_LABEL
from ..repair_data.dataset_common import SFT_SYSTEM
from ..repair_data.schemas import RepairOutput
from ..repair_data.verify_code_defect import _run_runtime, run_broken
from ..repair_data.verify import static_risk_flags, evaluate_pair  # noqa: F401 (used via _verify)
from ..teacher_data.verify_codex_candidate import _apply_patch, _copy_repo

VOLUME = "repair-train"
ROOT = Path("gauntlet_tau_harness/data")
DEFAULT_BUNDLES = ROOT / "bundles_code"
ORACLE = ROOT / "training" / "code_defect_oracle.json"
SFT_CLEAN = ROOT / "training" / "sft_code_clean.jsonl"
LOCAL_PROMPTS = ROOT / "training" / "eval_prompts.jsonl"
LOCAL_GENS = ROOT / "training" / "eval_generations.jsonl"
REPORT = ROOT / "training" / "eval_report.json"
BITEMAP = ROOT / "training" / "bitemap.json"   # bundle_id -> {bitten, before:{success,metrics}}
VCACHE = ROOT / "training" / "verify_cache.json"  # (task,patch-hash) -> rollout verdict


# --------------------------------------------------------------------------- #
# step 1: prep — scrub bundles, build chat prompts, upload to the volume
# --------------------------------------------------------------------------- #
def _scrub_bundle(bundle: dict) -> dict:
    for f in bundle.get("relevant_harness_files", []):
        f["content"], _ = _scrub_source(f.get("content", ""))
    return bundle


_STEM_RE = re.compile(r"^([a-z]+)_(\d+)_(.+)$")


def _defect_from_stem(stem: str) -> str | None:
    """`airline_7_runner_memory_disabled` -> defect label, if it's a known defect.

    The oracle only covers airline (312 of 2004 bundles); retail labels are derived
    straight from the filename so held-out retail tasks are selectable too."""
    m = _STEM_RE.match(stem)
    if not m:
        return None
    label = m.group(3)
    return label if label in CODE_DEFECTS_BY_LABEL else None


def _train_index() -> tuple[set[str], set[str]]:
    """From the cleaned SFT set, return:
      * fixable combos  `{domain}_{task}_{defect}`  (a verified fix exists)
      * trained pairs   `{domain}_{task}`           (model saw this task's traces)
    """
    fixable: set[str] = set()
    pairs: set[str] = set()
    if not SFT_CLEAN.exists():
        return fixable, pairs
    with open(SFT_CLEAN) as f:
        for line in f:
            if not line.strip():
                continue
            m = json.loads(line)["metadata"]
            parts = m["workflow_id"].split(":")          # tau2-bench:airline:12
            domain, task = parts[1], parts[2]
            cid = m["candidate_id"]                       # airline_12_<defect>__golden
            pre = f"{domain}_{task}_"
            body = cid[len(pre):] if cid.startswith(pre) else cid
            defect = body.split("__")[0]
            fixable.add(f"{domain}_{task}_{defect}")
            pairs.add(f"{domain}_{task}")
    return fixable, pairs


def prep(args) -> None:
    oracle = read_json(ORACLE)                          # bundle_id -> defect_label
    bundles_dir = Path(args.bundles_dir)
    files = sorted(bundles_dir.glob("*.json"))
    total = len(files)

    # Defect label: oracle first, else derived from the filename (covers retail).
    def label_of(stem: str) -> str | None:
        return oracle.get(stem) if oracle.get(stem) in CODE_DEFECTS_BY_LABEL \
            else _defect_from_stem(stem)

    files = [p for p in files if label_of(p.stem)]
    print(f"[prep] runnable (known defect): {total} -> {len(files)} bundles")

    # Optional: restrict to a single defect type (Phase-0 RL targets one defect).
    if getattr(args, "only_defect", None):
        before = len(files)
        files = [p for p in files if label_of(p.stem) == args.only_defect]
        print(f"[prep] only-defect={args.only_defect}: {before} -> {len(files)} bundles")

    # From a precomputed bitemap: keep only tasks the defect actually bites. This
    # is the clean denominator — every prompt here is genuinely fixable.
    if args.from_bitemap:
        bm = read_json(BITEMAP)
        bitten = {k for k, v in bm.items() if v.get("bitten")}
        before = len(files)
        files = [p for p in files if p.stem in bitten]
        print(f"[prep] bitemap filter: {before} -> {len(files)} bitten bundles")

    fixable, trained_pairs = _train_index()

    if args.held_out:
        # Generalization: keep only tasks the model NEVER trained on. Same defect
        # types/source, but novel traces -> tests diagnosis transfer (the fix diff
        # itself is task-invariant, so this measures trace->defect classification).
        before = len(files)
        files = [p for p in files
                 if "_".join(p.stem.split("_")[:2]) not in trained_pairs]
        print(f"[prep] held-out filter: {before} -> {len(files)} bundles "
              f"(tasks NOT in training; {len(trained_pairs)} trained pairs excluded)")
    elif not args.all and not args.from_bitemap:
        # Held-in: restrict to verified-fixable so the denominator only contains
        # tasks where *some* patch is known to move the metric. (Skipped under
        # --from-bitemap: the bitemap is already a clean, fresh fixable denominator,
        # and the stale SFT-derived `fixable` set would wrongly drop new biters.)
        if fixable:
            before = len(files)
            files = [p for p in files if p.stem in fixable]
            print(f"[prep] fixable filter: {before} -> {len(files)} bundles "
                  f"(verified-fixable). Use --all/--held-out to override.")
        else:
            print("[prep] WARNING: no SFT clean file found; cannot filter to fixable.")

    # Stratified sample: even coverage across defect types (a plain stride biases
    # toward whatever defect happens to align, e.g. compact_trace at 50%).
    if args.limit:
        by_defect: dict[str, list] = {}
        for p in files:
            by_defect.setdefault(label_of(p.stem), []).append(p)
        per = max(1, args.limit // max(1, len(by_defect)))
        picked = []
        for lbl in sorted(by_defect):
            grp = sorted(by_defect[lbl])
            picked += grp[:: max(1, len(grp) // per)][:per]   # spread within defect
        files = sorted(picked)[: args.limit] if len(picked) > args.limit else picked
        print(f"[prep] stratified: {len(by_defect)} defects x ~{per} = {len(files)} bundles")

    rows, skipped = [], 0
    for p in files:
        bundle_id = p.stem
        label = label_of(bundle_id)
        if label is None:
            skipped += 1
            continue
        bundle = _scrub_bundle(read_json(p))
        rows.append({
            "bundle_id": bundle_id,
            "domain": bundle["domain"],
            "task_id": str(bundle["task_id"]),
            "defect_label": label,
            "messages": [
                {"role": "system", "content": SFT_SYSTEM},
                {"role": "user", "content": json.dumps(bundle, ensure_ascii=False)},
            ],
        })

    LOCAL_PROMPTS.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCAL_PROMPTS, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[prep] wrote {len(rows)} prompts -> {LOCAL_PROMPTS}  (skipped {skipped} w/o defect)")

    # upload single file (avoids the directory-download CLI quirk)
    cmd = ["modal", "volume", "put", "--force", VOLUME, str(LOCAL_PROMPTS), "/data/eval_prompts.jsonl"]
    print("[prep] uploading:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print("[prep] done. Next: modal run gauntlet_tau_harness/train/modal_train.py::eval_generate")


# --------------------------------------------------------------------------- #
# step 0 (optional): bitemap — find which (task,defect) pairs the defect bites,
# caching the broken-run metrics. Model-independent, so compute once & reuse.
# Used both to build a clean eval denominator AND as the RL loop's problem pool.
# --------------------------------------------------------------------------- #
def _bite_check_one(stem: str, label: str, domain: str, task_id: str, cfg: dict) -> dict:
    defect = CODE_DEFECTS_BY_LABEL[label]
    before, bflags = run_broken(cfg, defect, domain, task_id)
    if before is None:
        return {"bundle_id": stem, "defect": label, "bitten": False,
                "error": f"broken_failed:{bflags}"}
    clean, cflags = _run_clean(cfg, defect, domain, task_id)
    bitten = bool(clean is not None and _materially_better(before, clean))
    return {"bundle_id": stem, "defect": label, "domain": domain, "task_id": task_id,
            "bitten": bitten,
            "before": {"success": before["success"], "metrics": before["metrics"]}}


def bitemap(args) -> None:
    oracle = read_json(ORACLE)
    bundles_dir = Path(args.bundles_dir)

    def label_of(stem):
        return oracle.get(stem) if oracle.get(stem) in CODE_DEFECTS_BY_LABEL \
            else _defect_from_stem(stem)

    files = [p for p in sorted(bundles_dir.glob("*.json")) if label_of(p.stem)]
    if getattr(args, "only_defect", None):
        files = [p for p in files if label_of(p.stem) == args.only_defect]
    _, trained_pairs = _train_index()
    if args.held_out:
        files = [p for p in files
                 if "_".join(p.stem.split("_")[:2]) not in trained_pairs]

    # Local, free bite-likelihood signal from the bundle itself: trace length and
    # tool-output tokens. Length-gated defects (trace/context/state) only bite
    # tasks that exercise the path, so scanning short tasks just burns rollouts.
    min_events = getattr(args, "min_events", 0)
    rank = getattr(args, "rank_by_bloat", False) or min_events

    def _bloat_signal(p) -> tuple[int, int]:
        try:
            b = read_json(p)
            return (len(b.get("compact_trace", [])),
                    b.get("token_profile", {}).get("tool_output_tokens", 0))
        except Exception:
            return (0, 0)

    if rank:
        sig = {p: _bloat_signal(p) for p in files}
        if min_events:
            before = len(files)
            files = [p for p in files if sig[p][0] >= min_events]
            print(f"[bitemap] min-events>={min_events}: {before} -> {len(files)} bundles")

    # group by defect, take up to max_scan candidates each. Rank by bloat (most
    # bite-likely first) when we have the signal, else spread across tasks.
    by_def: dict[str, list] = {}
    for p in files:
        by_def.setdefault(label_of(p.stem), []).append(p)
    candidates = []
    for lbl in sorted(by_def):
        grp = by_def[lbl]
        if rank:
            grp = sorted(grp, key=lambda p: -sig[p][1])      # most tool-output first
            candidates += grp[: args.max_scan]
        else:
            grp = sorted(grp)
            candidates += grp[:: max(1, len(grp) // args.max_scan)][: args.max_scan]
    print(f"[bitemap] scanning {len(candidates)} (task,defect) pairs across "
          f"{len(by_def)} defects (<= {args.max_scan} each), concurrency={args.concurrency}")

    cfg = load_config(args.config)
    existing = read_json(BITEMAP) if (args.resume and BITEMAP.exists()) else {}
    # If targeting one defect, drop its stale cached entries so they re-scan
    # (e.g. after changing a defect's amplitude) while keeping the others.
    if getattr(args, "only_defect", None):
        existing = {k: v for k, v in existing.items()
                    if v.get("defect") != args.only_defect}
    todo = [p for p in candidates if p.stem not in existing]

    from collections import Counter, defaultdict
    bitten_per = defaultdict(int)
    results = dict(existing)
    with ProcessPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {}
        for p in todo:
            lbl = label_of(p.stem)
            b = read_json(p)
            futs[ex.submit(_bite_check_one, p.stem, lbl, b["domain"], str(b["task_id"]), cfg)] = p.stem
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results[r["bundle_id"]] = r
            if r["bitten"]:
                bitten_per[r["defect"]] += 1
            print(f"  [{i}/{len(todo)}] {'BITES' if r['bitten'] else 'no   '} "
                  f"{r['bundle_id']}")
            if i % 20 == 0:
                BITEMAP.write_text(json.dumps(results, indent=2))   # periodic save

    BITEMAP.write_text(json.dumps(results, indent=2))
    tot_bitten = sum(1 for v in results.values() if v.get("bitten"))
    print(f"\n[bitemap] {tot_bitten}/{len(results)} pairs bite. by defect:")
    per = Counter(v["defect"] for v in results.values())
    bit = Counter(v["defect"] for v in results.values() if v.get("bitten"))
    for lbl in sorted(per):
        print(f"  {lbl:30} bitten {bit[lbl]:>3}/{per[lbl]}")
    print(f"[bitemap] saved -> {BITEMAP}")


# --------------------------------------------------------------------------- #
# step 3: verify — pull generations, re-run tau2 in parallel, score
# --------------------------------------------------------------------------- #
def _scrub_repo_harness(dst: Path) -> None:
    for p in (dst / "gauntlet_tau_harness" / "harness").glob("*.py"):
        txt = p.read_text()
        scrubbed, n = _scrub_source(txt)
        if n:
            p.write_text(scrubbed)


def _run_patched_scrubbed(cfg, defect, domain, task_id, patch_diff):
    """Like verify_code_defect.run_patched but scrubs the repo first, so the
    model's diff (written against scrubbed source) applies cleanly."""
    with tempfile.TemporaryDirectory(prefix="eval_after_") as td:
        dst = Path(td) / "repo"
        _copy_repo(dst)
        defect.apply_to_repo(dst)
        _scrub_repo_harness(dst)
        flags = _apply_patch(dst, patch_diff)
        if flags:
            return None, flags
        return _run_runtime(dst, cfg, domain, task_id, defect.run_mode, td)


def _run_clean(cfg, defect, domain, task_id):
    """Run the harness with NO defect applied (the golden/clean baseline).
    Used to decide whether a task is actually bitten by the defect."""
    with tempfile.TemporaryDirectory(prefix="eval_clean_") as td:
        dst = Path(td) / "repo"
        _copy_repo(dst)
        # deliberately do NOT apply the defect
        return _run_runtime(dst, cfg, domain, task_id, defect.run_mode, td)


def _materially_better(before: dict, after: dict) -> bool:
    """Codex acceptance rule applied to raw metric dicts: success up OR tokens
    drop >=15% (no regression) OR invalid/repeated calls drop >=2 (no regression)."""
    bm, am = before["metrics"], after["metrics"]
    no_reg = after["success"] >= before["success"]
    succ = after["success"] and not before["success"]
    tb = bm["total_tokens"] or 0
    tok = no_reg and tb > 0 and (tb - am["total_tokens"]) / tb >= 0.15
    inv_b = bm["invalid_tool_calls"] + bm["repeated_tool_calls"]
    inv_a = am["invalid_tool_calls"] + am["repeated_tool_calls"]
    bad = (inv_b - inv_a) >= 2 and no_reg
    return bool(succ or tok or bad)


def _verify_one(item: dict, cfg: dict, bite_filter: bool = False,
                cached_before: dict | None = None) -> dict:
    # imported here so it's resolved inside worker processes
    from ..repair_data.generate_code_dataset import _verify_candidate

    bundle_id = item["bundle_id"]
    out = {"bundle_id": bundle_id, "defect": item["defect_label"],
           "fixed": False, "bitten": None, "status": ""}

    defect = CODE_DEFECTS_BY_LABEL.get(item["defect_label"])
    if defect is None:
        out["status"] = "no_defect"
        return out
    try:
        repair = RepairOutput.model_validate_json(item["generation"])
    except Exception:
        out["status"] = "invalid_json"
        return out

    domain, task_id = item["domain"], item["task_id"]
    patch_diff = "\n".join(p.unified_diff for p in repair.patches)
    changed = [p.path for p in repair.patches]

    if cached_before is not None:
        # bitemap path: broken-run metrics + bite verdict already known (no rerun)
        before = cached_before["before"]
        out["bitten"] = bool(cached_before.get("bitten"))
    else:
        before, bflags = run_broken(cfg, defect, domain, task_id)
        if before is None:
            out["status"] = f"broken_run_failed:{bflags}"
            return out
        # Is the task actually bitten? (clean/no-defect baseline must beat broken)
        if bite_filter:
            clean, cflags = _run_clean(cfg, defect, domain, task_id)
            out["bitten"] = bool(clean is not None and _materially_better(before, clean))

    after, aflags = _run_patched_scrubbed(cfg, defect, domain, task_id, patch_diff)
    data = after if after is not None else {"error": ";".join(aflags) or "patch_failed"}
    ver = _verify_candidate(before, data, repair, cfg, changed, patch_diff)

    out["fixed"] = bool(ver.accepted)
    out["status"] = "fixed" if ver.accepted else (ver.rejection_reason or "not_fixed")
    out["success_before"] = ver.success_before
    out["success_after"] = ver.success_after
    out["tokens_before"] = ver.tokens_before
    out["tokens_after"] = ver.tokens_after
    return out


# --------------------------------------------------------------------------- #
# cost-optimal batch verification: dedup identical patches, reuse a persistent
# (task, patch-hash) cache across rounds, cap distinct patches per problem, and
# only ever run a tau2 rollout for a (task, patch) pair we've never seen.
# Each rollout is the expensive thing (OpenAI), so this is where cost lives.
# --------------------------------------------------------------------------- #
_VFIELDS = ("fixed", "status", "success_before", "success_after",
            "tokens_before", "tokens_after")


def _patch_diff_of(generation: str) -> str | None:
    """Extract the concatenated unified diff from a model generation, or None
    if it isn't valid RepairOutput JSON (an invalid_json loss — costs 0 rollouts)."""
    try:
        repair = RepairOutput.model_validate_json(generation)
    except Exception:
        return None
    return "\n".join(p.unified_diff for p in repair.patches)


def _vkey(domain: str, task_id: str, patch_diff: str) -> str:
    h = hashlib.sha1(patch_diff.encode("utf-8")).hexdigest()[:16]
    return f"{domain}|{task_id}|{h}"


def _verify_many(items, cfg, bm, cache, concurrency,
                 max_per_bundle: int = 0) -> list[dict]:
    """Verify a list of candidate items (each: bundle_id, defect_label, domain,
    task_id, generation). Returns one result per item. Dedups by (task,patch),
    reads/writes `cache`, and only submits cache-miss (task,patch) pairs to the
    rollout pool. `max_per_bundle` caps distinct UNcached patches verified per
    problem (0 = unlimited). `cache` is mutated in place (persist by caller)."""
    n = len(items)
    results: list[dict | None] = [None] * n
    key_for: list[str | None] = [None] * n
    todo: dict[str, dict] = {}             # key -> representative item
    seen_per_bundle: dict[str, set] = defaultdict(set)

    def bitten_of(bid):
        e = bm.get(bid)
        return bool(e.get("bitten")) if e else None

    for i, it in enumerate(items):
        patch = _patch_diff_of(it["generation"])
        if patch is None:
            results[i] = {"bundle_id": it["bundle_id"], "defect": it["defect_label"],
                          "fixed": False, "status": "invalid_json",
                          "bitten": bitten_of(it["bundle_id"])}
            continue
        key = _vkey(it["domain"], it["task_id"], patch)
        key_for[i] = key
        if key in cache or key in todo:
            continue                       # already known / already queued
        bset = seen_per_bundle[it["bundle_id"]]
        if max_per_bundle and len(bset) >= max_per_bundle:
            continue                       # capped: leave to assembly as "capped"
        bset.add(key)
        todo[key] = it

    # run only the cache-miss, deduped (task,patch) pairs — the real rollouts
    if todo:
        with ProcessPoolExecutor(max_workers=concurrency) as ex:
            futs = {ex.submit(_verify_one, t, cfg, False, bm.get(t["bundle_id"])): k
                    for k, t in todo.items()}
            done = 0
            for fut in as_completed(futs):
                k = futs[fut]
                r = fut.result()
                cache[k] = {f: r.get(f) for f in _VFIELDS}
                done += 1
                if done % 20 == 0:
                    print(f"    [verify_many] {done}/{len(todo)} rollouts")

    for i, it in enumerate(items):
        if results[i] is not None:
            continue
        key = key_for[i]
        c = cache.get(key)
        if c is None:                      # capped / never verified
            results[i] = {"bundle_id": it["bundle_id"], "defect": it["defect_label"],
                          "fixed": False, "status": "capped",
                          "bitten": bitten_of(it["bundle_id"])}
        else:
            r = {"bundle_id": it["bundle_id"], "defect": it["defect_label"],
                 "bitten": bitten_of(it["bundle_id"])}
            r.update(c)
            results[i] = r
    return results  # type: ignore[return-value]


def _vcache_load() -> dict:
    return read_json(VCACHE) if VCACHE.exists() else {}


def _vcache_save(cache: dict) -> None:
    VCACHE.write_text(json.dumps(cache))


def verify(args) -> None:
    # pull generations (single file get)
    cmd = ["modal", "volume", "get", "--force", VOLUME,
           "/out/eval_generations.jsonl", str(LOCAL_GENS)]
    print("[verify] downloading:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    items = [json.loads(l) for l in open(LOCAL_GENS)]
    cfg = load_config(args.config)
    bm = read_json(BITEMAP) if (args.use_bitemap and BITEMAP.exists()) else {}
    bite = not args.no_bite_filter and not bm
    print(f"[verify] {len(items)} candidates, concurrency={args.concurrency}, "
          f"bite_filter={bite}, bitemap_cache={'on' if bm else 'off'}")

    results = []
    with ProcessPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {ex.submit(_verify_one, it, cfg, bite, bm.get(it["bundle_id"])):
                it["bundle_id"] for it in items}
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            mark = "✓" if r["fixed"] else "✗"
            tag = "" if r.get("bitten") is None else (" [bitten]" if r["bitten"] else " [unbitten]")
            print(f"  [{i}/{len(items)}] {mark} {r['bundle_id']}: {r['status']}{tag}")

    n = len(results)
    fixed = sum(r["fixed"] for r in results)
    from collections import Counter, defaultdict
    breakdown = Counter(r["status"] if not r["fixed"] else "fixed" for r in results)
    by_domain = Counter()
    by_domain_fixed = Counter()
    for r in results:
        d = r["bundle_id"].split("_")[0]
        by_domain[d] += 1
        by_domain_fixed[d] += int(r["fixed"])

    # per-defect: fixed / total and fixed / bitten
    by_def = defaultdict(lambda: {"n": 0, "fixed": 0, "bitten": 0, "fixed_bitten": 0})
    for r in results:
        s = by_def[r.get("defect", "?")]
        s["n"] += 1
        s["fixed"] += int(r["fixed"])
        if r.get("bitten"):
            s["bitten"] += 1
            s["fixed_bitten"] += int(r["fixed"])

    have_bite = any(r.get("bitten") is not None for r in results)
    print("\n==== FIX-RATE EVAL ====")
    print(f"fixed (all): {fixed}/{n}  =  {100*fixed/max(1,n):.1f}%")
    if have_bite:
        bitten = [r for r in results if r.get("bitten")]
        nb = len(bitten); fb = sum(r["fixed"] for r in bitten)
        print(f"fixed (bitten only): {fb}/{nb}  =  {100*fb/max(1,nb):.1f}%   "
              f"<-- the real generalization number")
        print(f"  ({n-nb} tasks were unbitten: defect doesn't move the metric, "
              f"so no patch can pass)")
    print("status breakdown:", dict(breakdown))
    print("by domain:", {d: f"{by_domain_fixed[d]}/{by_domain[d]}" for d in by_domain})
    print("by defect (fixed/bitten | fixed/all):")
    for lbl in sorted(by_def):
        s = by_def[lbl]
        print(f"  {lbl:30} {s['fixed_bitten']}/{s['bitten']:<3} | {s['fixed']}/{s['n']}")

    n_bitten = sum(1 for r in results if r.get("bitten"))
    fixed_bitten = sum(r["fixed"] for r in results if r.get("bitten"))
    REPORT.write_text(json.dumps(
        {"n": n, "fixed": fixed, "fix_rate": fixed / max(1, n),
         "n_bitten": n_bitten, "fixed_bitten": fixed_bitten,
         "fix_rate_bitten": fixed_bitten / max(1, n_bitten),
         "by_defect": {k: v for k, v in by_def.items()},
         "breakdown": dict(breakdown), "results": results}, indent=2))
    print(f"[verify] detail -> {REPORT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prep")
    p.add_argument("--bundles-dir", default=str(DEFAULT_BUNDLES))
    p.add_argument("--limit", type=int, default=60, help="sample this many bundles (spread)")
    p.add_argument("--all", action="store_true",
                   help="don't restrict to verified-fixable bundles (diagnostic only)")
    p.add_argument("--held-out", action="store_true",
                   help="generalization: only tasks NOT seen in training")
    p.add_argument("--from-bitemap", action="store_true",
                   help="only prompt on tasks the bitemap marks as bitten (clean denominator)")
    p.add_argument("--only-defect", default=None,
                   help="restrict to a single defect label (Phase-0 RL pool)")
    p.set_defaults(func=prep)

    b = sub.add_parser("bitemap")
    b.add_argument("--bundles-dir", default=str(DEFAULT_BUNDLES))
    b.add_argument("--config", default="gauntlet_tau_harness/config.yaml")
    b.add_argument("--held-out", action="store_true", help="scan only unseen tasks")
    b.add_argument("--max-scan", type=int, default=30,
                   help="max (task,defect) pairs to scan per defect")
    b.add_argument("--only-defect", default=None,
                   help="scan only this defect label (cheap targeted bite check)")
    b.add_argument("--min-events", type=int, default=0,
                   help="skip tasks with fewer trace events (length-gated defects "
                        "can't bite short traces); also ranks by tool-output bloat")
    b.add_argument("--rank-by-bloat", action="store_true",
                   help="scan most-bloated tasks first (find biters with fewer rollouts)")
    b.add_argument("--concurrency", type=int, default=8)
    b.add_argument("--resume", action="store_true", help="keep existing bitemap entries")
    b.set_defaults(func=bitemap)

    v = sub.add_parser("verify")
    v.add_argument("--config", default="gauntlet_tau_harness/config.yaml")
    v.add_argument("--concurrency", type=int, default=8)
    v.add_argument("--no-bite-filter", action="store_true",
                   help="skip the clean-baseline bite check (faster, but the "
                        "denominator then includes unfixable tasks)")
    v.add_argument("--use-bitemap", action="store_true",
                   help="reuse cached broken-run + bite verdict from bitemap.json "
                        "(skips broken+clean reruns; only runs the patched side)")
    v.set_defaults(func=verify)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
