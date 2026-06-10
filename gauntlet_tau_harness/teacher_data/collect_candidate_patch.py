"""Collect a teacher's patch from a workspace into a CandidateRecord.

    python -m gauntlet_tau_harness.teacher_data.collect_candidate_patch \
      --workspace gauntlet_tau_harness/data/teacher_workspaces/<bundle_id> \
      --bundle gauntlet_tau_harness/data/bundles/<bundle_id>.json \
      --candidate-id claude_001 \
      --out gauntlet_tau_harness/data/candidates/<bundle_id>_claude_001.json

Extracts `git diff`, records changed files, and synthesizes a typed RepairOutput
from the diff (NOT from any chat transcript). Knob-level changes are parsed into
`config_changes` so the verifier can re-run them; the raw diff is kept as the
code patch. Verification is added later by verify_teacher_candidate.py.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import re
from pathlib import Path

from ..common import read_json, write_json
from ..repair_data.schemas import CandidateRecord, CodePatch, RepairOutput

# Files we walk when diffing the harness package.
_DIFF_SUFFIXES = (".py", ".yaml", ".yml", ".md")
_SKIP_DIRS = {"data", "__pycache__", ".git"}


def normalize_git_diff(diff: str) -> str:
    """Heal a unified diff so `git apply` accepts it. Idempotent.

    Older diffs (built before the diff_package fix) emitted `--- a/<path>` for
    added files instead of `new file mode` + `--- /dev/null`, so git rejected the
    creation with "No such file or directory". Re-split on file boundaries and
    repair any new-file block; leave already-correct blocks untouched.
    """
    if not diff.strip():
        return diff
    blocks = re.split(r"(?=^diff --git )", diff, flags=re.M)
    out = []
    for b in blocks:
        if not b.strip():
            continue
        if "@@ -0,0" in b and "new file mode" not in b:
            b = re.sub(r"^--- a/\S+", "new file mode 100644\n--- /dev/null",
                       b, count=1, flags=re.M)
        if not b.endswith("\n"):
            b += "\n"
        out.append(b)
    return "".join(out)


def _iter_pkg_files(pkg: Path):
    for p in sorted(pkg.rglob("*")):
        if not p.is_file() or p.suffix not in _DIFF_SUFFIXES:
            continue
        if any(part in _SKIP_DIRS for part in p.relative_to(pkg).parts):
            continue
        yield p.relative_to(pkg)


def diff_package(repo_root: Path, workspace: Path) -> tuple[str, list[str]]:
    """Unified diff of the workspace's gauntlet_tau_harness against the live repo.

    Works uniformly for copy or worktree workspaces and naturally ignores the
    workspace meta files (bundle, CLAUDE.md, ...) which live at the root, not
    under the package.
    """
    src_pkg = repo_root / "gauntlet_tau_harness"
    ws_pkg = workspace / "gauntlet_tau_harness"
    rels = set(_iter_pkg_files(src_pkg)) | set(_iter_pkg_files(ws_pkg))
    diffs, changed = [], []
    for rel in sorted(rels):
        a = (src_pkg / rel).read_text() if (src_pkg / rel).exists() else ""
        b = (ws_pkg / rel).read_text() if (ws_pkg / rel).exists() else ""
        if a == b:
            continue
        rp = f"gauntlet_tau_harness/{rel.as_posix()}"
        # Emit git-style headers so `git apply` accepts creations/deletions.
        # difflib has no concept of /dev/null or "new file mode"; without these a
        # new-file hunk points git at a nonexistent path and apply fails.
        new, deleted = (a == ""), (b == "")
        d = "".join(
            difflib.unified_diff(
                a.splitlines(keepends=True), b.splitlines(keepends=True),
                fromfile="/dev/null" if new else f"a/{rp}",
                tofile="/dev/null" if deleted else f"b/{rp}",
            )
        )
        header = f"diff --git a/{rp} b/{rp}\n"
        if new:
            header += "new file mode 100644\n"
        elif deleted:
            header += "deleted file mode 100644\n"
        # If the file has no trailing newline, difflib's last hunk line has no
        # "\n", which would glue the next file's header onto it AND drop the
        # newline-less marker git expects. Emit the marker (also separates files).
        if d and not d.endswith("\n"):
            d += "\n\\ No newline at end of file\n"
        diffs.append(header + d)
        changed.append(rp)
    return "".join(diffs), changed


def parse_knob_config_changes(diff: str) -> dict:
    """Infer config_changes from added `key=value,` lines in a knobs.py diff."""
    changes = {}
    for line in diff.splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        m = re.match(r"\+\s*([a-z_]+)\s*=\s*(.+?),\s*$", line)
        if not m:
            continue
        key, raw = m.group(1), m.group(2)
        try:
            changes[key] = ast.literal_eval(raw)
        except Exception:
            pass
    # Only keep keys that are real knobs.
    from ..harness.knobs import Knobs
    valid = set(Knobs().to_dict().keys())
    return {k: v for k, v in changes.items() if k in valid}


def synthesize_repair_output(bundle: dict, diff: str, changed: list[str]) -> RepairOutput:
    fr = bundle.get("failure_report", {})
    primary = fr.get("primary", "unknown")
    reasons = fr.get("reasons", {})
    cfg_changes = parse_knob_config_changes(diff)
    eval_files = [f for f in changed if "/evals/" in f]
    patches = [CodePatch(path=f, unified_diff=_per_file_diff(diff, f),
                         description=f"teacher edit to {f}") for f in changed]
    return RepairOutput(
        diagnosis=reasons.get(primary, f"Repair addressing {primary}."),
        repair_type=primary,
        patches=patches,
        config_changes=cfg_changes,
        regression_eval=eval_files[0] if eval_files else None,
        expected_effect="Run reaches the target state and/or token usage drops.",
        risk_checks=[
            "does not edit benchmark task data",
            "does not weaken the final verifier",
            "no task-specific answers hardcoded",
        ],
    )


def _per_file_diff(diff: str, path: str) -> str:
    """Slice out the hunk(s) for a single file from a multi-file diff."""
    blocks = re.split(r"(?=^diff --git )", diff, flags=re.MULTILINE)
    for b in blocks:
        if f"b/{path}" in b or path in b:
            return b
    return diff


def collect(workspace: str, bundle_path: str, candidate_id: str, out: str,
            repo_root: str = ".") -> CandidateRecord:
    ws = Path(workspace).resolve()
    bundle = read_json(bundle_path)
    diff, changed = diff_package(Path(repo_root).resolve(), ws)
    repair = synthesize_repair_output(bundle, diff, changed)
    rec = CandidateRecord(
        candidate_id=candidate_id,
        workflow_id=bundle["workflow_id"],
        bundle_path=str(Path(bundle_path).resolve()),
        source="teacher_verified_patch",
        teacher="claude_code",
        patch_diff=diff,
        changed_files=changed,
        repair_output=repair,
        verification=None,  # filled by verify_teacher_candidate
    )
    write_json(out, rec.model_dump())
    print(f"[collect_candidate_patch] {candidate_id}: {len(changed)} changed file(s) -> {out}")
    if not diff.strip():
        print("  WARNING: empty diff — did the teacher make any edits?")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--candidate-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo-root", default=".")
    args = ap.parse_args()
    collect(args.workspace, args.bundle, args.candidate_id, args.out, args.repo_root)


if __name__ == "__main__":
    main()
