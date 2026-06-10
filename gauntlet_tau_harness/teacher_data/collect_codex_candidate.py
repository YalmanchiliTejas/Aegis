"""Collect a Codex (or simulated) patch from a workspace into a CandidateRecord.

    python -m gauntlet_tau_harness.teacher_data.collect_codex_candidate \
      --workspace <ws> --bundle <bundle.json> --candidate-id codex_001 \
      --out gauntlet_tau_harness/data/candidates/<bundle_id>_codex_001.json

Diffs the workspace's editable tree against its `.pristine/` snapshot (so only
the author's edits are captured), synthesizes a typed RepairOutput from the diff
(NOT from any chat transcript), and stores teacher/failure metadata. Verification
is added by verify_codex_candidate.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..common import read_json, write_json
from ..repair_data.schemas import CandidateRecord
from .collect_candidate_patch import diff_package, synthesize_repair_output


def collect(workspace: str, bundle_path: str, candidate_id: str, out: str,
            teacher: str = "codex", source: str = "teacher_verified_patch") -> CandidateRecord:
    ws = Path(workspace).resolve()
    bundle = read_json(bundle_path)
    pristine_root = ws / ".pristine"
    diff, changed = diff_package(pristine_root, ws)
    repair = synthesize_repair_output(bundle, diff, changed)
    # Carry the bundle's intended failure type into the repair type when the diff
    # didn't change a recognizable knob (e.g. eval-only edits).
    rec = CandidateRecord(
        candidate_id=candidate_id,
        workflow_id=bundle["workflow_id"],
        bundle_path=str(Path(bundle_path).resolve()),
        source=source,
        teacher=teacher,
        patch_diff=diff,
        changed_files=changed,
        repair_output=repair,
        verification=None,
    )
    if out:
        write_json(out, rec.model_dump())
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--candidate-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default="codex")
    ap.add_argument("--source", default="teacher_verified_patch")
    args = ap.parse_args()
    rec = collect(args.workspace, args.bundle, args.candidate_id, args.out, args.teacher, args.source)
    print(f"[collect_codex_candidate] {args.candidate_id}: {len(rec.changed_files)} file(s) -> {args.out}")
    if not rec.patch_diff.strip():
        print("  NOTE: empty diff (no-op candidate)")


if __name__ == "__main__":
    main()
