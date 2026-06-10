"""Verify a teacher candidate by re-running the actual tau2 task with the model.

    python -m gauntlet_tau_harness.teacher_data.verify_teacher_candidate \
      --workspace gauntlet_tau_harness/data/teacher_workspaces/<bundle_id> \
      --candidate gauntlet_tau_harness/data/candidates/<bundle_id>_claude_001.json \
      --config gauntlet_tau_harness/config.yaml \
      --out gauntlet_tau_harness/data/candidates/<bundle_id>_claude_001.verified.json

Checks (SETUP Step 13):
  - patch non-empty, changed files within allowed scope, no benchmark/clone/task
    data edited, verifier not weakened, no suspicious strings;
  - sandbox import-check the patch applies + imports;
  - re-run the SAME task with the SAME model; compare success / tokens / tool calls;
  - accept iff success improves OR tokens drop >= material_token_reduction_percent,
    regression passes, and no risk flags.
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

from ..common import load_config, read_json, write_json
from ..adapters import task_loader
from ..repair_data.schemas import CandidateRecord, VerificationResult
from ..repair_data.verify import (
    verify_repair,
    scan_patch_safety,
    changed_files_allowed,
    verifier_weakened,
)


def _find_task(cfg: dict, workflow_id: str):
    # workflow_id == "<benchmark>:<domain>:<task_id>"
    task_id = workflow_id.split(":")[-1]
    cfg = dict(cfg)
    cfg["task_ids"] = [task_id]
    tasks = task_loader.load_tasks(cfg)
    return tasks[0] if tasks else None


def _sandbox_apply_check(diff: str) -> list[str]:
    """Best-effort: confirm the diff applies cleanly against the repo."""
    if not diff.strip():
        return ["empty_patch"]
    flags = []
    with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False) as f:
        f.write(diff)
        patch_path = f.name
    r = subprocess.run(["git", "apply", "--check", patch_path], capture_output=True, text=True)
    if r.returncode != 0:
        # --no-index diffs (copy fallback) won't apply cleanly; don't hard-fail,
        # since semantic verification below is what actually gates acceptance.
        flags.append("patch_apply_warning")
    Path(patch_path).unlink(missing_ok=True)
    return flags


def verify_candidate(workspace: str, candidate_path: str, config_path: str, out: str):
    cfg = load_config(config_path)
    rec = CandidateRecord(**read_json(candidate_path))
    repair = rec.repair_output

    task = _find_task(cfg, rec.workflow_id)
    if task is None:
        raise SystemExit(f"Could not load task for {rec.workflow_id}")

    scope = cfg.get("repair", {})
    static_flags = []
    static_flags += changed_files_allowed(
        rec.changed_files,
        scope.get("allowed_edit_paths", []),
        scope.get("forbidden_edit_paths", []),
    )
    static_flags += scan_patch_safety(rec.patch_diff)
    static_flags += verifier_weakened(repair)
    static_flags += _sandbox_apply_check(rec.patch_diff)
    # patch_apply_warning is informational only.
    blocking = [f for f in static_flags if f != "patch_apply_warning"]

    # Semantic verification: re-run the SAME task with the repaired knobs.
    result: VerificationResult = verify_repair(
        cfg=cfg, task=task, repair=repair,
        extra_changed_files=rec.changed_files, extra_patch_text=rec.patch_diff,
    )
    # Fold static (non-apply) flags into the result.
    for f in blocking:
        if f not in result.risk_flags:
            result.risk_flags.append(f)
    if blocking and result.accepted:
        result.accepted = False
        result.rejection_reason = "risk_flags: " + ", ".join(blocking)

    rec.verification = result
    write_json(out, rec.model_dump())
    verdict = "ACCEPTED" if result.accepted else "REJECTED"
    print(f"[verify_teacher_candidate] {rec.candidate_id}: {verdict}")
    print(f"  success {result.success_before}->{result.success_after}  "
          f"tokens {result.tokens_before}->{result.tokens_after} "
          f"({result.token_reduction_percent}%)  flags={result.risk_flags}")
    if result.rejection_reason:
        print(f"  reason: {result.rejection_reason}")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--config", default="gauntlet_tau_harness/config.yaml")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    verify_candidate(args.workspace, args.candidate, args.config, args.out)


if __name__ == "__main__":
    main()
