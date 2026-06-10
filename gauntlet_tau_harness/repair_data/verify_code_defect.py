"""Verify a code-defect candidate by re-running the real tau2 task in a sandbox.

Both sides run in a temporary repo copy so the *code* is what changes:
  * before = repo + code defect            (broken harness, under the good preset)
  * after  = repo + code defect + patch    (candidate's repair applied)

Acceptance reuses the shared `evaluate_pair` (codex rule: success up OR tokens
-15% OR fewer bad calls, no regression, no risk flags). Because the defect is
real code, the candidate must be a genuinely applicable diff that restores
behaviour — a knob flip cannot pass.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from ..common import read_json, write_json
from ..teacher_data.verify_codex_candidate import (
    _apply_patch,
    _copy_repo,
    _write_runtime_config,
)
from .code_defects import CodeDefect
from .schemas import CandidateRecord, VerificationResult
from .verify import evaluate_pair, static_risk_flags


def _run_runtime(dst_repo: Path, harness_cfg: dict, domain: str, task_id: str,
                 mode: str, td: str):
    cfg_path = _write_runtime_config(harness_cfg, dst_repo)
    out = Path(td) / "result.json"
    cmd = [
        sys.executable, "-m",
        "gauntlet_tau_harness.repair_data.code_defect_runtime",
        "--config", str(cfg_path),
        "--domain", domain,
        "--task-id", str(task_id),
        "--mode", mode,
        "--out", str(out),
    ]
    r = subprocess.run(cmd, cwd=dst_repo, capture_output=True, text=True, timeout=300)
    if r.returncode != 0 or not out.exists():
        return None, [f"run_failed:{(r.stderr or r.stdout)[-200:]}"]
    return read_json(out), []


def run_bundle_batch(harness_cfg: dict, defect: CodeDefect, domain: str, task_id: str,
                     candidates: list[tuple[str, str]]):
    """Verify many candidates in ONE warm process (tau2 imported once).

    `candidates` = [(candidate_id, patch_diff), ...]. Returns {candidate_id: {success,
    metrics} | {error}}. The defect-only `before` run is the caller's job (run_broken)."""
    with tempfile.TemporaryDirectory(prefix="codedef_batch_") as td:
        dst = Path(td) / "repo"
        _copy_repo(dst)
        defect.apply_to_repo(dst)
        cfg_path = _write_runtime_config(harness_cfg, dst)
        spec = {"candidates": [{"id": cid, "patch": diff or ""} for cid, diff in candidates]}
        spec_path = Path(td) / "spec.json"
        out_path = Path(td) / "out.json"
        write_json(spec_path, spec)
        cmd = [
            sys.executable, "-m",
            "gauntlet_tau_harness.repair_data.code_defect_batch_runtime",
            "--config", str(cfg_path),
            "--domain", domain,
            "--task-id", str(task_id),
            "--mode", defect.run_mode,
            "--spec", str(spec_path),
            "--out", str(out_path),
        ]
        r = subprocess.run(cmd, cwd=dst, capture_output=True, text=True, timeout=600)
        if r.returncode != 0 or not out_path.exists():
            err = (r.stderr or r.stdout)[-200:]
            return {cid: {"error": f"batch_failed:{err}"} for cid, _ in candidates}
        return read_json(out_path)


def run_broken(harness_cfg: dict, defect: CodeDefect, domain: str, task_id: str):
    """Run the broken harness only (the answer-free 'before'). Returns (data, flags)."""
    with tempfile.TemporaryDirectory(prefix="codedef_before_") as td:
        dst = Path(td) / "repo"
        _copy_repo(dst)
        defect.apply_to_repo(dst)
        return _run_runtime(dst, harness_cfg, domain, task_id, defect.run_mode, td)


def run_patched(harness_cfg: dict, defect: CodeDefect, domain: str, task_id: str,
                patch_diff: str):
    """Run broken harness + candidate patch (the 'after'). Returns (data, flags)."""
    with tempfile.TemporaryDirectory(prefix="codedef_after_") as td:
        dst = Path(td) / "repo"
        _copy_repo(dst)
        defect.apply_to_repo(dst)
        apply_flags = _apply_patch(dst, patch_diff)
        if apply_flags:
            return None, apply_flags
        return _run_runtime(dst, harness_cfg, domain, task_id, defect.run_mode, td)


def verify(harness_cfg: dict, defect: CodeDefect, domain: str, task_id: str,
           rec: CandidateRecord, *, before: dict | None = None):
    """Score a candidate against a code defect. `before` (broken-run dump) may be
    reused across candidates of the same bundle. Returns (rec, before_data)."""
    repair = rec.repair_output

    # No-op / empty patches: reject statically (no rerun needed).
    if not repair.patches and not repair.config_changes:
        rec.verification = VerificationResult(accepted=False, rejection_reason="empty_patch",
                                              risk_flags=["empty_patch"])
        return rec, before

    if before is None:
        before, bflags = run_broken(harness_cfg, defect, domain, task_id)
        if before is None:
            rec.verification = VerificationResult(accepted=False,
                                                  rejection_reason="broken_run_failed",
                                                  risk_flags=bflags)
            return rec, before

    after, aflags = run_patched(harness_cfg, defect, domain, task_id, rec.patch_diff)
    if after is None:
        # Patch did not apply / run failed: that is a (correct) rejection, but still
        # surface the static risk flags so a weakening edit is labelled as such.
        risk = static_risk_flags(repair, harness_cfg,
                                 extra_changed_files=rec.changed_files,
                                 extra_patch_text=rec.patch_diff) + aflags
        rec.verification = VerificationResult(accepted=False,
                                              rejection_reason="; ".join(risk) or "patch_failed",
                                              risk_flags=risk)
        return rec, before

    before_ns = SimpleNamespace(success=before["success"], metrics=before["metrics"])
    after_ns = SimpleNamespace(success=after["success"], metrics=after["metrics"])
    rec.verification = evaluate_pair(
        before_ns, after_ns, repair, harness_cfg, rule="codex",
        extra_changed_files=rec.changed_files, extra_patch_text=rec.patch_diff,
    )
    return rec, before
