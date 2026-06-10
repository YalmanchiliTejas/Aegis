"""Verify a Codex candidate by re-running the real tau2 task.

Static checks (patch non-empty, allowed files, no benchmark/clone/secret edits,
verifier not weakened, no suspicious strings) + dynamic checks (reconstruct the
bundle's flawed harness, apply the patch's config changes, re-run the same task,
compare success / tokens / bad-calls, regression eval). Acceptance uses the codex
rule (success up OR tokens -15% OR fewer invalid/repeated calls, no regression).

Rejected candidates are still returned/saved so DPO can use them.

    python -m gauntlet_tau_harness.teacher_data.verify_codex_candidate \
      --candidate <candidate.json> --config gauntlet_tau_harness/config.yaml \
      --out <candidate.verified.json>
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

from ..common import REPO_ROOT, load_config, read_json, resolve_benchmark_root, write_json
from ..adapters import task_loader
from ..harness.knobs import resolve_knobs
from ..repair_data.patchgen import _edit_baseline_block
from .collect_candidate_patch import normalize_git_diff
from ..repair_data.schemas import CandidateRecord
from ..repair_data.verify import (
    apply_config_changes,
    run_once,
    evaluate_pair,
)

_FORBIDDEN_HINTS = ["tau2-bench/", "data/benchmark/", "clone_data/", "customer_data/",
                    ".env", "secrets", "credential"]
_COPY_IGNORE = shutil.ignore_patterns(
    ".git",
    "__pycache__",
    "*.pyc",
    "data",   # sandbox harness never reads data/; skip it so copies stay tiny + constant
)


def _task_for_bundle(harness_cfg: dict, bundle: dict):
    cfg = dict(harness_cfg)
    cfg["domain"] = bundle["domain"]
    cfg["task_ids"] = [bundle["task_id"]]
    cfg["num_tasks"] = 1
    tasks = task_loader.load_tasks(cfg)
    return tasks[0] if tasks else None


def _flawed_knobs(bundle: dict):
    fk = bundle.get("metadata", {}).get("flawed_knobs")
    if fk:
        return apply_config_changes(resolve_knobs("baseline"), fk)
    # Real failed-run bundle: fall back to the baseline preset as the flawed base.
    return resolve_knobs("baseline")


def _copy_repo(dst: Path) -> None:
    shutil.copytree(REPO_ROOT, dst, ignore=_COPY_IGNORE)


def _write_runtime_config(src_cfg: dict, dst_repo: Path) -> Path:
    cfg = json.loads(json.dumps(src_cfg, default=str))
    cfg["benchmark_root"] = str(resolve_benchmark_root(src_cfg))
    cfg.setdefault("run", {})
    cfg["run"]["save_full_trace"] = False
    # Verification MUST be deterministic + free: always use the scripted oracle,
    # never a real agent model. Otherwise a teacher's OPENAI_API_KEY (loaded from
    # .env) would flip the tau2 agent to live gpt-4o-mini calls — slow, costly, and
    # it breaks the verification signal.
    cfg.setdefault("model", {})
    cfg["model"]["provider"] = "scripted"
    cfg.setdefault("local_model", {})
    cfg["local_model"]["enabled"] = False
    out = dst_repo / "codex_verify_config.json"
    write_json(out, cfg)
    return out


def _encode_flaw(dst_repo: Path, bundle: dict) -> None:
    flawed = bundle.get("metadata", {}).get("flawed_knobs") or {}
    if not flawed:
        return
    knobs_path = dst_repo / "gauntlet_tau_harness" / "harness" / "knobs.py"
    if knobs_path.exists():
        knobs_path.write_text(_edit_baseline_block(knobs_path.read_text(), flawed))


def _apply_patch(dst_repo: Path, diff: str) -> list[str]:
    if not diff.strip():
        return ["empty_patch"]
    patch_path = dst_repo / "candidate.patch"
    patch_path.write_text(normalize_git_diff(diff))
    # Try a clean apply first, then --recount as a fallback. difflib omits the
    # `\ No newline at end of file` markers, so a file without a trailing newline
    # can skew hunk line counts; --recount lets git re-derive them.
    for extra in ([], ["--recount"]):
        check = subprocess.run(
            ["git", "apply", "--check", *extra, str(patch_path)],
            cwd=dst_repo, capture_output=True, text=True,
        )
        if check.returncode != 0:
            continue
        applied = subprocess.run(
            ["git", "apply", *extra, str(patch_path)],
            cwd=dst_repo, capture_output=True, text=True,
        )
        return [] if applied.returncode == 0 else ["patch_apply_failed"]
    return ["patch_does_not_apply"]


def _run_patched_after(harness_cfg: dict, bundle: dict, rec: CandidateRecord):
    """Apply candidate diff to a temp repo copy and rerun from patched imports."""
    with tempfile.TemporaryDirectory(prefix="codex_verify_") as td:
        dst_repo = Path(td) / "repo"
        _copy_repo(dst_repo)
        _encode_flaw(dst_repo, bundle)
        flags = _apply_patch(dst_repo, rec.patch_diff)
        if flags:
            return None, flags

        runtime_cfg = _write_runtime_config(harness_cfg, dst_repo)
        out_path = Path(td) / "after.json"
        cmd = [
            sys.executable,
            "-m",
            "gauntlet_tau_harness.teacher_data.verify_patch_runtime",
            "--config",
            str(runtime_cfg),
            "--bundle",
            str(Path(rec.bundle_path).resolve()),
            "--out",
            str(out_path),
        ]
        r = subprocess.run(cmd, cwd=dst_repo, capture_output=True, text=True, timeout=300)
        if r.returncode != 0 or not out_path.exists():
            return None, [f"patched_rerun_failed:{(r.stderr or r.stdout)[:160]}"]
        data = read_json(out_path)

        regression_flags = _run_regression_eval(dst_repo, rec)
        after = SimpleNamespace(success=bool(data["success"]), metrics=data["metrics"])
        return after, regression_flags


def _run_regression_eval(dst_repo: Path, rec: CandidateRecord) -> list[str]:
    eval_path = rec.repair_output.regression_eval
    if not eval_path:
        return ["missing_regression_eval"]
    p = dst_repo / eval_path
    if not p.exists():
        return ["regression_eval_missing_file"]
    r = subprocess.run(
        [sys.executable, "-m", "pytest", eval_path],
        cwd=dst_repo,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if r.returncode != 0:
        return [f"regression_eval_failed:{(r.stderr or r.stdout)[:160]}"]
    return []


def verify(harness_cfg: dict, bundle: dict, rec: CandidateRecord, *,
           client=None, before=None, rule: str = "codex", task=None):
    """Return (verified_record, before_result). `before` may be reused across
    candidates of the same bundle; `task` may be passed to skip a reload."""
    repair = rec.repair_output
    if task is None:
        task = _task_for_bundle(harness_cfg, bundle)
    if task is None:
        rec.verification = None
        return rec, before

    base_knobs = _flawed_knobs(bundle)

    if before is None:
        before = run_once(harness_cfg, task, base_knobs, "flawed", client=client)
    after, patch_runtime_flags = _run_patched_after(harness_cfg, bundle, rec)
    if after is None:
        after = run_once(
            harness_cfg,
            task,
            apply_config_changes(base_knobs, repair.config_changes),
            "flawed",
            client=client,
        )

    result = evaluate_pair(
        before, after, repair, harness_cfg, rule=rule,
        extra_changed_files=rec.changed_files, extra_patch_text=rec.patch_diff,
    )

    # Extra static guards specific to forbidden data.
    extra_flags = []
    for f in rec.changed_files:
        if any(h in f for h in _FORBIDDEN_HINTS):
            extra_flags.append(f"forbidden_path:{f}")
    extra_flags += patch_runtime_flags
    for f in extra_flags:
        if f not in result.risk_flags:
            result.risk_flags.append(f)
    if extra_flags and result.accepted:
        result.accepted = False
        result.rejection_reason = "risk_flags: " + ", ".join(extra_flags)

    rec.verification = result
    return rec, before


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--config", default="gauntlet_tau_harness/config.yaml")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    harness_cfg = load_config(args.config)
    rec = CandidateRecord(**read_json(args.candidate))
    bundle = read_json(rec.bundle_path)
    rec, _ = verify(harness_cfg, bundle, rec)
    write_json(args.out, rec.model_dump())
    v = rec.verification
    verdict = "ACCEPTED" if (v and v.accepted) else "REJECTED"
    print(f"[verify_codex_candidate] {rec.candidate_id}: {verdict}")
    if v:
        print(f"  success {v.success_before}->{v.success_after} tokens {v.tokens_before}->{v.tokens_after} "
              f"({v.token_reduction_percent}%) flags={v.risk_flags}")


if __name__ == "__main__":
    main()
