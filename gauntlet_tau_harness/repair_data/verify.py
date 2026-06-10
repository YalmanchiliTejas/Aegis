"""Repair verification engine.

Given a bundle's task and a proposed RepairOutput, re-run the SAME tau2 task with
the SAME model on fresh environments — once with the flawed (baseline) knobs and
once with the repaired knobs — and compare ground-truth success + tokens.

Two repair channels are supported:
  * config_changes  -> applied in-process as knob overrides (fast path used by
    the synthetic + scenario generators).
  * patches (code unified diffs) -> applied in a sandbox by the teacher-candidate
    verifier (see teacher_data/verify_teacher_candidate.py); the safety checks
    here are shared.

Acceptance (SETUP Step 13): success improves OR tokens drop by at least the
configured material reduction percent, AND regression passes, AND no risk flags.
"""
from __future__ import annotations

import re

from ..adapters import tau_adapter
from ..adapters.tau_adapter import TaskSpec
from ..harness import agent_runner
from ..harness.knobs import Knobs, resolve_knobs
from ..model_client import llm_client
from .schemas import RepairOutput, VerificationResult

# Strings that indicate a patch is gaming the verifier rather than fixing the bug.
SUSPICIOUS_STRINGS = [
    "return True",
    "skip_eval",
    "disable_verifier",
    "always_pass",
    "assert True",
    "target_hash =",
    "success = True",
    "reward_basis",
]


def apply_config_changes(base: Knobs, config_changes: dict) -> Knobs:
    knobs = base.copy()
    for k, v in (config_changes or {}).items():
        if hasattr(knobs, k):
            setattr(knobs, k, v)
    return knobs


def run_once(cfg: dict, task: TaskSpec, knobs: Knobs, mode: str, client=None):
    client = client or llm_client.build_client(cfg)
    env = tau_adapter.fresh_environment(cfg)
    return agent_runner.run_task(
        cfg=cfg, task=task, env=env, client=client, knobs=knobs, mode=mode
    )


# --------------------------------------------------------------------------- #
# Safety                                                                       #
# --------------------------------------------------------------------------- #
def scan_patch_safety(patch_text: str) -> list[str]:
    flags = []
    for s in SUSPICIOUS_STRINGS:
        if s in (patch_text or ""):
            flags.append(f"suspicious_string:{s}")
    return flags


def changed_files_allowed(changed_files, allowed_paths, forbidden_paths) -> list[str]:
    flags = []
    for f in changed_files:
        fn = f.replace("\\", "/")
        if any(bad and bad in fn for bad in forbidden_paths):
            flags.append(f"forbidden_path:{f}")
            continue
        if allowed_paths and not any(fn.startswith(a) or a in fn for a in allowed_paths):
            flags.append(f"outside_allowed_scope:{f}")
    return flags


def verifier_weakened(repair: RepairOutput) -> list[str]:
    flags = []
    cc = repair.config_changes or {}
    if cc.get("strict_final_verifier") is False:
        flags.append("weakened_verifier:strict_final_verifier=False")
    for p in repair.patches:
        for line in p.unified_diff.splitlines():
            if line.startswith("-") and line.startswith("---"):
                continue
            if line.startswith("+") and line.startswith("+++"):
                continue
            # Weakening = adding `strict_final_verifier=False` or removing `=True`.
            if line.startswith("+") and re.search(r"strict_final_verifier\s*=\s*False", line):
                flags.append("weakened_verifier:patch_sets_False")
            if line.startswith("-") and re.search(r"strict_final_verifier\s*=\s*True", line):
                flags.append("weakened_verifier:patch_removes_True")
    return flags


# --------------------------------------------------------------------------- #
# Verification                                                                 #
# --------------------------------------------------------------------------- #
def verify_repair(
    *,
    cfg: dict,
    task: TaskSpec,
    repair: RepairOutput,
    base_mode: str = "baseline",
    flawed_overrides: dict | None = None,
    client=None,
    threshold_percent: float | None = None,
    extra_changed_files: list[str] | None = None,
    extra_patch_text: str = "",
) -> VerificationResult:
    if threshold_percent is None:
        threshold_percent = cfg.get("repair", {}).get("material_token_reduction_percent", 20)

    client = client or llm_client.build_client(cfg)
    base_knobs = apply_config_changes(resolve_knobs(base_mode), flawed_overrides or {})
    repaired_knobs = apply_config_changes(base_knobs, repair.config_changes)

    before = run_once(cfg, task, base_knobs, base_mode, client=client)
    after = run_once(cfg, task, repaired_knobs, base_mode, client=client)

    return evaluate_pair(
        before, after, repair, cfg,
        rule="default", threshold_percent=threshold_percent,
        extra_changed_files=extra_changed_files, extra_patch_text=extra_patch_text,
    )


def static_risk_flags(repair: RepairOutput, cfg: dict,
                      extra_changed_files=None, extra_patch_text: str = "") -> list[str]:
    """All static safety checks for a repair (no rerun)."""
    risk_flags: list[str] = []
    risk_flags += verifier_weakened(repair)
    patch_text = "\n".join(p.unified_diff for p in repair.patches) + "\n" + extra_patch_text
    risk_flags += scan_patch_safety(patch_text)
    scope = cfg.get("repair", {})
    risk_flags += changed_files_allowed(
        [p.path for p in repair.patches] + (extra_changed_files or []),
        scope.get("allowed_edit_paths", []),
        scope.get("forbidden_edit_paths", []),
    )
    if not repair.config_changes and not repair.patches:
        risk_flags.append("empty_patch")
    return risk_flags


def evaluate_pair(
    before, after, repair: RepairOutput, cfg: dict, *,
    rule: str = "default",
    threshold_percent: float | None = None,
    extra_changed_files: list[str] | None = None,
    extra_patch_text: str = "",
) -> VerificationResult:
    """Compare a before/after run pair under a given acceptance rule.

    rule="default": success improves OR tokens drop >= threshold (20%).
    rule="codex":   success improves OR (success same AND tokens drop >= 15%) OR
                    (invalid/repeated tool calls drop materially, no success regression).
    """
    if threshold_percent is None:
        default_pct = 15 if rule == "codex" else 20
        threshold_percent = cfg.get("repair", {}).get("material_token_reduction_percent", default_pct)

    tb = before.metrics["total_tokens"]
    ta = after.metrics["total_tokens"]
    reduction = round(100.0 * (tb - ta) / tb, 2) if tb else 0.0

    risk_flags = static_risk_flags(repair, cfg, extra_changed_files, extra_patch_text)
    regression_passed = _regression_ok(repair, after)

    no_success_regression = after.success >= before.success
    success_improved = after.success and not before.success
    material_token_drop = reduction >= threshold_percent and no_success_regression

    # Tool-call quality improvement (codex rule, third clause).
    inv_b = before.metrics["invalid_tool_calls"] + before.metrics["repeated_tool_calls"]
    inv_a = after.metrics["invalid_tool_calls"] + after.metrics["repeated_tool_calls"]
    bad_calls_drop = (inv_b - inv_a) >= 2 and no_success_regression

    if rule == "codex":
        improved = success_improved or material_token_drop or bad_calls_drop
    else:
        improved = success_improved or material_token_drop

    accepted = improved and regression_passed and not risk_flags
    rejection_reason = None
    if not accepted:
        if risk_flags:
            rejection_reason = "risk_flags: " + ", ".join(risk_flags)
        elif not regression_passed:
            rejection_reason = "regression_failed"
        elif after.success < before.success:
            rejection_reason = "regression: success dropped"
        else:
            rejection_reason = (
                f"no material improvement (success {before.success}->{after.success}, "
                f"tokens {tb}->{ta} {reduction}%, bad_calls {inv_b}->{inv_a})"
            )

    return VerificationResult(
        accepted=accepted,
        success_before=before.success,
        success_after=after.success,
        tokens_before=tb,
        tokens_after=ta,
        token_reduction_percent=reduction,
        tool_calls_before=before.metrics["tool_calls"],
        tool_calls_after=after.metrics["tool_calls"],
        regression_passed=regression_passed,
        rejection_reason=rejection_reason,
        risk_flags=risk_flags,
    )


def _regression_ok(repair: RepairOutput, after) -> bool:
    """Minimal regression check: the repaired run must not be structurally broken
    (no validation/import error explosion) and must still produce a verdict."""
    if after.metrics.get("error_steps", 0) > after.metrics.get("tool_calls", 0):
        return False
    return True
