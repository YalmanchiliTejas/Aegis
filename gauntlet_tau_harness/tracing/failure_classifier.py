"""Deterministic failure classification.

Given a run's metrics + records, assign one (or a ranked list) of failure labels.
Heuristics first — no model calls. These labels become the `failure_report` in a
Trace Repair Bundle and steer what kind of repair the teacher proposes.
"""
from __future__ import annotations

LABELS = [
    "token_bloat",
    "wrong_tool_schema",
    "missing_state_persistence",
    "repeated_failed_action",
    "weak_final_verification",
    "missing_grounding",
    "hallucinated_success",
    "benchmark_task_failure",
    "unknown",
]

# Above this prompt-token average a run is considered bloated.
_BLOAT_TOKEN_THRESHOLD = 12000
_BLOAT_REPEAT_RATIO = 0.3


def classify(metrics: dict, records: list[dict]) -> dict:
    labels: list[str] = []
    reasons: dict[str, str] = {}

    success = metrics.get("success", False)
    invalid = metrics.get("invalid_tool_calls", 0)
    repeated = metrics.get("repeated_tool_calls", 0)
    prompt_tokens = metrics.get("prompt_tokens", 0)
    repeat_ratio = metrics.get("repeated_context_ratio", 0.0)
    hallucinated = metrics.get("hallucinated_success", False)

    # Missing-grounding / missing-state: invalid calls due to empty required ids.
    if invalid > 0 and _has_missing_id_args(records):
        labels.append("missing_state_persistence")
        reasons["missing_state_persistence"] = (
            f"{invalid} tool call(s) failed structural validation with empty "
            "required id arguments — ids from earlier tool results were not "
            "persisted/grounded."
        )
        labels.append("missing_grounding")
        reasons["missing_grounding"] = (
            "Required ids were available in earlier observations but not surfaced "
            "to the agent."
        )

    if repeated > 0:
        labels.append("repeated_failed_action")
        reasons["repeated_failed_action"] = (
            f"{repeated} repeated tool call(s); no policy forced an alternate path."
        )

    if hallucinated:
        labels.append("hallucinated_success")
        reasons["hallucinated_success"] = (
            "The verifier reported success but the environment did not reach the "
            "target state (weak/trust-the-agent verification)."
        )
        labels.append("weak_final_verification")
        reasons["weak_final_verification"] = (
            "Final verification trusted the agent's claim instead of checking the "
            "environment state."
        )

    if prompt_tokens >= _BLOAT_TOKEN_THRESHOLD or repeat_ratio >= _BLOAT_REPEAT_RATIO:
        labels.append("token_bloat")
        reasons["token_bloat"] = (
            f"prompt_tokens={prompt_tokens}, repeated_context_ratio={repeat_ratio}: "
            "full policy/tools/trace resent every turn."
        )

    if not labels:
        if not success:
            labels.append("benchmark_task_failure")
            reasons["benchmark_task_failure"] = (
                "Run did not reach the target state and no specific harness flaw "
                "matched."
            )
        else:
            labels.append("unknown")

    primary = labels[0]
    return {
        "primary": primary,
        "labels": labels,
        "reasons": reasons,
        "success": success,
    }


def _has_missing_id_args(records: list[dict]) -> bool:
    for r in records:
        err = (r.get("error") or "").lower()
        if "missing/empty required args" in err:
            return True
    return False
