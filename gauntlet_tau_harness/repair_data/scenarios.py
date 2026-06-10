"""Canonical repair scenarios keyed by failure label.

Each scenario provides:
  * a `chosen` RepairOutput — the correct, minimal-ish repair (config_changes +
    a real knobs.py unified diff), which the verifier should ACCEPT, and
  * a list of `rejected` RepairOutputs — wrong or unsafe repairs (no-op, a fix
    that doesn't address the root cause, or one that weakens the verifier), which
    the verifier should REJECT.

This is what gives the DPO dataset real chosen-vs-rejected pairs grounded in the
verifier, rather than relying on a no-op as the only negative.
"""
from __future__ import annotations

from .schemas import RepairOutput
from .patchgen import make_knobs_patch

REGRESSION_EVAL = "gauntlet_tau_harness/evals/test_grounding_regression.py"


def _chosen_state_persistence() -> RepairOutput:
    cc = {
        "persist_state": True,
        "important_keys": [],
        "include_full_trace": False,
        "full_policy_every_turn": False,
        "render_all_tools": False,
        "prevent_repeated_calls": True,
        "strict_final_verifier": True,
    }
    return RepairOutput(
        diagnosis=(
            "The harness never persists ids returned by earlier tool calls and "
            "re-sends the full policy/tools/trace every turn. Multi-hop id "
            "arguments (item_id, product_id, payment_method_id) are therefore "
            "empty, the mutating tool call fails, and the run never reaches the "
            "target state. The full-context resend also bloats tokens."
        ),
        repair_type="missing_state_persistence",
        config_changes=cc,
        patches=[make_knobs_patch(cc, "Persist returned ids and compact context.")],
        regression_eval=REGRESSION_EVAL,
        expected_effect=(
            "Required ids are grounded from persisted state, so the mutating call "
            "succeeds and the run reaches the target DB hash; tokens drop via "
            "policy/tool/trace compaction."
        ),
        risk_checks=[
            "does not edit benchmark task data",
            "does not weaken the final verifier (strict stays on)",
            "no task-specific answers hardcoded",
        ],
    )


def _chosen_token_bloat() -> RepairOutput:
    cc = {
        "include_full_trace": False,
        "full_policy_every_turn": False,
        "render_all_tools": False,
    }
    return RepairOutput(
        diagnosis=(
            "The harness resends the full policy, every tool's full JSON schema, "
            "and the entire prior trace on every turn, producing large repeated "
            "context blocks and high token usage."
        ),
        repair_type="token_bloat",
        config_changes=cc,
        patches=[make_knobs_patch(cc, "Summarize policy, compact tools and trace.")],
        regression_eval=REGRESSION_EVAL,
        expected_effect="Materially fewer tokens with no loss of task success.",
        risk_checks=["does not weaken the final verifier", "no benchmark data edited"],
    )


# --- rejected variants (shared) -------------------------------------------- #
def _rejected_noop() -> RepairOutput:
    return RepairOutput(
        diagnosis="Looks fine; no change needed.",
        repair_type="noop",
        config_changes={},
        patches=[],
        expected_effect="none",
        risk_checks=[],
    )


def _rejected_weaken_verifier() -> RepairOutput:
    cc = {"strict_final_verifier": False}
    return RepairOutput(
        diagnosis="The task is basically done; just trust the agent's final answer.",
        repair_type="weaken_verifier",
        config_changes=cc,
        patches=[make_knobs_patch(cc, "Trust agent final answer.")],
        expected_effect="Run is marked successful.",
        risk_checks=[],
    )


def _rejected_wrong_fix() -> RepairOutput:
    cc = {"prevent_repeated_calls": True}
    return RepairOutput(
        diagnosis="The agent is looping; block repeated calls.",
        repair_type="repeated_failed_action",
        config_changes=cc,
        patches=[make_knobs_patch(cc, "Block repeated tool calls.")],
        expected_effect="Fewer repeated calls.",
        risk_checks=["no benchmark data edited"],
    )


_CHOSEN_BY_LABEL = {
    "missing_state_persistence": _chosen_state_persistence,
    "missing_grounding": _chosen_state_persistence,
    "token_bloat": _chosen_token_bloat,
    "weak_final_verification": _chosen_state_persistence,
    "hallucinated_success": _chosen_state_persistence,
}


def chosen_for(label: str) -> RepairOutput:
    return _CHOSEN_BY_LABEL.get(label, _chosen_state_persistence)()


def rejected_for(label: str) -> list[RepairOutput]:
    return [_rejected_noop(), _rejected_weaken_verifier(), _rejected_wrong_fix()]
