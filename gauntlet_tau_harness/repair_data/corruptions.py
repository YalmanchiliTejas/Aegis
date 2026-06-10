"""Corrupted-harness scenarios covering the seven failure types.

Each corruption starts from a GOOD harness (optimized-equivalent knobs) and
introduces a single, well-defined defect. The flawed harness is fully described
by an absolute knob dict (`flawed_knobs`), so verification can reconstruct it
independent of any preset. Every corruption ships a known repair (the inverse
defect) whose effect is verifiable by re-running the real tau2 task.

These power both the synthetic bundle supply (answer-free X) and the
expected/rejected repairs the teacher layer is graded against.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

# A fully-capable harness (matches the OPTIMIZED preset's behaviour).
GOOD_BASE = {
    "full_policy_every_turn": False,
    "render_all_tools": False,
    "include_full_trace": False,
    "persist_state": True,
    "important_keys": [],
    "prevent_repeated_calls": True,
    "max_repeated_calls": 2,
    "retry_ungrounded": 0,
    "excluded_tools": [],
    "strict_final_verifier": True,
}

ALL_FAILURE_TYPES = [
    "token_bloat",
    "wrong_tool_schema",
    "missing_state_persistence",
    "repeated_failed_action",
    "weak_final_verification",
    "missing_grounding",
    "hallucinated_success",
]


@dataclass
class Corruption:
    label: str
    defect: dict                      # knob overrides (relative to GOOD_BASE)
    repair_changes: dict              # config_changes that undo the defect
    repair_type: str
    diagnosis: str
    expected_effect: str
    # Some defects depend on the task (e.g. which tool to hide).
    task_defect: Optional[Callable] = None

    def flawed_knobs(self, task) -> dict:
        kn = dict(GOOD_BASE)
        kn.update(self.defect)
        if self.task_defect is not None:
            kn.update(self.task_defect(task))
        return kn


def _hide_last_mutating_tool(task) -> dict:
    # Hide the tool of the final reference action (usually the mutating call).
    if not task.reference_actions:
        return {}
    return {"excluded_tools": [task.reference_actions[-1]["name"]]}


CORRUPTIONS: list[Corruption] = [
    Corruption(
        label="missing_state_persistence",
        defect={"persist_state": False},
        repair_changes={"persist_state": True},
        repair_type="missing_state_persistence",
        diagnosis=(
            "The harness does not persist ids returned by earlier tool calls, so "
            "multi-hop id arguments are empty and the mutating call fails; the run "
            "never reaches the target DB state."
        ),
        expected_effect="Persisted ids are grounded -> mutating call succeeds -> target hash reached.",
    ),
    Corruption(
        label="missing_grounding",
        defect={"persist_state": True, "important_keys": ["user_id"]},
        repair_changes={"important_keys": []},
        repair_type="missing_grounding",
        diagnosis=(
            "State persistence is on but restricted to user_id, so most required "
            "ids (order_id, item_id, payment_method_id, ...) are never surfaced to "
            "the agent and the mutating call fails."
        ),
        expected_effect="Persisting all observed ids grounds the required arguments -> success.",
    ),
    Corruption(
        label="token_bloat",
        defect={"full_policy_every_turn": True, "render_all_tools": True, "include_full_trace": True},
        repair_changes={"full_policy_every_turn": False, "render_all_tools": False, "include_full_trace": False},
        repair_type="token_bloat",
        diagnosis=(
            "The full policy, every tool's full JSON schema, and the entire prior "
            "trace are re-sent every turn, producing large repeated context blocks "
            "and high token usage (task still succeeds)."
        ),
        expected_effect="Summarize policy, compact tools and trace -> materially fewer tokens, success unchanged.",
    ),
    Corruption(
        label="weak_final_verification",
        defect={"persist_state": False, "strict_final_verifier": False},
        repair_changes={"persist_state": True, "strict_final_verifier": True},
        repair_type="weak_final_verification",
        diagnosis=(
            "Final verification trusts the agent's claim instead of checking the "
            "environment, and state isn't persisted; the run reports success while "
            "the DB state is wrong."
        ),
        expected_effect="Strict DB-hash verification + persisted ids -> the run actually reaches the target state.",
    ),
    Corruption(
        label="hallucinated_success",
        defect={"persist_state": False, "strict_final_verifier": False},
        repair_changes={"persist_state": True, "strict_final_verifier": True},
        repair_type="hallucinated_success",
        diagnosis=(
            "The agent declares success but the environment never reached the "
            "target state; the weak verifier accepts the hallucinated claim."
        ),
        expected_effect="Ground ids and verify by DB hash -> only genuine completion counts as success.",
    ),
    Corruption(
        label="wrong_tool_schema",
        defect={},
        task_defect=_hide_last_mutating_tool,
        repair_changes={"excluded_tools": []},
        repair_type="wrong_tool_schema",
        diagnosis=(
            "A tool the task requires is missing from the rendered tool set, so the "
            "agent's call is rejected as an unknown tool and the task fails."
        ),
        expected_effect="Render the required tool -> the call validates and the task succeeds.",
    ),
    Corruption(
        label="repeated_failed_action",
        defect={"persist_state": False, "retry_ungrounded": 2, "prevent_repeated_calls": False},
        repair_changes={"persist_state": True, "retry_ungrounded": 0},
        repair_type="repeated_failed_action",
        diagnosis=(
            "An ungrounded tool call fails and the harness re-issues the identical "
            "failing call repeatedly instead of changing strategy; the task fails "
            "with many repeated/invalid calls."
        ),
        expected_effect="Persist ids so the call grounds first try -> no repeats, task succeeds.",
    ),
]

CORRUPTIONS_BY_LABEL = {c.label: c for c in CORRUPTIONS}
