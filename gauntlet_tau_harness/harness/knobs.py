"""Harness knobs.

The baseline and optimized harnesses are the *same* runner driven by different
knob values. Keeping the behaviour in a single typed knob set (rather than two
forked code paths) is what makes a teacher repair tractable: a repair is, in the
simplest case, a change to these knobs (e.g. add a key to `important_keys`,
turn on `prevent_repeated_calls`, enable `strict_final_verifier`).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass
class Knobs:
    # --- prompt assembly ---
    full_policy_every_turn: bool = True
    render_all_tools: bool = True
    include_full_trace: bool = True
    # --- grounding / state ---
    persist_state: bool = False
    important_keys: list[str] = field(
        default_factory=lambda: [
            "user_id",
            "order_id",
            "item_id",
            "reservation_id",
            "ticket_id",
            "case_id",
            "gift_card_id",
        ]
    )
    # --- control flow ---
    prevent_repeated_calls: bool = False
    max_repeated_calls: int = 2
    retry_ungrounded: int = 0  # naive: re-issue a failing call N times (-> repeats)
    # --- tool availability ---
    excluded_tools: list[str] = field(default_factory=list)  # hide tools (wrong schema)
    # --- verification ---
    strict_final_verifier: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    def copy(self) -> "Knobs":
        return Knobs(**{
            **self.to_dict(),
            "important_keys": list(self.important_keys),
            "excluded_tools": list(self.excluded_tools),
        })


# Deliberately weak baseline: dumps everything, persists nothing, never blocks
# repeats, trusts the agent's final answer.
BASELINE = Knobs(
    full_policy_every_turn=True,
    render_all_tools=True,
    include_full_trace=True,
    persist_state=False,
    important_keys=[],
    prevent_repeated_calls=False,
    strict_final_verifier=False,
)

# Optimized: compact + structured. `important_keys=[]` means persist every id we
# observe (full grounding capability). Deliberately-limited harnesses used to
# create repair headroom set a restricted `important_keys` (see knobs in the
# repair scenarios), e.g. dropping `payment_method_id`.
OPTIMIZED = Knobs(
    full_policy_every_turn=False,
    render_all_tools=False,
    include_full_trace=False,
    persist_state=True,
    important_keys=[],
    prevent_repeated_calls=True,
    max_repeated_calls=2,
    strict_final_verifier=True,
)

PRESETS = {"baseline": BASELINE, "optimized": OPTIMIZED}


def resolve_knobs(mode: str, overrides: dict | None = None) -> Knobs:
    base = PRESETS.get(mode, BASELINE).copy()
    if overrides:
        for k, v in overrides.items():
            if hasattr(base, k):
                setattr(base, k, v)
    return base
