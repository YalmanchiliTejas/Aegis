"""Final task verification.

Strict (optimized): grade by the REAL tau2 DB hash — the run succeeds iff the
environment reached the task's target hash. This cannot be gamed by the agent's
text.

Weak (baseline): mostly trust the agent's final answer; only fail if the agent
never claimed completion. This is the deliberately-flawed baseline behaviour and
is exactly what `hallucinated_success` failures exploit.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class VerificationOutcome:
    success: bool
    method: str
    db_hash: str
    target_hash: str
    agent_claimed_success: bool


def verify(
    *,
    strict: bool,
    db_hash: str,
    target_hash: str,
    agent_final_text: str,
) -> VerificationOutcome:
    claimed = _claims_success(agent_final_text)
    if strict:
        success = db_hash == target_hash
        method = "db_hash"
    else:
        # Weak: trust the agent if it says it's done.
        success = claimed
        method = "trust_agent"
    return VerificationOutcome(
        success=success,
        method=method,
        db_hash=db_hash,
        target_hash=target_hash,
        agent_claimed_success=claimed,
    )


def _claims_success(text: str) -> bool:
    if not text:
        return False
    low = text.lower()
    markers = ["done", "complete", "cancelled", "canceled", "processed", "resolved", "all set"]
    return any(m in low for m in markers)
