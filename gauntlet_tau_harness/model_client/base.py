"""Shared model-client types and the agent action contract.

Every backend (OpenAI-compatible, local Transformers, scripted) implements
`step(messages, tools, ctx) -> AgentAction`. The runner is provider-agnostic.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AgentAction:
    kind: str  # "tool" | "final"
    tool_name: Optional[str] = None
    tool_args: dict = field(default_factory=dict)
    final_text: str = ""
    raw_output: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    model_name: str = ""


@dataclass
class ScriptContext:
    """Everything the deterministic scripted backend needs to act, and that the
    runner passes through to every backend (real backends ignore the extras)."""

    step_idx: int
    reference_actions: list[dict]
    user_instruction: str
    grounding: dict = field(default_factory=dict)  # agent-visible structured state


# Identifier-shaped values: order ids (#W2378156 / W2378156), item ids
# (1656367028), payment ids (credit_card_9513456), user ids (yusuf_rossi_9620).
_ID_PATTERNS = [
    re.compile(r"^#?[A-Za-z]{0,3}\d{5,}$"),
    re.compile(r"^\d{6,}$"),
    re.compile(r"^[a-z]+_[a-z_]*\d{3,}$"),
]


def looks_like_id(value: str) -> bool:
    v = str(value).strip()
    return any(p.match(v) for p in _ID_PATTERNS)


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def value_grounded(value, user_instruction: str, grounding: dict) -> bool:
    """A hard (id-like) value is 'grounded' iff it can be found either verbatim
    in the user's request or in the structured state the harness exposes to the
    agent. Non-id scalars (free-text reasons, quantities, booleans) are always
    considered authorable by the agent."""
    if isinstance(value, (list, tuple)):
        return all(value_grounded(v, user_instruction, grounding) for v in value)
    if isinstance(value, dict):
        return all(value_grounded(v, user_instruction, grounding) for v in value.values())
    sval = str(value)
    if not looks_like_id(sval):
        return True
    haystack = _normalize(user_instruction) + " " + _normalize(_serialize_grounding(grounding))
    return _normalize(sval) in haystack


def _serialize_grounding(grounding: dict) -> str:
    parts = []
    for k, v in grounding.items():
        if isinstance(v, (list, tuple)):
            parts.append(" ".join(str(x) for x in v))
        else:
            parts.append(str(v))
    return " ".join(parts)


def resolve_arguments(ref_args: dict, user_instruction: str, grounding: dict):
    """Return (resolved_args, missing_arg_names).

    Grounded args keep their reference value; ungrounded id-like args are blanked
    so the underlying tool call fails (modelling an agent that lacks the id)."""
    resolved: dict = {}
    missing: list[str] = []
    for name, value in ref_args.items():
        if value_grounded(value, user_instruction, grounding):
            resolved[name] = value
        else:
            resolved[name] = "" if not isinstance(value, (list, tuple)) else []
            missing.append(name)
    return resolved, missing
