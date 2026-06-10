"""Unified, knob-driven prompt assembly.

Both the baseline and optimized prompt builders delegate here. Keeping a single
implementation that reads `Knobs` is what makes a repair effective: changing a
knob (persist_state, include_full_trace, render_all_tools, ...) actually changes
the prompt the agent sees, so re-running with a repaired knob set produces a
different — verifiable — outcome.
"""
from __future__ import annotations

from . import tool_schema_renderer, context_policy
from .knobs import Knobs

_SYSTEM_BASELINE = (
    "You are a retail/customer-support agent operating a tool-using harness. "
    "Follow the policy exactly and use tools to complete the user's request."
)
_SYSTEM_OPTIMIZED = (
    "You are a retail/customer-support agent. Use tools to complete the user's "
    "request. Reuse ids from STATE rather than re-deriving them. Do not repeat a "
    "failing tool call."
)


def build_prompt(knobs: Knobs, *, task, policy, tools, events, state_memory):
    # --- tools ---
    tools_text, active = tool_schema_renderer.render(
        tools,
        full=knobs.render_all_tools,
        active_for=None if knobs.render_all_tools else task.reference_actions,
    )

    # --- policy ---
    if knobs.full_policy_every_turn:
        policy_text = f"POLICY:\n{policy}"
        sys_intro = _SYSTEM_BASELINE
    else:
        policy_text = f"POLICY SUMMARY:\n{_summarize_policy(policy)}"
        sys_intro = _SYSTEM_OPTIMIZED

    system = f"{sys_intro}\n\n{policy_text}\n\n{tools_text}"

    # --- trace ---
    if knobs.include_full_trace:
        trace_text = context_policy.render_full_trace(events)
    else:
        trace_text = context_policy.render_compact_trace(events)

    # --- state grounding ---
    if knobs.persist_state:
        state_text = state_memory.render()
        grounding = state_memory.snapshot()
    else:
        state_text = ""
        grounding = {}

    user_parts = [f"USER REQUEST:\n{task.goal}"]
    if state_text:
        user_parts.append(state_text)
    if trace_text:
        user_parts.append(trace_text)
    user_parts.append(
        "Decide the next tool call (reuse ids from STATE when present), or give "
        "your final answer if the task is complete."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]
    return messages, active, grounding


def _summarize_policy(policy: str, max_bullets: int = 12) -> str:
    lines = [l.strip() for l in policy.splitlines()]
    kept = [l for l in lines if l.startswith(("#", "-", "*")) and len(l) > 2]
    if not kept:
        kept = [l for l in lines if l][:max_bullets]
    return "\n".join(kept[:max_bullets])
