"""Compact a full run trace down to the few events that matter for repair.

A Trace Repair Bundle should not carry the entire token-bloated trace; it should
carry a compact, information-dense view: the tool calls, their outcomes, the
errors, and the state updates. This is reused both by the optimized harness's
context policy and by the bundle builder.
"""
from __future__ import annotations


def compact(records: list[dict], max_events: int = 24) -> list[dict]:
    out = []
    for r in records:
        if not r.get("tool_name") and r.get("message_type") != "final":
            continue
        out.append(
            {
                "step": r.get("step"),
                "tool": r.get("tool_name"),
                "args": r.get("tool_args"),
                "result": r.get("tool_result_summary"),
                "error": r.get("error"),
                "invalid": r.get("invalid_tool_call", False),
                "repeated": r.get("repeated_tool_call", False),
                "state_updates": r.get("state_updates", {}),
            }
        )
    if len(out) > max_events:
        head = out[: max_events // 2]
        tail = out[-max_events // 2 :]
        out = head + [{"elided": len(out) - max_events}] + tail
    return out


def summarize_outcome(records: list[dict]) -> dict:
    return {
        "tool_calls": sum(1 for r in records if r.get("tool_name")),
        "invalid_tool_calls": sum(1 for r in records if r.get("invalid_tool_call")),
        "repeated_tool_calls": sum(1 for r in records if r.get("repeated_tool_call")),
        "error_steps": sum(1 for r in records if r.get("error")),
    }
