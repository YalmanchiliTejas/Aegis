"""Trace/context policy: how much of the prior conversation goes into each prompt.

Baseline replays the entire raw trace every turn (repeated context = token
bloat). Optimized compacts it to the last few important events plus the
structured state block.
"""
from __future__ import annotations


def render_full_trace(events: list[dict]) -> str:
    if not events:
        return ""
    lines = ["FULL PRIOR TRACE:"]
    for e in events:
        if e["type"] == "tool":
            lines.append(f"[step {e['step']}] CALL {e['tool']}({_args(e['args'])})")
            lines.append(f"[step {e['step']}] OBSERVATION: {e['observation']}")
        elif e["type"] == "error":
            lines.append(f"[step {e['step']}] ERROR: {e['error']}")
    return "\n".join(lines)


def render_compact_trace(events: list[dict], keep_last: int = 4) -> str:
    if not events:
        return ""
    tail = events[-keep_last:]
    lines = ["RECENT EVENTS (compacted):"]
    for e in tail:
        if e["type"] == "tool":
            lines.append(f"- {e['tool']} -> {_summarize(e['observation'])}")
        elif e["type"] == "error":
            lines.append(f"- ERROR: {_summarize(e['error'])}")
    if len(events) > keep_last:
        lines.insert(1, f"({len(events) - keep_last} earlier events elided)")
    return "\n".join(lines)


def _args(args: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in (args or {}).items())


def _summarize(text: str, limit: int = 160) -> str:
    text = (text or "").replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "…"
