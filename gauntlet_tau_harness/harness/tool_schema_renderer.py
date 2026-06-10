"""Render tool schemas into the prompt.

Baseline renders the full JSON schema for every tool every turn (token bloat).
Optimized renders compact one-line signatures and, optionally, only the tools
relevant to the current task (active subset), which both saves tokens and
reduces wrong-tool errors.
"""
from __future__ import annotations

import json

from ..adapters import tool_adapter
from ..adapters.tau_adapter import ToolSpec


def render_full(tools: list[ToolSpec]) -> str:
    blocks = [json.dumps(t.schema, indent=2) for t in tools]
    return "AVAILABLE TOOLS (full schemas):\n" + "\n".join(blocks)


def render_compact(tools: list[ToolSpec]) -> str:
    lines = [tool_adapter.compact_signature(t) for t in tools]
    return "AVAILABLE TOOLS:\n" + "\n".join(f"- {l}" for l in lines)


def select_active(tools: list[ToolSpec], reference_actions: list[dict]) -> list[ToolSpec]:
    """Render only the tools the task actually needs (plus a couple of common
    read tools), determined from the task's reference actions. Falls back to all
    tools when no references are available."""
    if not reference_actions:
        return tools
    needed = {a["name"] for a in reference_actions}
    # Always keep the common lookup tools available so the agent can ground ids.
    common = {
        "find_user_id_by_name_zip",
        "get_user_details",
        "get_order_details",
        "get_order_detail",
    }
    keep = needed | (common & {t.name for t in tools})
    active = [t for t in tools if t.name in keep]
    return active or tools


def render(tools: list[ToolSpec], *, full: bool, active_for=None) -> tuple[str, list[ToolSpec]]:
    selected = tools
    if active_for is not None:
        selected = select_active(tools, active_for)
    text = render_full(selected) if full else render_compact(selected)
    return text, selected
