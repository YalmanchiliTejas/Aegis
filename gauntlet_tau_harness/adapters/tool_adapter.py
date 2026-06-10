"""Tool-schema normalization helpers shared by both harnesses.

tau2 tools already expose an OpenAI function-calling schema via `.openai_schema`.
These helpers give the rest of the harness a consistent view: extract the
parameter spec, the required-arg list, and a compact one-line summary used by the
optimized tool-schema renderer.
"""
from __future__ import annotations

from typing import Iterable

from .tau_adapter import ToolSpec


def function_block(tool: ToolSpec) -> dict:
    fn = tool.schema.get("function", tool.schema)
    return fn


def tool_description(tool: ToolSpec) -> str:
    return function_block(tool).get("description", "") or ""


def tool_parameters(tool: ToolSpec) -> dict:
    return function_block(tool).get("parameters", {}) or {}


def required_args(tool: ToolSpec) -> list[str]:
    return list(tool_parameters(tool).get("required", []) or [])


def arg_names(tool: ToolSpec) -> list[str]:
    return list((tool_parameters(tool).get("properties", {}) or {}).keys())


def compact_signature(tool: ToolSpec) -> str:
    """e.g. `cancel_pending_order(order_id, reason) - Cancel a pending order.`"""
    args = ", ".join(arg_names(tool))
    desc = tool_description(tool).strip().splitlines()
    first = desc[0] if desc else ""
    return f"{tool.name}({args}) - {first}".rstrip(" -")


def tools_by_name(tools: Iterable[ToolSpec]) -> dict[str, ToolSpec]:
    return {t.name: t for t in tools}
