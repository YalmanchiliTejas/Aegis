"""Repeated / invalid tool-call detection.

Baseline does nothing here (lets the agent loop on the same failing call).
Optimized detects a repeated failing call and, after `max_repeated_calls`,
forces the agent off that action.
"""
from __future__ import annotations

import json

from ..adapters.tau_adapter import ToolSpec
from ..adapters import tool_adapter


class RetryPolicy:
    def __init__(self, enabled: bool, max_repeated: int = 2):
        self.enabled = enabled
        self.max_repeated = max_repeated
        self._counts: dict[str, int] = {}

    @staticmethod
    def _key(name: str, args: dict) -> str:
        return name + "::" + json.dumps(args or {}, sort_keys=True, default=str)

    def record(self, name: str, args: dict) -> int:
        k = self._key(name, args)
        self._counts[k] = self._counts.get(k, 0) + 1
        return self._counts[k]

    def is_repeated(self, name: str, args: dict) -> bool:
        return self._counts.get(self._key(name, args), 0) > 1

    def should_block(self, name: str, args: dict) -> bool:
        if not self.enabled:
            return False
        return self._counts.get(self._key(name, args), 0) > self.max_repeated


def validate_call(name: str, args: dict, tools_by_name: dict[str, ToolSpec]) -> str | None:
    """Return an error string if the call is structurally invalid, else None."""
    tool = tools_by_name.get(name)
    if tool is None:
        return f"unknown tool '{name}'"
    required = tool_adapter.required_args(tool)
    missing = [r for r in required if r not in (args or {}) or args.get(r) in ("", None, [])]
    if missing:
        return f"missing/empty required args: {', '.join(missing)}"
    return None
