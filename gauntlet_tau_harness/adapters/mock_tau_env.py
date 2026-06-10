"""Deterministic mock backend used only when the real tau2 package is missing.

It mimics the shape of the real adapter (policy, tools, use_tool, db hash, and a
small set of tasks with reference actions and target hashes) so the whole
pipeline stays runnable without a tau2 checkout. The mock is intentionally
small; the real backend is strongly preferred.
"""
from __future__ import annotations

import hashlib
import json
from typing import Optional

_POLICY = """# Mock retail agent policy

You are a retail support agent. You can look up users, look up orders, and
cancel pending orders. Always identify the user before mutating any order.
Only cancel orders that are in 'pending' status. Confirm the order id with the
user before cancelling.
""" * 4  # padded so baseline token-bloat is visible

_TOOLS = [
    {
        "name": "find_user_id_by_name_zip",
        "schema": {
            "type": "function",
            "function": {
                "name": "find_user_id_by_name_zip",
                "description": "Find a user id from first name, last name and zip code.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "first_name": {"type": "string"},
                        "last_name": {"type": "string"},
                        "zip": {"type": "string"},
                    },
                    "required": ["first_name", "last_name", "zip"],
                },
            },
        },
    },
    {
        "name": "get_order_details",
        "schema": {
            "type": "function",
            "function": {
                "name": "get_order_details",
                "description": "Get details (including order id) for a user's orders.",
                "parameters": {
                    "type": "object",
                    "properties": {"user_id": {"type": "string"}},
                    "required": ["user_id"],
                },
            },
        },
    },
    {
        "name": "cancel_pending_order",
        "schema": {
            "type": "function",
            "function": {
                "name": "cancel_pending_order",
                "description": "Cancel a pending order by its order id.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["order_id", "reason"],
                },
            },
        },
    },
]

# A tiny fixed DB. user "Yusuf Rossi"/19122 -> user_id mock_u1, order mock_o9.
_USERS = {("yusuf", "rossi", "19122"): "mock_u1"}
_ORDERS = {"mock_u1": [{"order_id": "mock_o9", "status": "pending"}]}


class MockTauEnvironment:
    def __init__(self, domain: str = "mock"):
        self.domain = domain
        self._cancelled: set[str] = set()

    def get_policy(self) -> str:
        return _POLICY

    def list_tools(self) -> list[dict]:
        return [dict(t) for t in _TOOLS]

    def use_tool(self, name: str, **kwargs) -> tuple[str, Optional[str]]:
        try:
            if name == "find_user_id_by_name_zip":
                key = (
                    str(kwargs.get("first_name", "")).lower(),
                    str(kwargs.get("last_name", "")).lower(),
                    str(kwargs.get("zip", "")),
                )
                uid = _USERS.get(key)
                if not uid:
                    return "", "ValueError: user not found"
                return json.dumps({"user_id": uid}), None
            if name == "get_order_details":
                uid = kwargs.get("user_id")
                if uid not in _ORDERS:
                    return "", "ValueError: unknown user_id"
                return json.dumps({"orders": _ORDERS[uid]}), None
            if name == "cancel_pending_order":
                oid = kwargs.get("order_id")
                if oid not in {o["order_id"] for os_ in _ORDERS.values() for o in os_}:
                    return "", "ValueError: unknown order_id"
                self._cancelled.add(oid)
                return json.dumps({"order_id": oid, "status": "cancelled"}), None
            return "", f"ValueError: unknown tool {name}"
        except Exception as e:
            return "", f"{type(e).__name__}: {e}"

    def get_db_hash(self) -> str:
        payload = json.dumps(sorted(self._cancelled))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def load_tasks(domain: str = "mock", mutating_only: bool = True) -> list[dict]:
    # One representative multi-hop task: identify user -> find order -> cancel.
    goal = (
        "Domain: mock\nReason for call:\n\tI am Yusuf Rossi (zip 19122). "
        "Please cancel my pending order. I no longer want it."
    )
    ref_actions = [
        {
            "name": "find_user_id_by_name_zip",
            "arguments": {"first_name": "Yusuf", "last_name": "Rossi", "zip": "19122"},
        },
        {"name": "get_order_details", "arguments": {"user_id": "mock_u1"}},
        {
            "name": "cancel_pending_order",
            "arguments": {"order_id": "mock_o9", "reason": "no longer wanted"},
        },
    ]
    start = MockTauEnvironment()
    start_hash = start.get_db_hash()
    target = MockTauEnvironment()
    for a in ref_actions:
        target.use_tool(a["name"], **a["arguments"])
    target_hash = target.get_db_hash()
    return [
        {
            "id": "mock-0",
            "domain": "mock",
            "goal": goal,
            "reference_actions": ref_actions,
            "start_hash": start_hash,
            "target_hash": target_hash,
        }
    ]
