"""Structured state memory.

Extracts important id-like keys (user_id, order_id, item_id, ...) from tool
observations and exposes them as the agent-visible grounding channel. The
baseline harness does not use this (persist_state=False), which is why it cannot
chain multi-hop ids; the optimized harness does.

`important_keys` is a knob: which keys get persisted. Omitting a key (e.g.
`payment_method_id`) is a real, repairable limitation — a teacher patch that adds
the missing key fixes the dependent tasks.
"""
from __future__ import annotations

import json
import re

from ..model_client.base import looks_like_id


def _norm_key(key: str) -> str:
    k = key.lower()
    # item_ids -> item_id, order_ids -> order_id (but keep 'address')
    if k.endswith("s") and not k.endswith("ss"):
        k = k[:-1]
    return k


class StateMemory:
    def __init__(self, important_keys: list[str], enabled: bool = True):
        self.enabled = enabled
        self.important = {_norm_key(k) for k in important_keys}
        # Empty important_keys means "persist every id we see" (full capability).
        # A non-empty list restricts persistence, which is how a deliberately
        # limited harness (repair headroom) is expressed.
        self.capture_all = len(self.important) == 0
        self._store: dict[str, list[str]] = {}

    def update_from_observation(self, obs_text: str) -> dict:
        """Walk a (usually JSON) observation, persist any id-like values whose
        key is in `important_keys`. Returns the keys updated this step."""
        if not self.enabled or not obs_text:
            return {}
        updates: dict[str, list[str]] = {}
        # Some tools (find_user_id_by_*) return a bare id string rather than a
        # JSON object. Capture that as a returned id so it can be reused.
        bare = obs_text.strip().strip('"')
        if looks_like_id(bare):
            bucket = self._store.setdefault("returned_id", [])
            if bare not in bucket:
                bucket.append(bare)
                updates.setdefault("returned_id", []).append(bare)
        try:
            data = json.loads(obs_text)
            self._walk(data, updates)
        except Exception:
            self._regex_fallback(obs_text, updates)
        return updates

    def _walk(self, node, updates: dict):
        if isinstance(node, dict):
            for k, v in node.items():
                nk = _norm_key(str(k))
                if self.capture_all or nk in self.important:
                    self._add_value(nk, v, updates)
                self._walk(v, updates)
        elif isinstance(node, list):
            for item in node:
                self._walk(item, updates)

    def _add_value(self, key: str, value, updates: dict):
        vals = value if isinstance(value, list) else [value]
        for v in vals:
            if isinstance(v, (dict, list)):
                continue
            sv = str(v)
            if looks_like_id(sv) or key in self.important:
                if sv and looks_like_id(sv):
                    bucket = self._store.setdefault(key, [])
                    if sv not in bucket:
                        bucket.append(sv)
                        updates.setdefault(key, []).append(sv)

    def _regex_fallback(self, text: str, updates: dict):
        # Best-effort: pull "<key>": "<id>" pairs out of non-JSON text.
        for m in re.finditer(r'"?([a-z_]+_id|item_ids?)"?\s*[:=]\s*"?([#\w]+)"?', text):
            key = _norm_key(m.group(1))
            val = m.group(2)
            if key in self.important and looks_like_id(val):
                bucket = self._store.setdefault(key, [])
                if val not in bucket:
                    bucket.append(val)
                    updates.setdefault(key, []).append(val)

    def snapshot(self) -> dict:
        return {k: list(v) for k, v in self._store.items()}

    def render(self) -> str:
        if not self._store:
            return "STATE: (none)"
        lines = ["STATE (persisted ids):"]
        for k, v in self._store.items():
            lines.append(f"  {k}: {', '.join(v)}")
        return "\n".join(lines)
