"""Deterministic scripted agent backend.

This backend lets the entire pipeline run end-to-end against the REAL tau2
environment and the REAL DB-hash verifier without any model API key. It replays
a task's reference assistant actions, but it can only fill an id-like argument if
that id is *grounded* — present in the user's request or in the structured state
the harness chooses to expose to the agent (see harness/state_memory.py).

Consequence, which is the whole point of the baseline/optimized comparison:
  - The baseline harness exposes no structured state, so multi-hop ids (item
    ids, payment ids returned by earlier tools) cannot be grounded -> those
    tool calls fail -> the run does not reach the target DB hash -> failure.
  - The optimized harness persists those ids in state memory and exposes them,
    so later calls are grounded -> the run reaches the target hash -> success.

With a real model API key configured, this backend is not used; the
OpenAI-compatible (or local) backend drives the same loop with a real model.
"""
from __future__ import annotations

import json
import time

from .base import AgentAction, ScriptContext, resolve_arguments


class ScriptedClient:
    model_name = "scripted-oracle-replay"

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or {}

    def step(self, messages, tools, ctx: ScriptContext) -> AgentAction:
        t0 = time.time()
        prompt_text = "\n".join(m.get("content", "") for m in messages)
        prompt_tokens = _rough_tokens(prompt_text)

        ref = ctx.reference_actions
        if ctx.step_idx >= len(ref):
            out = "All required actions complete. Task done."
            return AgentAction(
                kind="final",
                final_text=out,
                raw_output=out,
                prompt_tokens=prompt_tokens,
                completion_tokens=_rough_tokens(out),
                latency_s=time.time() - t0,
                model_name=self.model_name,
            )

        action = ref[ctx.step_idx]
        resolved, _missing = resolve_arguments(
            action.get("arguments", {}), ctx.user_instruction, ctx.grounding
        )
        raw = json.dumps({"tool": action["name"], "arguments": resolved})
        return AgentAction(
            kind="tool",
            tool_name=action["name"],
            tool_args=resolved,
            raw_output=raw,
            prompt_tokens=prompt_tokens,
            completion_tokens=_rough_tokens(raw),
            latency_s=time.time() - t0,
            model_name=self.model_name,
        )


def _rough_tokens(text: str) -> int:
    return max(1, len(text) // 4)
