"""Optimized prompt builder (compact + structured preset).

With the optimized knob set this sends a compressed policy summary, only the
active tools as compact signatures, a compacted trace, and a structured STATE
block of persisted ids (the agent-visible grounding channel). Assembly is the
shared, knob-driven `prompt_builder.build_prompt`.
"""
from __future__ import annotations

from .knobs import Knobs, OPTIMIZED
from .prompt_builder import build_prompt


class OptimizedPromptBuilder:
    mode = "optimized"

    def __init__(self, knobs: Knobs | None = None):
        self.knobs = knobs or OPTIMIZED.copy()

    def build(self, *, task, policy, tools, events, state_memory):
        return build_prompt(
            self.knobs, task=task, policy=policy, tools=tools,
            events=events, state_memory=state_memory,
        )
