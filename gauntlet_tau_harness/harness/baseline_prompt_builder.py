"""Baseline prompt builder (deliberately naive preset).

With the baseline knob set this sends, every turn: the full policy, the full JSON
schema of every tool, and the entire prior trace verbatim — and exposes NO
structured state to the agent (persist_state=False). That is what produces token
bloat + multi-hop id failures. The actual assembly is the shared, knob-driven
`prompt_builder.build_prompt`, so a repair that flips a knob takes effect here.
"""
from __future__ import annotations

from .knobs import Knobs, BASELINE
from .prompt_builder import build_prompt


class BaselinePromptBuilder:
    mode = "baseline"

    def __init__(self, knobs: Knobs | None = None):
        self.knobs = knobs or BASELINE.copy()

    def build(self, *, task, policy, tools, events, state_memory):
        return build_prompt(
            self.knobs, task=task, policy=policy, tools=tools,
            events=events, state_memory=state_memory,
        )
