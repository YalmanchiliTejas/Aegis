"""OpenAI-compatible chat-completions backend.

Works with the OpenAI API and any OpenAI-compatible server (vLLM, Together,
Groq, local llama.cpp servers, ...) via `base_url`. Uses native tool calling so
the agent can emit a tool call or a final answer each step.
"""
from __future__ import annotations

import json
import os
import time

from .base import AgentAction, ScriptContext


class OpenAICompatibleClient:
    def __init__(self, cfg: dict):
        m = cfg.get("model", {})
        self.model_name = m.get("model_name", "gpt-4o-mini")
        self.temperature = m.get("temperature", 0.2)
        self.max_tokens = m.get("max_tokens", 2048)
        base_url = m.get("base_url")
        api_key = os.environ.get(m.get("api_key_env", "OPENAI_API_KEY"))
        try:
            from openai import OpenAI
        except Exception as e:  # pragma: no cover
            raise RuntimeError(f"openai package not available: {e}") from e
        kwargs = {}
        if base_url:
            kwargs["base_url"] = base_url
        if api_key:
            kwargs["api_key"] = api_key
        self._client = OpenAI(**kwargs)

    def step(self, messages, tools, ctx: ScriptContext) -> AgentAction:
        t0 = time.time()
        tool_schemas = [t.schema for t in tools]
        resp = self._client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            tools=tool_schemas or None,
            tool_choice="auto" if tool_schemas else None,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        latency = time.time() - t0
        choice = resp.choices[0]
        msg = choice.message
        usage = resp.usage
        ptoks = getattr(usage, "prompt_tokens", 0) or 0
        ctoks = getattr(usage, "completion_tokens", 0) or 0

        if msg.tool_calls:
            tc = msg.tool_calls[0]
            try:
                args = json.loads(tc.function.arguments or "{}")
            except Exception:
                args = {}
            return AgentAction(
                kind="tool",
                tool_name=tc.function.name,
                tool_args=args,
                raw_output=tc.function.arguments or "",
                prompt_tokens=ptoks,
                completion_tokens=ctoks,
                latency_s=latency,
                model_name=self.model_name,
            )
        return AgentAction(
            kind="final",
            final_text=msg.content or "",
            raw_output=msg.content or "",
            prompt_tokens=ptoks,
            completion_tokens=ctoks,
            latency_s=latency,
            model_name=self.model_name,
        )
