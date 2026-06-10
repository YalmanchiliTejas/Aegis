"""Optional local Transformers backend.

A lightweight fallback that runs a local HF causal-LM as the agent. Tool calls
are parsed out of a JSON object the model is asked to emit. This path is only
used when `local_model.enabled: true`. It is intentionally simple — the
OpenAI-compatible backend is the primary "real model" path.
"""
from __future__ import annotations

import json
import re
import time

from .base import AgentAction, ScriptContext

_TOOL_INSTRUCTION = (
    "To call a tool, output ONLY a JSON object: "
    '{"tool": "<name>", "arguments": {...}}. '
    "When the task is complete, output a JSON object: "
    '{"final": "<message>"}.'
)


class LocalTransformersClient:
    def __init__(self, cfg: dict):
        lm = cfg.get("local_model", {})
        self.model_name = lm.get("model_name_or_path", "Qwen/Qwen2.5-Coder-7B-Instruct")
        self.max_tokens = cfg.get("model", {}).get("max_tokens", 512)
        self.temperature = cfg.get("model", {}).get("temperature", 0.2)
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as e:  # pragma: no cover
            raise RuntimeError(f"transformers/torch not available: {e}") from e
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name, device_map=lm.get("device_map", "auto")
        )

    def step(self, messages, tools, ctx: ScriptContext) -> AgentAction:
        t0 = time.time()
        sig_lines = "\n".join(
            f"- {t.schema.get('function', t.schema).get('name', t.name)}" for t in tools
        )
        sys_extra = f"\nAvailable tools:\n{sig_lines}\n{_TOOL_INSTRUCTION}"
        msgs = list(messages)
        if msgs and msgs[0].get("role") == "system":
            msgs[0] = {"role": "system", "content": msgs[0]["content"] + sys_extra}
        else:
            msgs.insert(0, {"role": "system", "content": sys_extra})

        prompt = self._tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tok(prompt, return_tensors="pt").to(self._model.device)
        ptoks = int(inputs["input_ids"].shape[-1])
        out = self._model.generate(
            **inputs,
            max_new_tokens=self.max_tokens,
            do_sample=self.temperature > 0,
            temperature=max(self.temperature, 1e-5),
        )
        gen = out[0][ptoks:]
        text = self._tok.decode(gen, skip_special_tokens=True)
        ctoks = int(gen.shape[-1])

        obj = _extract_json(text)
        if obj and "tool" in obj:
            return AgentAction(
                kind="tool",
                tool_name=obj.get("tool"),
                tool_args=obj.get("arguments", {}) or {},
                raw_output=text,
                prompt_tokens=ptoks,
                completion_tokens=ctoks,
                latency_s=time.time() - t0,
                model_name=self.model_name,
            )
        final = obj.get("final") if obj else text
        return AgentAction(
            kind="final",
            final_text=final or text,
            raw_output=text,
            prompt_tokens=ptoks,
            completion_tokens=ctoks,
            latency_s=time.time() - t0,
            model_name=self.model_name,
        )


def _extract_json(text: str):
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None
