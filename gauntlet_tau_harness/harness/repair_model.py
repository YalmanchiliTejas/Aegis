"""The fine-tuned small repair-coder as a drop-in proposer.

This is the "swap Claude (the teacher) for our small model" boundary. `RepairModel`
exposes the SAME `propose(bundle, n) -> list[RepairOutput]` signature as
`repair_data.code_teacher.CodeTeacher`, so it slots directly into the verify path
and the live loop (`meta_harness_loop.py`).

The contract differs from the teacher's in one important way:

  * The TEACHER returns search/replace `edits` and we compute the diff for it
    (it was never trained, so we keep its output tiny and reconstruct the patch).
  * The STUDENT was fine-tuned to emit a COMPLETE `RepairOutput` JSON directly
    (system = `SFT_SYSTEM`, target = `RepairOutput.model_dump_json()`), with the
    unified diff already inside `patches[].unified_diff`. So here we parse the
    generation straight into a `RepairOutput` — exactly like `eval_fixrate`.

Serving: the adapter trained by `train/modal_train.py` (repair-train:/out/sft or
/out/dpo) is served behind an OpenAI-compatible vLLM endpoint (merge + serve via
`deploy/modal_qwen_vllm.py`, or any vLLM `--enable-lora`). Point a `student`
backend at it under `config.teacher.backends`:

    teacher:
      backends:
        student:
          base_url: "https://<you>--repair-coder-vllm-serve.modal.run/v1"
          api_key_env: "MODAL_API_KEY"
          model: "repair-coder"        # served model id

Invalid / non-JSON generations are dropped (the verifier filters the rest), so a
ramble past the token cap simply costs that sample, never the run.
"""
from __future__ import annotations

import json
import os
import re

from ..common import load_env
from ..repair_data.dataset_common import SFT_SYSTEM
from ..repair_data.schemas import RepairOutput


def _parse_repair(text: str) -> RepairOutput | None:
    """Parse one generation into a RepairOutput, tolerating code fences and
    leading/trailing prose. Returns None if it isn't valid RepairOutput JSON."""
    if not text:
        return None
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S)
    try:
        return RepairOutput.model_validate_json(t)
    except Exception:
        pass
    m = re.search(r"\{.*\}", t, flags=re.S)  # outermost object
    if m:
        try:
            return RepairOutput.model_validate_json(m.group(0))
        except Exception:
            return None
    return None


class RepairModel:
    """The fine-tuned repair-coder, served behind an OpenAI-compatible endpoint."""

    def __init__(self, backend_cfg: dict):
        self.model = backend_cfg.get("model", "repair-coder")
        self.temperature = backend_cfg.get("temperature", 0.4)
        self.max_tokens = backend_cfg.get("max_tokens", 4096)
        base_url = backend_cfg.get("base_url")
        api_key = os.environ.get(backend_cfg.get("api_key_env", "MODAL_API_KEY"), "EMPTY")
        from openai import OpenAI
        kwargs = {
            "api_key": api_key or "EMPTY",
            "timeout": backend_cfg.get("timeout", 180),
            "max_retries": backend_cfg.get("max_retries", 1),
        }
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)

    @property
    def name(self) -> str:
        return self.model

    def propose(self, bundle: dict, n: int = 1) -> list[RepairOutput]:
        """Sample n repairs for a bundle. The bundle is sent verbatim as the user
        turn (same shape the model was trained on); invalid samples are dropped."""
        messages = [
            {"role": "system", "content": SFT_SYSTEM},
            {"role": "user", "content": json.dumps(bundle, ensure_ascii=False)},
        ]
        # n>1 wants diversity; greedy (n==1) is deterministic and reproducible.
        temperature = self.temperature if n > 1 else 0.0
        try:
            resp = self._client.chat.completions.create(
                model=self.model, messages=messages, n=n,
                temperature=temperature, max_tokens=self.max_tokens,
            )
        except Exception as e:
            print(f"  [repair_model] request failed: {str(e)[:160]}")
            return []
        out: list[RepairOutput] = []
        for choice in resp.choices:
            repair = _parse_repair(choice.message.content or "")
            if repair and (repair.patches or repair.config_changes):
                out.append(repair)
        return out


def build_repair_model(cfg: dict, name: str = "student") -> RepairModel | None:
    """Build the student proposer from config.teacher.backends[name]."""
    load_env()  # pull MODAL_API_KEY / OPENAI_API_KEY from .env if not already set
    backend = cfg.get("teacher", {}).get("backends", {}).get(name)
    if not backend:
        have = list(cfg.get("teacher", {}).get("backends", {}))
        print(f"  [repair_model] no backend '{name}' configured (have: {have})")
        return None
    if not backend.get("base_url"):
        print(f"  [repair_model] backend '{name}' has no base_url — serve the adapter "
              f"and set it in config.yaml (see repair_model.py docstring)")
        return None
    try:
        return RepairModel(backend)
    except Exception as e:
        print(f"  [repair_model] could not init backend '{name}': {str(e)[:160]}")
        return None
