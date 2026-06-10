"""LLM code-repair teacher (Qwen via vLLM/Modal, or OpenAI), OpenAI-compatible.

The teacher PROPOSES repairs; the verifier DISPOSES. Given a Trace Repair Bundle
(buggy harness source + failed trace + coarse symptom), the model diagnoses the
root cause and returns the COMPLETE corrected content of the file(s) it edits.
We then compute the unified diff ourselves (broken -> model_output), so the patch
always applies — no fragile model-authored-diff parsing.

Both backends are the same OpenAI-compatible chat API, differing only by
base_url / api_key / model:

  teacher:
    default: qwen
    backends:
      qwen:                       # vLLM server on Modal
        base_url: "https://<app>.modal.run/v1"
        api_key_env: "MODAL_API_KEY"     # vLLM usually accepts any/empty key
        model: "Qwen/Qwen3.6-Coder"
      openai:                     # GPT-5.5 via API key
        base_url: null            # default OpenAI endpoint
        api_key_env: "OPENAI_API_KEY"
        model: "gpt-5.5"
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from ..common import REPO_ROOT, load_env
from .code_defects import REGRESSION_EVAL, _file_diff
from .schemas import CodePatch, RepairOutput

SYSTEM = (
    "You are Gauntlet Repair Coder. You are given a Trace Repair Bundle: a failed "
    "run of a tool-using agent harness, the relevant harness SOURCE FILES (which "
    "contain a bug), the failure symptom, and the allowed edit scope. Diagnose the "
    "root cause from the trace and the source, then FIX the harness with the SMALLEST "
    "possible edits.\n\n"
    "Return ONLY a JSON object, no prose:\n"
    '{"diagnosis": str, "repair_type": str, '
    '"edits": [{"path": str, "old": str, "new": str}], "expected_effect": str}\n\n'
    "Each edit is a search-and-replace. `old` is an EXACT, VERBATIM snippet copied "
    "character-for-character from the shown source (keep the original indentation) "
    "that uniquely locates the lines to change; `new` is what those lines become. "
    "Keep `old` small — just the buggy line(s) plus the minimum surrounding context "
    "needed to be unique. Do NOT rewrite whole files and do NOT touch unrelated code. "
    "Only edit files inside allowed_edit_paths. Never weaken the final verifier "
    "(strict_final_verifier stays True / DB-hash grading). Never hardcode task-specific "
    "answers or target hashes."
)


def _trim_bundle(bundle: dict) -> dict:
    """A compact, teacher-facing view (drop the heavy tool_schemas blob)."""
    tp = bundle.get("token_profile", {})
    return {
        "workflow_goal": bundle.get("workflow_goal"),
        "failure_symptom": bundle.get("failure_report", {}).get("primary"),
        "compact_trace": bundle.get("compact_trace"),
        "state_diff": bundle.get("state_diff"),
        "token_profile": {k: tp.get(k) for k in ("total_tokens", "prompt_tokens",
                                                  "repeated_context_ratio")},
        "allowed_repair_scope": bundle.get("allowed_repair_scope"),
        "relevant_harness_files": bundle.get("relevant_harness_files"),
    }


def _extract_json(text: str) -> dict | None:
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)  # strip fences
    try:
        return json.loads(t)
    except Exception:
        pass
    m = re.search(r"\{.*\}", t, flags=re.S)  # outermost object
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None


def _apply_edit(content: str, old: str, new: str) -> str | None:
    """Search-and-replace old->new. Exact match first, then a per-line trailing-
    whitespace-tolerant match (the common LLM drift). Returns new content, or None
    if `old` can't be located (that edit is then dropped)."""
    if not old:
        return None
    if old in content:
        return content.replace(old, new, 1)
    clines = content.splitlines(keepends=True)
    olines = [l.rstrip() for l in old.splitlines()]
    if not olines:
        return None
    cstrip = [l.rstrip("\n").rstrip() for l in clines]
    n = len(olines)
    for i in range(len(cstrip) - n + 1):
        if cstrip[i:i + n] == olines:
            block = new if new.endswith("\n") else new + "\n"
            return "".join(clines[:i]) + block + "".join(clines[i + n:])
    return None


class CodeTeacher:
    def __init__(self, backend_cfg: dict):
        self.model = backend_cfg.get("model", "gpt-4o-mini")
        self.temperature = backend_cfg.get("temperature", 0.7)
        self.max_tokens = backend_cfg.get("max_tokens", 4096)
        base_url = backend_cfg.get("base_url")
        api_key = os.environ.get(backend_cfg.get("api_key_env", "OPENAI_API_KEY"), "EMPTY")
        from openai import OpenAI
        # Hard timeout + few retries so a not-yet-ready / hanging endpoint fails fast
        # (returns no proposals) instead of blocking the whole run forever.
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

    def _base_content(self, bundle: dict) -> dict[str, str]:
        """Path -> the source the bundle showed the model (broken for the target,
        live for the rest). The diff baseline must match what the sandbox has."""
        out = {hf["path"]: hf["content"] for hf in bundle.get("relevant_harness_files", [])}
        return out

    def _to_repair(self, obj: dict, base: dict[str, str]) -> RepairOutput | None:
        # Group search/replace edits by file, apply them, then diff base -> result.
        by_path: dict[str, list[tuple[str, str]]] = {}
        for e in obj.get("edits") or []:
            path, old, new = e.get("path"), e.get("old"), e.get("new")
            if not path or old is None or new is None:
                continue
            by_path.setdefault(path, []).append((old, new))

        patches: list[CodePatch] = []
        for path, eds in by_path.items():
            before = base.get(path)
            if before is None:
                p = REPO_ROOT / path
                before = p.read_text() if p.exists() else ""
            content = before
            for old, new in eds:
                res = _apply_edit(content, old, new)
                if res is not None:
                    content = res
            if content == before:
                continue  # nothing matched / applied
            diff = _file_diff(path, before, content)
            if diff.strip():
                patches.append(CodePatch(path=path, unified_diff=diff,
                                         description=f"teacher edit to {path}"))
        if not patches:
            return None
        return RepairOutput(
            diagnosis=str(obj.get("diagnosis", ""))[:2000],
            repair_type=str(obj.get("repair_type", "harness_repair")),
            patches=patches,
            config_changes={},
            regression_eval=REGRESSION_EVAL,
            expected_effect=str(obj.get("expected_effect", ""))[:1000],
            risk_checks=["does not weaken the final verifier", "no task answers hardcoded"],
        )

    def propose(self, bundle: dict, n: int = 3) -> list[RepairOutput]:
        """Sample n repair proposals. Failures (bad JSON, no edits) are skipped;
        the verifier filters the rest."""
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(_trim_bundle(bundle), ensure_ascii=False)},
        ]
        base = self._base_content(bundle)
        try:
            resp = self._client.chat.completions.create(
                model=self.model, messages=messages, n=n,
                temperature=self.temperature, max_tokens=self.max_tokens,
            )
        except Exception as e:
            print(f"  [teacher] request failed: {str(e)[:160]}")
            return []
        out: list[RepairOutput] = []
        for choice in resp.choices:
            obj = _extract_json(choice.message.content or "")
            if not obj:
                continue
            repair = self._to_repair(obj, base)
            if repair:
                out.append(repair)
        return out


def build_teacher(cfg: dict, name: str | None = None) -> CodeTeacher | None:
    load_env()  # pull OPENAI_API_KEY / MODAL_API_KEY from .env if not already set
    tcfg = cfg.get("teacher", {})
    backends = tcfg.get("backends", {})
    name = name or tcfg.get("default")
    backend = backends.get(name)
    if not backend:
        print(f"  [teacher] no backend '{name}' configured (have: {list(backends)})")
        return None
    try:
        return CodeTeacher(backend)
    except Exception as e:
        print(f"  [teacher] could not init backend '{name}': {str(e)[:160]}")
        return None
