"""Real tau2-bench backend.

Wraps the installed `tau2` package. Exposes a small, stable surface the rest of
the harness depends on:

    - get_policy()            -> str   (full domain policy doc)
    - list_tools()            -> [{"name", "schema"}]
    - use_tool(name, **kw)    -> (result_str, error_str|None)
    - get_db_hash()           -> str   (state fingerprint used for grading)

Evaluation is grounded in the DB hash exactly as tau2 does it: a task's
reference assistant actions are replayed on a throwaway environment to obtain a
`target_hash`; a run passes iff its environment reaches that hash.

If `tau2` cannot be imported (wrong Python, not installed) we raise
`TauBackendUnavailable` and the facade in tau_adapter.py falls back to the mock.
"""
from __future__ import annotations

import importlib
import json
import os
from typing import Any, Optional

# tau2 uses loguru and dumps a large registry blob at INFO/DEBUG on import.
# Keep harness output clean unless the user opts in.
os.environ.setdefault("LOGURU_LEVEL", "WARNING")


class TauBackendUnavailable(RuntimeError):
    pass


# Map our friendly domain names to tau2 domain module paths.
_DOMAIN_MODULES = {
    "retail": "tau2.domains.retail.environment",
    "airline": "tau2.domains.airline.environment",
    "telecom": "tau2.domains.telecom.environment",
    "mock": "tau2.domains.mock.environment",
}


def _import_domain(domain: str):
    mod_path = _DOMAIN_MODULES.get(domain)
    if mod_path is None:
        raise TauBackendUnavailable(f"Unknown domain: {domain}")
    try:
        return importlib.import_module(mod_path)
    except Exception as e:  # ImportError, ModuleNotFoundError(audioop), etc.
        raise TauBackendUnavailable(f"Could not import {mod_path}: {e}") from e


def backend_available(domain: str = "retail") -> bool:
    try:
        _import_domain(domain)
        return True
    except TauBackendUnavailable:
        return False


def _stringify(result: Any) -> str:
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    try:
        if hasattr(result, "model_dump"):
            return json.dumps(result.model_dump(), default=str)
        return json.dumps(result, default=str)
    except Exception:
        return str(result)


class RealTauEnvironment:
    """Thin wrapper around a single tau2 domain environment instance."""

    def __init__(self, domain: str):
        self.domain = domain
        self._mod = _import_domain(domain)
        self._env = self._mod.get_environment()

    # --- introspection -------------------------------------------------
    def get_policy(self) -> str:
        try:
            return self._env.get_policy()
        except Exception:
            return getattr(self._env, "policy", "") or ""

    def list_tools(self) -> list[dict]:
        tools = []
        for t in self._env.get_tools():
            name = getattr(t, "name", None)
            schema = getattr(t, "openai_schema", None)  # property on tau2 tools
            if name is None or schema is None:
                continue
            tools.append({"name": name, "schema": schema})
        return tools

    # --- execution -----------------------------------------------------
    def use_tool(self, name: str, **kwargs) -> tuple[str, Optional[str]]:
        try:
            result = self._env.use_tool(name, **kwargs)
            return _stringify(result), None
        except Exception as e:
            return "", f"{type(e).__name__}: {e}"

    def get_db_hash(self) -> str:
        return self._env.get_db_hash()


def load_tasks(domain: str, mutating_only: bool = True,
               task_ids=None, limit: int | None = None) -> list[dict]:
    """Return raw task dicts with reference actions and a precomputed target hash.

    Only `mutating_only` tasks (where replaying the reference actions changes the
    DB hash) are returned by default, because DB equality only discriminates
    success for those.

    `task_ids` restricts to specific ids (and skips the expensive target-hash
    replay for everything else). `limit` early-stops after that many mutating
    tasks are collected. Both avoid the O(all-tasks) cost when only a few are
    needed.
    """
    mod = _import_domain(domain)
    raw_tasks = mod.get_tasks()
    wanted = {str(t) for t in task_ids} if task_ids else None
    out: list[dict] = []
    for task in raw_tasks:
        if wanted is not None and str(task.id) not in wanted:
            continue
        ec = getattr(task, "evaluation_criteria", None)
        actions = list(getattr(ec, "actions", None) or []) if ec else []
        ref_actions = [
            {"name": a.name, "arguments": dict(a.arguments or {})}
            for a in actions
            if getattr(a, "requestor", "assistant") == "assistant"
        ]
        if not ref_actions:
            continue

        start_env = RealTauEnvironment(domain)
        start_hash = start_env.get_db_hash()

        target_env = RealTauEnvironment(domain)
        replay_ok = True
        for a in ref_actions:
            _, err = target_env.use_tool(a["name"], **a["arguments"])
            if err:
                replay_ok = False
                break
        target_hash = target_env.get_db_hash()

        if mutating_only and (not replay_ok or target_hash == start_hash):
            continue

        out.append(
            {
                "id": str(task.id),
                "domain": domain,
                "goal": _task_goal(task),
                "reference_actions": ref_actions,
                "start_hash": start_hash,
                "target_hash": target_hash,
            }
        )
        if limit is not None and len(out) >= limit:
            break
    return out


def _task_goal(task) -> str:
    us = getattr(task, "user_scenario", None)
    instr = getattr(us, "instructions", None) if us else None
    if instr is not None:
        return str(instr)
    return str(getattr(task, "description", "") or "")
