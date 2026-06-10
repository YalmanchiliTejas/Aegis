"""Unified benchmark facade.

`TauEnvironment` is a uniform handle over either the real tau2 backend or the
mock fallback. The rest of the harness only ever talks to this facade, so it is
generic across domains and works whether or not tau2 is installed.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Optional

from . import real_tau_env, mock_tau_env


def _ensure_tau2_on_path(cfg: dict) -> None:
    """Best-effort: add `<benchmark_root>/src` to sys.path so an editable or
    source checkout of tau2 imports even if not pip-installed."""
    from ..common import resolve_benchmark_root

    root = resolve_benchmark_root(cfg)
    for cand in (root / "src", root):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))


@dataclass
class TaskSpec:
    id: str
    domain: str
    goal: str
    reference_actions: list[dict]
    start_hash: str
    target_hash: str
    benchmark: str = "tau2-bench"

    @property
    def workflow_id(self) -> str:
        return f"{self.benchmark}:{self.domain}:{self.id}"


@dataclass
class ToolSpec:
    name: str
    schema: dict


class TauEnvironment:
    """One fresh, mutable environment instance for a single run."""

    def __init__(self, domain: str, backend, impl):
        self.domain = domain
        self.backend = backend  # "real" | "mock"
        self._impl = impl

    @property
    def is_real(self) -> bool:
        return self.backend == "real"

    def get_policy(self) -> str:
        return self._impl.get_policy()

    def list_tools(self) -> list[ToolSpec]:
        return [ToolSpec(t["name"], t["schema"]) for t in self._impl.list_tools()]

    def use_tool(self, name: str, **kwargs) -> tuple[str, Optional[str]]:
        return self._impl.use_tool(name, **kwargs)

    def get_db_hash(self) -> str:
        return self._impl.get_db_hash()


def select_backend(cfg: dict) -> str:
    """Decide whether the real tau2 backend is usable for the configured domain."""
    _ensure_tau2_on_path(cfg)
    domain = cfg.get("domain", "retail")
    if os.environ.get("GAUNTLET_FORCE_MOCK") == "1":
        return "mock"
    return "real" if real_tau_env.backend_available(domain) else "mock"


def fresh_environment(cfg: dict, backend: Optional[str] = None) -> TauEnvironment:
    """Construct a brand-new environment instance (each run/verify needs its own)."""
    _ensure_tau2_on_path(cfg)
    domain = cfg.get("domain", "retail")
    backend = backend or select_backend(cfg)
    if backend == "real":
        impl = real_tau_env.RealTauEnvironment(domain)
    else:
        impl = mock_tau_env.MockTauEnvironment(domain)
    return TauEnvironment(domain, backend, impl)
