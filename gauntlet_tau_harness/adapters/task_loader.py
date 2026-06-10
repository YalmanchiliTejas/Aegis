"""Load a small, reproducible set of tasks from the configured domain."""
from __future__ import annotations

from typing import Optional

from . import real_tau_env, mock_tau_env
from .tau_adapter import TaskSpec, select_backend


def load_tasks(cfg: dict, backend: Optional[str] = None) -> list[TaskSpec]:
    domain = cfg.get("domain", "retail")
    backend = backend or select_backend(cfg)
    task_ids = cfg.get("task_ids")
    limit = None if task_ids else cfg.get("num_tasks")
    if backend == "real":
        raw = real_tau_env.load_tasks(
            domain, mutating_only=True,
            task_ids=[str(t) for t in task_ids] if task_ids else None,
            limit=int(limit) if limit else None,
        )
    else:
        raw = mock_tau_env.load_tasks(domain, mutating_only=True)

    specs = [
        TaskSpec(
            id=r["id"],
            domain=r["domain"],
            goal=r["goal"],
            reference_actions=r["reference_actions"],
            start_hash=r["start_hash"],
            target_hash=r["target_hash"],
            benchmark=cfg.get("benchmark_name", "tau2-bench"),
        )
        for r in raw
    ]

    task_ids = cfg.get("task_ids")
    if task_ids:
        wanted = {str(t) for t in task_ids}
        specs = [s for s in specs if s.id in wanted]
    else:
        n = int(cfg.get("num_tasks", 10))
        specs = specs[:n]
    return specs
