"""Subprocess entrypoint that runs ONE task in the *current* (sandbox) repo.

Run from a temporary repo copy that already has the code defect (and optionally a
candidate patch) applied on disk, so Python imports the broken/patched harness
modules for real instead of approximating them. Dumps the full RunResult so the
parent can both build the answer-free bundle (from the broken "before" run) and
score the before/after pair.
"""
from __future__ import annotations

import argparse

from ..adapters import task_loader
from ..common import load_config, write_json
from ..harness.knobs import resolve_knobs
from ..model_client import llm_client
from .verify import run_once


def _task(cfg: dict, domain: str, task_id: str):
    hcfg = dict(cfg)
    hcfg["domain"] = domain
    hcfg["task_ids"] = [task_id]
    hcfg["num_tasks"] = 1
    tasks = task_loader.load_tasks(hcfg)
    if not tasks:
        raise RuntimeError(f"task {task_id} not found in domain {domain}")
    return tasks[0]


def run(config_path: str, domain: str, task_id: str, mode: str, out_path: str) -> None:
    cfg = load_config(config_path)
    cfg["domain"] = domain
    task = _task(cfg, domain, task_id)
    client = llm_client.build_client(cfg)
    r = run_once(cfg, task, resolve_knobs(mode), mode, client=client)
    write_json(out_path, {
        "success": r.success,
        "metrics": r.metrics,
        "records": r.records,
        "goal": r.goal,
        "tool_schemas": r.tool_schemas,
        "db_hash": r.db_hash,
        "target_hash": r.target_hash,
        "final_state": r.final_state,
        "workflow_id": r.workflow_id,
        "domain": r.domain,
        "task_id": r.task_id,
        "mode": r.mode,
        "model_name": r.model_name,
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--task-id", required=True)
    ap.add_argument("--mode", default="optimized")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run(args.config, args.domain, args.task_id, args.mode, args.out)


if __name__ == "__main__":
    main()
