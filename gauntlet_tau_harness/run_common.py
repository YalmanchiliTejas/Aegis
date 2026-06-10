"""Shared driver for run_baseline / run_optimized.

Loads tasks from the configured (real) benchmark, runs each through the agent
loop in the given mode, persists traces, and writes a run-set summary.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .common import load_config, new_run_id, write_json
from .adapters import task_loader, tau_adapter
from .harness import agent_runner
from .harness.knobs import resolve_knobs
from .model_client import llm_client
from .tracing import trace_logger


def run_mode(mode: str, config_path: str, out_root: str) -> dict:
    cfg = load_config(config_path)
    backend = tau_adapter.select_backend(cfg)
    tasks = task_loader.load_tasks(cfg, backend=backend)
    client = llm_client.build_client(cfg)
    knobs = resolve_knobs(mode)
    save_full = cfg.get("run", {}).get("save_full_trace", True)

    print(
        f"[{mode}] backend={backend} model={llm_client.describe_client(client)} "
        f"domain={cfg.get('domain')} tasks={len(tasks)}"
    )

    summaries = []
    for task in tasks:
        env = tau_adapter.fresh_environment(cfg, backend)
        result = agent_runner.run_task(
            cfg=cfg, task=task, env=env, client=client, knobs=knobs, mode=mode
        )
        run_id = new_run_id(f"{mode}-{task.id}")
        run_dir = trace_logger.save_run(out_root, mode, run_id, result, save_full)
        summaries.append(
            {
                "run_id": run_id,
                "run_dir": str(run_dir),
                "task_id": task.id,
                "workflow_id": task.workflow_id,
                "success": result.success,
                "total_tokens": result.metrics["total_tokens"],
                "tool_calls": result.metrics["tool_calls"],
                "invalid_tool_calls": result.metrics["invalid_tool_calls"],
                "repeated_tool_calls": result.metrics["repeated_tool_calls"],
            }
        )
        flag = "PASS" if result.success else "fail"
        print(
            f"  task {task.id:>4}  {flag}  tokens={result.metrics['total_tokens']:>6} "
            f"tools={result.metrics['tool_calls']} invalid={result.metrics['invalid_tool_calls']}"
        )

    n = len(summaries)
    n_pass = sum(1 for s in summaries if s["success"])
    avg_tokens = round(sum(s["total_tokens"] for s in summaries) / n, 1) if n else 0
    summary = {
        "mode": mode,
        "backend": backend,
        "model_name": llm_client.describe_client(client),
        "domain": cfg.get("domain"),
        "num_tasks": n,
        "num_success": n_pass,
        "success_rate": round(n_pass / n, 3) if n else 0,
        "avg_tokens": avg_tokens,
        "runs": summaries,
    }
    write_json(Path(out_root) / f"{mode}_summary.json", summary)
    print(f"[{mode}] success {n_pass}/{n}  avg_tokens {avg_tokens}")
    return summary


def main(mode: str):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="gauntlet_tau_harness/config.yaml")
    ap.add_argument("--out", default=f"gauntlet_tau_harness/data/runs/{mode}")
    args = ap.parse_args()
    run_mode(mode, args.config, args.out)
