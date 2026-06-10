"""Persist per-run traces, metrics, and final state.

Layout (per SETUP.md Step 6):

    data/runs/<mode>/<run_id>/trace.json
    data/runs/<mode>/<run_id>/metrics.json
    data/runs/<mode>/<run_id>/final_state.json
"""
from __future__ import annotations

from pathlib import Path

from ..common import write_json


def save_run(out_root, mode: str, run_id: str, result, save_full_trace: bool = True) -> Path:
    out_root = Path(out_root)
    # Target layout is data/runs/<mode>/<run_id>. If out_root already ends in the
    # mode (the common CLI form --out .../runs/baseline), don't double it.
    base = out_root if out_root.name == mode else out_root / mode
    run_dir = base / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    trace = {
        "run_id": run_id,
        "mode": mode,
        "task_id": result.task_id,
        "workflow_id": result.workflow_id,
        "domain": result.domain,
        "model_name": result.model_name,
        "success": result.success,
        "verification_method": result.verification_method,
        "final_answer": result.final_answer,
        "goal": result.goal,
        "tool_schemas": result.tool_schemas,
        "target_hash": result.target_hash,
        "events": result.records if save_full_trace else _slim(result.records),
    }
    write_json(run_dir / "trace.json", trace)

    metrics = {
        "run_id": run_id,
        "mode": mode,
        "task_id": result.task_id,
        "workflow_id": result.workflow_id,
        "domain": result.domain,
        "model_name": result.model_name,
        **result.metrics,
        "final_answer": result.final_answer,
    }
    write_json(run_dir / "metrics.json", metrics)

    write_json(
        run_dir / "final_state.json",
        {
            "run_id": run_id,
            "task_id": result.task_id,
            "db_hash": result.db_hash,
            "target_hash": result.target_hash,
            "persisted_state": result.final_state,
        },
    )
    return run_dir


def _slim(records: list[dict]) -> list[dict]:
    keep = {
        "step",
        "message_type",
        "tool_name",
        "tool_args",
        "tool_result_summary",
        "error",
        "token_estimate",
        "invalid_tool_call",
        "repeated_tool_call",
        "state_updates",
    }
    return [{k: r.get(k) for k in keep} for r in records]
