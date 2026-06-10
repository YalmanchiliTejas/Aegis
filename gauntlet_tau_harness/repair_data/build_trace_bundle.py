"""Build Trace Repair Bundles from actual failed/inefficient baseline runs.

    python -m gauntlet_tau_harness.repair_data.build_trace_bundle \
      --runs gauntlet_tau_harness/data/runs/baseline \
      --out gauntlet_tau_harness/data/bundles

A bundle is the answer-free X: the failed run's compact trace, failure report,
token profile, tool schemas, and the current harness source — everything a
teacher needs to diagnose the flaw, but NOT the fix.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..common import load_config, read_json, write_json, PKG_DIR
from ..tracing import compact_trace, failure_classifier
from .schemas import (
    FailureReport,
    HarnessFile,
    TokenProfile,
    TraceRepairBundle,
)

# Harness source files included so the teacher can author a real code patch.
RELEVANT_HARNESS_FILES = [
    "harness/baseline_prompt_builder.py",
    "harness/optimized_prompt_builder.py",
    "harness/context_policy.py",
    "harness/tool_schema_renderer.py",
    "harness/state_memory.py",
    "harness/retry_policy.py",
    "harness/final_verifier.py",
    "harness/knobs.py",
    "config.yaml",
]


def _load_harness_files() -> list[HarnessFile]:
    files = []
    for rel in RELEVANT_HARNESS_FILES:
        p = PKG_DIR / rel
        if p.exists():
            files.append(HarnessFile(path=f"gauntlet_tau_harness/{rel}", content=p.read_text()))
    return files


def bundle_from_result(
    result, cfg: dict, *,
    failure_override: str | None = None,
    include_harness_files: bool = True,
    extra_metadata: dict | None = None,
) -> TraceRepairBundle:
    """Build a bundle directly from an in-memory RunResult (no disk round-trip).

    Used by the Codex generator for synthetic corrupted-harness bundles. The
    bundle stays answer-free; `failure_override` lets a corruption assert the
    intended failure label.
    """
    records = result.records
    metrics = result.metrics
    failure = failure_classifier.classify(metrics, records)
    if failure_override:
        primary = failure_override
        labels = [failure_override] + [l for l in failure["labels"] if l != failure_override]
        failure = {**failure, "primary": primary, "labels": labels}
    profile = metrics.get("token_profile", {})
    repair_cfg = cfg.get("repair", {})
    meta = {
        "mode": result.mode,
        "model_name": result.model_name,
        "success": metrics.get("success"),
        "hallucinated_success": metrics.get("hallucinated_success", False),
        "tool_calls": metrics.get("tool_calls"),
        "invalid_tool_calls": metrics.get("invalid_tool_calls"),
        "repeated_tool_calls": metrics.get("repeated_tool_calls"),
    }
    if extra_metadata:
        meta.update(extra_metadata)
    return TraceRepairBundle(
        workflow_id=result.workflow_id,
        benchmark=cfg.get("benchmark_name", "tau2-bench"),
        domain=result.domain,
        task_id=str(result.task_id),
        workflow_goal=result.goal,
        tool_schemas=result.tool_schemas,
        compact_trace=compact_trace.compact(records),
        state_diff={
            "observed_db_hash": result.db_hash,
            "target_db_hash": result.target_hash,
            "reached_target": result.db_hash == result.target_hash,
            "persisted_state": result.final_state,
        },
        failure_report=FailureReport(**failure),
        token_profile=TokenProfile(**{k: profile.get(k, 0) for k in TokenProfile.model_fields}),
        relevant_harness_files=_load_harness_files() if include_harness_files else [],
        allowed_repair_scope={
            "allowed_edit_paths": repair_cfg.get("allowed_edit_paths", []),
            "forbidden_edit_paths": repair_cfg.get("forbidden_edit_paths", []),
            "material_token_reduction_percent": repair_cfg.get(
                "material_token_reduction_percent", 20
            ),
        },
        metadata=meta,
    )


def build_bundle_from_run(run_dir: Path, cfg: dict) -> TraceRepairBundle | None:
    trace = read_json(run_dir / "trace.json")
    metrics = read_json(run_dir / "metrics.json")
    final_state = read_json(run_dir / "final_state.json")

    records = trace.get("events", [])
    failure = failure_classifier.classify(metrics, records)

    # Only failed or clearly inefficient runs become bundles.
    inefficient = metrics.get("repeated_context_ratio", 0) >= 0.3 or metrics.get(
        "prompt_tokens", 0
    ) >= 12000
    if metrics.get("success") and not inefficient:
        return None

    profile = metrics.get("token_profile", {})
    repair_cfg = cfg.get("repair", {})

    bundle = TraceRepairBundle(
        workflow_id=trace["workflow_id"],
        benchmark=cfg.get("benchmark_name", "tau2-bench"),
        domain=trace["domain"],
        task_id=str(trace["task_id"]),
        workflow_goal=trace.get("goal", ""),
        tool_schemas=trace.get("tool_schemas", []),
        compact_trace=compact_trace.compact(records),
        state_diff={
            "observed_db_hash": final_state.get("db_hash"),
            "target_db_hash": final_state.get("target_hash"),
            "reached_target": final_state.get("db_hash") == final_state.get("target_hash"),
            "persisted_state": final_state.get("persisted_state", {}),
        },
        failure_report=FailureReport(**failure),
        token_profile=TokenProfile(**{k: profile.get(k, 0) for k in TokenProfile.model_fields}),
        relevant_harness_files=_load_harness_files(),
        allowed_repair_scope={
            "allowed_edit_paths": repair_cfg.get("allowed_edit_paths", []),
            "forbidden_edit_paths": repair_cfg.get("forbidden_edit_paths", []),
            "material_token_reduction_percent": repair_cfg.get(
                "material_token_reduction_percent", 20
            ),
        },
        metadata={
            "run_id": trace["run_id"],
            "mode": trace["mode"],
            "model_name": trace.get("model_name", ""),
            "source_run_dir": str(run_dir),
            "success": metrics.get("success"),
            "hallucinated_success": metrics.get("hallucinated_success", False),
            "tool_calls": metrics.get("tool_calls"),
            "invalid_tool_calls": metrics.get("invalid_tool_calls"),
        },
    )
    return bundle


def iter_run_dirs(runs_root: Path):
    """Yield run dirs containing trace.json under runs_root (mode subdirs ok)."""
    for p in sorted(runs_root.rglob("trace.json")):
        yield p.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="gauntlet_tau_harness/data/runs/baseline")
    ap.add_argument("--out", default="gauntlet_tau_harness/data/bundles")
    ap.add_argument("--config", default="gauntlet_tau_harness/config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    n = 0
    for run_dir in iter_run_dirs(Path(args.runs)):
        bundle = build_bundle_from_run(run_dir, cfg)
        if bundle is None:
            continue
        run_id = bundle.metadata["run_id"]
        bundle_id = f"{bundle.domain}_{bundle.task_id}_{run_id}"
        path = out / f"{bundle_id}.json"
        write_json(path, bundle.model_dump())
        n += 1
        print(f"  bundle {path.name}  failure={bundle.failure_report.primary}")
    print(f"[build_trace_bundle] wrote {n} bundles to {out}")


if __name__ == "__main__":
    main()
