"""Subprocess entrypoint for verifying a candidate after its patch is applied.

This module is intentionally run from a temporary patched repository copy. That
keeps imports honest: code changes in the candidate diff are loaded by Python
before the task rerun, instead of being approximated from parsed config changes
in the parent verifier process.
"""
from __future__ import annotations

import argparse

from ..adapters import task_loader
from ..common import load_config, read_json, write_json
from ..harness.knobs import resolve_knobs
from ..model_client import llm_client
from ..repair_data.verify import run_once


def _task_for_bundle(cfg: dict, bundle: dict):
    hcfg = dict(cfg)
    hcfg["domain"] = bundle["domain"]
    hcfg["task_ids"] = [bundle["task_id"]]
    hcfg["num_tasks"] = 1
    tasks = task_loader.load_tasks(hcfg)
    if not tasks:
        raise RuntimeError(f"task not found for bundle {bundle.get('workflow_id')}")
    return tasks[0]


def run(config_path: str, bundle_path: str, out_path: str) -> None:
    cfg = load_config(config_path)
    bundle = read_json(bundle_path)
    cfg["domain"] = bundle["domain"]
    task = _task_for_bundle(cfg, bundle)
    client = llm_client.build_client(cfg)
    result = run_once(cfg, task, resolve_knobs("baseline"), "patched", client=client)
    write_json(
        out_path,
        {
            "success": result.success,
            "metrics": result.metrics,
            "mode": result.mode,
            "model_name": result.model_name,
            "workflow_id": result.workflow_id,
            "domain": result.domain,
            "task_id": result.task_id,
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run(args.config, args.bundle, args.out)


if __name__ == "__main__":
    main()
