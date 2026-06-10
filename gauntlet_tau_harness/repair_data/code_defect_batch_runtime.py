"""Batched candidate verifier: import tau2 ONCE, verify many candidates for one
bundle in a single warm process.

The slow part of the per-candidate path was spawning a fresh subprocess (and
re-importing tau2, ~2s) for every candidate. Here we import once, then for each
candidate apply its patch -> reload the harness modules -> run the task ->
reverse the patch -> reload. ~Nx fewer imports per bundle.

Run from inside a sandbox repo that already has the code DEFECT applied:
    python -m gauntlet_tau_harness.repair_data.code_defect_batch_runtime \
        --config <cfg> --domain <d> --task-id <t> --mode <m> \
        --spec <spec.json> --out <out.json>

spec.json = {"candidates": [{"id": "...", "patch": "<unified diff or empty>"}, ...]}
Output  = {"<id>": {"success", "metrics"} | {"error": "..."}, ...}
The defect-only "before" run is NOT done here (the caller already has it).
"""
from __future__ import annotations

import argparse
import importlib
import subprocess
from pathlib import Path

from ..adapters import task_loader, tau_adapter
from ..common import load_config, read_json, write_json
from ..harness import (agent_runner, context_policy, final_verifier, knobs as _knobs,
                       prompt_builder, retry_policy, state_memory, tool_schema_renderer)
from ..harness.knobs import resolve_knobs
from ..model_client import llm_client
from ..teacher_data.collect_candidate_patch import normalize_git_diff

# Reload in dependency order so each module's `from .x import y` re-binds to the
# freshly reloaded dependency; agent_runner (top consumer) must come last.
_RELOAD = [_knobs, context_policy, tool_schema_renderer, state_memory, retry_policy,
           final_verifier, prompt_builder, agent_runner]
_PATCH = "cand.patch"


_HARNESS_DIR = Path("gauntlet_tau_harness/harness")


def _reload() -> None:
    for m in _RELOAD:
        importlib.reload(m)


def _snapshot() -> dict:
    """Capture all harness source files (the defect-applied baseline)."""
    return {p.name: p.read_text() for p in _HARNESS_DIR.glob("*.py")}


def _restore(snap: dict) -> None:
    """Overwrite harness files back to the snapshot — bulletproof cleanup that
    doesn't depend on a patch reversing cleanly."""
    for name, content in snap.items():
        (_HARNESS_DIR / name).write_text(content)


def _apply(diff: str) -> bool:
    if not diff.strip():
        return True  # nothing to apply (defect-only run)
    Path(_PATCH).write_text(normalize_git_diff(diff))
    for extra in ([], ["--recount"]):
        if subprocess.run(["git", "apply", *extra, _PATCH], capture_output=True).returncode == 0:
            return True
    return False


def _run(cfg: dict, task, mode: str, client) -> dict:
    env = tau_adapter.fresh_environment(cfg)
    r = agent_runner.run_task(cfg=cfg, task=task, env=env, client=client,
                              knobs=resolve_knobs(mode), mode=mode)
    return {"success": r.success, "metrics": r.metrics}


def run(config_path: str, domain: str, task_id: str, mode: str,
        spec_path: str, out_path: str) -> None:
    cfg = load_config(config_path)
    cfg["domain"] = domain
    hcfg = dict(cfg)
    hcfg["task_ids"] = [task_id]
    hcfg["num_tasks"] = 1
    tasks = task_loader.load_tasks(hcfg)
    if not tasks:
        raise RuntimeError(f"task {task_id} not found in domain {domain}")
    task = tasks[0]
    client = llm_client.build_client(cfg)

    spec = read_json(spec_path)
    snap = _snapshot()  # defect-only harness state to restore between candidates
    out: dict = {}
    for cand in spec["candidates"]:
        cid, diff = cand["id"], cand.get("patch", "")
        # Each candidate is fully isolated: a syntax-error patch (reload raises) or a
        # hanging/crashing run can NOT take down its siblings. Restore + reload in
        # finally guarantees the next candidate starts from the clean defect state.
        try:
            if not _apply(diff):
                out[cid] = {"error": "patch_apply_failed"}
                continue
            _reload()
            out[cid] = _run(cfg, task, mode, client)
        except Exception as e:  # bad patch -> import/reload/run error -> reject it
            out[cid] = {"error": f"run_failed:{str(e)[:200]}"}
        finally:
            _restore(snap)
            try:
                _reload()
            except Exception:
                pass
            write_json(out_path, out)  # persist incrementally so nothing is lost


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--task-id", required=True)
    ap.add_argument("--mode", default="optimized")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run(args.config, args.domain, args.task_id, args.mode, args.spec, args.out)


if __name__ == "__main__":
    main()
