"""Regression eval for harness repairs.

A repair must not break the core grounding contract. This eval runs the optimized
knob set on a couple of real tau2 tasks and asserts:
  - the strict DB-hash verifier still grades correctly (no hallucinated success),
  - persisted state grounds multi-hop ids (no empty-required-arg failures),
  - token usage stays well below the baseline.

Run directly:  python -m gauntlet_tau_harness.evals.test_grounding_regression
Or via pytest. Teacher patches that add behavior should extend this file.
"""
from __future__ import annotations

from ..common import load_config
from ..adapters import task_loader, tau_adapter
from ..harness import agent_runner
from ..harness.knobs import resolve_knobs
from ..model_client import llm_client


def _run(mode, n=3):
    cfg = load_config("gauntlet_tau_harness/config.yaml")
    cfg["num_tasks"] = n
    tasks = task_loader.load_tasks(cfg)
    client = llm_client.build_client(cfg)
    knobs = resolve_knobs(mode)
    results = []
    for t in tasks:
        env = tau_adapter.fresh_environment(cfg)
        results.append(
            agent_runner.run_task(cfg=cfg, task=t, env=env, client=client, knobs=knobs, mode=mode)
        )
    return results


def test_optimized_grounds_and_succeeds():
    res = _run("optimized")
    assert res, "no tasks loaded"
    assert all(r.success for r in res), "optimized should reach the target DB state"
    assert all(r.metrics["invalid_tool_calls"] == 0 for r in res), "no empty-required-arg calls"
    assert all(not r.metrics["hallucinated_success"] for r in res), "no hallucinated success"


def test_optimized_cheaper_than_baseline():
    opt = _run("optimized")
    base = _run("baseline")
    opt_tok = sum(r.metrics["total_tokens"] for r in opt)
    base_tok = sum(r.metrics["total_tokens"] for r in base)
    assert opt_tok < base_tok, "optimized should use fewer tokens than baseline"


if __name__ == "__main__":
    test_optimized_grounds_and_succeeds()
    test_optimized_cheaper_than_baseline()
    print("regression eval: PASS")
