"""End-to-end synthetic/bootstrap dataset generator.

For each task: run the flawed baseline harness on the REAL tau2 env, build a
Trace Repair Bundle from the failed run, then VERIFY a chosen repair and several
rejected repairs by actually re-running the task. Every candidate's verification
is grounded in the real DB hash + token delta. Accepted candidates become SFT;
accepted-vs-rejected become DPO.

This is the bootstrap path (SETUP Step 18): it labels chosen candidates
`synthetic_baseline_optimized`. The primary path (real Claude Code teacher
patches) lives in teacher_data/ and produces `teacher_verified_patch` candidates
that flow through the SAME verifier and the SAME dataset builders.

    python -m gauntlet_tau_harness.repair_data.generate_dataset \
      --config gauntlet_tau_harness/config.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..common import load_config, new_run_id, write_json
from ..adapters import task_loader, tau_adapter
from ..harness import agent_runner
from ..harness.knobs import resolve_knobs
from ..model_client import llm_client
from ..tracing import trace_logger
from . import scenarios
from .build_trace_bundle import build_bundle_from_run
from .schemas import CandidateRecord
from .verify import verify_repair
from .build_sft_dataset import build as build_sft
from .build_dpo_dataset import build as build_dpo


def _candidate(bundle, bundle_path, candidate_id, source, repair, verification):
    return CandidateRecord(
        candidate_id=candidate_id,
        workflow_id=bundle.workflow_id,
        bundle_path=str(bundle_path),
        source=source,
        teacher="synthetic" if source == "synthetic_baseline_optimized" else None,
        patch_diff="\n".join(p.unified_diff for p in repair.patches),
        changed_files=[p.path for p in repair.patches],
        repair_output=repair,
        verification=verification,
    )


def generate(config_path: str, out_root: str | None = None):
    cfg = load_config(config_path)
    root = Path(out_root or "gauntlet_tau_harness/data")
    runs_dir = root / "runs" / "baseline"
    bundles_dir = root / "bundles"
    cand_dir = root / "candidates"
    for d in (bundles_dir, cand_dir):
        d.mkdir(parents=True, exist_ok=True)

    tasks = task_loader.load_tasks(cfg)
    client = llm_client.build_client(cfg)
    base_knobs = resolve_knobs("baseline")

    n_bundles = n_accept = n_reject = 0
    print(f"[generate] domain={cfg.get('domain')} tasks={len(tasks)} "
          f"model={llm_client.describe_client(client)}")

    for task in tasks:
        # 1. flawed baseline run on the real env
        env = tau_adapter.fresh_environment(cfg)
        result = agent_runner.run_task(
            cfg=cfg, task=task, env=env, client=client, knobs=base_knobs, mode="baseline"
        )
        run_id = new_run_id(f"baseline-{task.id}")
        run_dir = trace_logger.save_run(runs_dir, "baseline", run_id, result, True)

        # 2. bundle from the failed/inefficient run
        bundle = build_bundle_from_run(run_dir, cfg)
        if bundle is None:
            continue
        bundle_id = f"{bundle.domain}_{bundle.task_id}_{run_id}"
        bundle_path = bundles_dir / f"{bundle_id}.json"
        write_json(bundle_path, bundle.model_dump())
        n_bundles += 1
        label = bundle.failure_report.primary

        # 3. chosen repair -> verify on the real task
        chosen = scenarios.chosen_for(label)
        v = verify_repair(cfg=cfg, task=task, repair=chosen, client=client)
        rec = _candidate(bundle, bundle_path, f"{bundle_id}__synthetic_001",
                         "synthetic_baseline_optimized", chosen, v)
        write_json(cand_dir / f"{rec.candidate_id}.json", rec.model_dump())
        n_accept += int(v.accepted)

        # 4. rejected repairs -> verify (expected to be rejected)
        for i, rej in enumerate(scenarios.rejected_for(label), start=1):
            vr = verify_repair(cfg=cfg, task=task, repair=rej, client=client)
            src = "noop_rejected" if rej.repair_type == "noop" else "student_attempt"
            cid = f"{bundle_id}__rejected_{rej.repair_type}_{i:03d}"
            rrec = _candidate(bundle, bundle_path, cid, src, rej, vr)
            write_json(cand_dir / f"{cid}.json", rrec.model_dump())
            n_reject += int(not vr.accepted)

        flag = "ACCEPT" if v.accepted else "reject"
        print(f"  task {task.id:>4}  {label:<26} chosen={flag} "
              f"succ {v.success_before}->{v.success_after} "
              f"tok {v.tokens_before}->{v.tokens_after} ({v.token_reduction_percent}%)")

    print(f"[generate] bundles={n_bundles} accepted_chosen={n_accept} rejected_negatives={n_reject}")

    sft_n = build_sft(str(cand_dir), str(root / "training" / "sft.jsonl"))
    dpo_n = build_dpo(str(cand_dir), str(root / "training" / "dpo.jsonl"))
    print(f"[generate] SFT rows={sft_n}  DPO rows={dpo_n}")
    return {"bundles": n_bundles, "sft": sft_n, "dpo": dpo_n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="gauntlet_tau_harness/config.yaml")
    ap.add_argument("--out", default="gauntlet_tau_harness/data")
    args = ap.parse_args()
    generate(args.config, args.out)


if __name__ == "__main__":
    main()
