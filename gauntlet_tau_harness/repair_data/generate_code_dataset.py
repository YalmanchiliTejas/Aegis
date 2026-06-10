"""End-to-end CODE-DEFECT dataset generator.

For each (code defect x task):
  1. run the broken harness on the REAL tau2 env under the good (optimized) preset
     -> an answer-free Trace Repair Bundle whose `relevant_harness_files` contain
        the BUGGY source and whose failure label is a COARSE symptom (no leak of
        which fix is required);
  2. verify the golden code patch (chosen) + plausible-wrong code patches and a
     verifier-weakening edit + a no-op (rejected) by re-running the task in a
     sandbox with the defect applied;
  3. accepted -> SFT; accepted-vs-rejected -> DPO.

Unlike generate_dataset.py (knob `config_changes`), every chosen/rejected target
here is a real unified diff to a harness module, so the dataset teaches code
synthesis rather than knob selection.

    python -m gauntlet_tau_harness.repair_data.generate_code_dataset \
      --config gauntlet_tau_harness/config.yaml --limit 8
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

from ..adapters import task_loader
from ..common import load_config, read_json, write_json
from .build_trace_bundle import bundle_from_result
from .code_defects import CODE_DEFECTS, CodeDefect, noop_repair
from .code_teacher import build_teacher
from .dataset_common import (
    DPO_SYSTEM,
    SFT_SYSTEM,
    build_dpo_rows,
    build_sft_rows,
    load_candidates,
)
from .schemas import CandidateRecord, RepairOutput
from .verify import evaluate_pair, static_risk_flags
from .verify_code_defect import run_broken, run_bundle_batch
from .schemas import VerificationResult


def _result_ns(before: dict) -> SimpleNamespace:
    return SimpleNamespace(**before)


def _bundle_has_accepted(cand_dir: Path, bundle_id: str) -> tuple[bool, bool]:
    """(any_candidate_exists, any_accepted) for a bundle, by scanning its files."""
    files = list(cand_dir.glob(f"{bundle_id}__*.json"))
    if not files:
        return False, False
    for p in files:
        try:
            v = read_json(p).get("verification") or {}
            if v.get("accepted"):
                return True, True
        except Exception:
            continue
    return True, False


def _decouple_label(bundle, symptom: str) -> None:
    """Strip the true failure type from the bundle so the model must diagnose from
    the trace. Only a coarse symptom remains."""
    bundle.failure_report.primary = symptom
    bundle.failure_report.labels = [symptom]
    bundle.failure_report.reasons = {symptom: "The run did not meet its objective; diagnose from the trace and harness source."}


def _inject_broken_source(bundle, defect: CodeDefect) -> None:
    """Replace the target file's content in the bundle with the BUGGY source so the
    teacher actually sees the code that produced the failure."""
    broken = defect.broken_source()
    for hf in bundle.relevant_harness_files:
        if hf.path == defect.target_rel:
            hf.content = broken
            return
    # Target not in the default include list: add it.
    from .schemas import HarnessFile
    bundle.relevant_harness_files.append(HarnessFile(path=defect.target_rel, content=broken))


def _candidate(bundle_id: str, bundle_path: Path, suffix: str, source: str,
               teacher: str | None, repair: RepairOutput, workflow_id: str) -> CandidateRecord:
    return CandidateRecord(
        candidate_id=f"{bundle_id}__{suffix}",
        workflow_id=workflow_id,
        bundle_path=str(bundle_path),
        source=source,
        teacher=teacher,
        patch_diff="\n".join(p.unified_diff for p in repair.patches),
        changed_files=[p.path for p in repair.patches],
        repair_output=repair,
        verification=None,
    )


def _verify_candidate(before: dict, data: dict | None, repair: RepairOutput, cfg: dict,
                      changed_files, patch_diff) -> VerificationResult:
    """Score one candidate from its batch result (no rerun)."""
    if not repair.patches and not repair.config_changes:
        return VerificationResult(accepted=False, rejection_reason="empty_patch",
                                  risk_flags=["empty_patch"])
    if not data or "error" in data:
        risk = static_risk_flags(repair, cfg, extra_changed_files=changed_files,
                                 extra_patch_text=patch_diff)
        err = (data or {}).get("error", "no_result")
        return VerificationResult(accepted=False,
                                  rejection_reason="; ".join(risk) or err,
                                  risk_flags=risk + [err])
    before_ns = SimpleNamespace(success=before["success"], metrics=before["metrics"])
    after_ns = SimpleNamespace(success=data["success"], metrics=data["metrics"])
    return evaluate_pair(before_ns, after_ns, repair, cfg, rule="codex",
                         extra_changed_files=changed_files, extra_patch_text=patch_diff)


def _process_bundle(cfg, defect, task, *, domain, bundles_dir, cand_dir, teacher,
                    samples, seed_golden, only_unsolved, tag):
    """Process one (defect, task) bundle end-to-end. Thread-safe: only touches its
    own bundle/candidate files. Returns a stats dict (or None if gated out)."""
    bundle_id = f"{domain}_{task.id}_{defect.label}"
    bundle_path = bundles_dir / f"{bundle_id}.json"

    if only_unsolved:
        exists, accepted = _bundle_has_accepted(cand_dir, bundle_id)
        if not exists or accepted:
            return None

    before, bflags = run_broken(cfg, defect, domain, task.id)
    if before is None:
        return {"skipped": True, "reason": f"broken_run_failed:{bflags}",
                "defect": defect.label, "task": task.id}

    bundle = bundle_from_result(_result_ns(before), cfg, failure_override=defect.symptom)
    _decouple_label(bundle, defect.symptom)
    _inject_broken_source(bundle, defect)
    bundle_dict = bundle.model_dump()
    n_bundles = 0
    if not only_unsolved:
        write_json(bundle_path, bundle_dict)
        n_bundles = 1

    specs: list[tuple[str, str, RepairOutput, bool]] = []
    if seed_golden and not only_unsolved:
        specs.append(("golden", "synthetic_baseline_optimized", defect.chosen_repair(), False))
    if teacher is not None:
        for i, repair in enumerate(teacher.propose(bundle_dict, samples), 1):
            specs.append((f"{tag}_{i:02d}", "student_attempt", repair, True))
    if not only_unsolved:
        for kind, repair in defect.wrong_repairs():
            specs.append((kind, "student_attempt", repair, False))
        specs.append(("noop", "noop_rejected", noop_repair(), False))

    recs = [
        _candidate(bundle_id, bundle_path, suffix, source,
                   teacher.name if is_teacher else "synthetic_code", repair, task.workflow_id)
        for suffix, source, repair, is_teacher in specs
    ]
    batch_list = [(r.candidate_id, r.patch_diff) for r in recs if r.patch_diff.strip()]
    batch = run_bundle_batch(cfg, defect, domain, task.id, batch_list) if batch_list else {}

    n_accept = n_reject = t_total = t_accept = 0
    chosen_acc = False
    for (suffix, source, repair, is_teacher), rec in zip(specs, recs):
        rec.verification = _verify_candidate(
            before, batch.get(rec.candidate_id), repair, cfg, rec.changed_files, rec.patch_diff)
        acc = bool(rec.verification.accepted)
        if is_teacher:
            rec.source = "teacher_verified_patch" if acc else "student_attempt"
            t_total += 1
            t_accept += int(acc)
        write_json(cand_dir / f"{rec.candidate_id}.json", rec.model_dump())
        n_accept += int(acc)
        n_reject += int(not acc)
        chosen_acc = chosen_acc or acc

    return {"skipped": False, "bundle_id": bundle_id, "oracle_label": defect.label,
            "n_bundles": n_bundles, "n_accept": n_accept, "n_reject": n_reject,
            "t_total": t_total, "t_accept": t_accept, "chosen_acc": chosen_acc,
            "before_succ": before["success"], "before_tok": before["metrics"]["total_tokens"],
            "defect": defect.label, "task": task.id}


def generate(config_path: str, *, limit: int | None = None, out_root: str | None = None,
             teacher_name: str | None = None, samples: int = 3, seed_golden: bool = True,
             domain: str | None = None, only_unsolved: bool = False, concurrency: int = 8):
    cfg = load_config(config_path)
    if domain:
        cfg["domain"] = domain
        cfg["task_ids"] = None
    root = Path(out_root or "gauntlet_tau_harness/data")
    bundles_dir = root / "bundles_code"
    cand_dir = root / "candidates_code"
    train_dir = root / "training"
    for d in (bundles_dir, cand_dir, train_dir):
        d.mkdir(parents=True, exist_ok=True)

    if limit:  # default num_tasks is small; make sure load_tasks returns enough
        cfg["num_tasks"] = max(int(cfg.get("num_tasks", 10)), limit)
    tasks = task_loader.load_tasks(cfg)
    if limit:
        tasks = tasks[:limit]

    # Teacher = the LLM proposer (Qwen/OpenAI). None -> golden-seed only (bootstrap).
    teacher = build_teacher(cfg, teacher_name) if teacher_name and teacher_name != "golden" else None
    if teacher_name and teacher_name != "golden" and teacher is None:
        print("  [teacher] unavailable -> falling back to golden seed only")

    oracle = {}  # bundle_id -> true defect label (kept OUT of the bundle)
    n_bundles = n_accept = n_reject = 0
    t_total = t_accept = 0
    domain = cfg.get("domain")
    tag = (teacher_name or "teacher").replace("/", "_")  # candidate-id prefix per backend
    print(f"[code-gen] domain={domain} tasks={len(tasks)} defects={len(CODE_DEFECTS)} "
          f"teacher={teacher.name if teacher else 'golden-seed'} samples={samples} "
          f"concurrency={concurrency}")

    # Bundles are independent -> run them concurrently. The heavy work (tau2
    # subprocesses + the Qwen API call) releases the GIL, so a thread pool gives
    # real parallelism AND saturates the vLLM endpoint (it batches the concurrent
    # requests), which is what makes the run fast and cheap.
    work = [(defect, task) for defect in CODE_DEFECTS for task in tasks]
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [
            ex.submit(_process_bundle, cfg, defect, task, domain=domain,
                      bundles_dir=bundles_dir, cand_dir=cand_dir, teacher=teacher,
                      samples=samples, seed_golden=seed_golden,
                      only_unsolved=only_unsolved, tag=tag)
            for defect, task in work
        ]
        done = 0
        for fut in as_completed(futs):
            r = fut.result()
            done += 1
            if r is None:
                continue
            if r.get("skipped"):
                print(f"  [skip] {r['defect']} task={r['task']} ({r['reason']})")
                continue
            n_bundles += r["n_bundles"]
            n_accept += r["n_accept"]
            n_reject += r["n_reject"]
            t_total += r["t_total"]
            t_accept += r["t_accept"]
            oracle[r["bundle_id"]] = r["oracle_label"]
            print(f"  [{done}/{len(work)}] {r['defect']:<26} task={r['task']} "
                  f"chosen={'ACCEPT' if r['chosen_acc'] else 'reject'} "
                  f"before_succ={r['before_succ']} before_tok={r['before_tok']}")

    write_json(root / "training" / "code_defect_oracle.json", oracle)
    if teacher is not None:
        rate = round(100.0 * t_accept / t_total, 1) if t_total else 0.0
        print(f"[code-gen] teacher={teacher.name} verified-pass {t_accept}/{t_total} ({rate}%)")

    # 3. datasets (only this run's code candidates)
    cands = load_candidates(cand_dir)
    sft_rows = build_sft_rows(cands, system=SFT_SYSTEM)
    dpo_rows = build_dpo_rows(cands, system=DPO_SYSTEM)
    _write_jsonl(train_dir / "sft_code.jsonl", sft_rows)
    _write_jsonl(train_dir / "dpo_code.jsonl", dpo_rows)

    print(f"[code-gen] bundles={n_bundles} accepted_chosen={n_accept} rejected={n_reject}")
    print(f"[code-gen] SFT rows={len(sft_rows)}  DPO rows={len(dpo_rows)}")
    return {"bundles": n_bundles, "sft": len(sft_rows), "dpo": len(dpo_rows)}


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="gauntlet_tau_harness/config.yaml")
    ap.add_argument("--limit", type=int, default=None, help="cap tasks per defect")
    ap.add_argument("--out", default="gauntlet_tau_harness/data")
    ap.add_argument("--teacher", default="golden",
                    help="LLM proposer: golden (seed only) | qwen | openai "
                         "(names a backend under config.teacher.backends)")
    ap.add_argument("--samples", type=int, default=3, help="teacher proposals per bundle")
    ap.add_argument("--no-seed-golden", action="store_true",
                    help="omit the deterministic golden chosen seed")
    ap.add_argument("--domain", default=None,
                    help="comma-separated domains to sweep, e.g. retail,airline,telecom "
                         "(default: the single domain in config.yaml)")
    ap.add_argument("--concurrency", type=int, default=8,
                    help="bundles processed in parallel (saturates the vLLM endpoint "
                         "+ runs local verification concurrently)")
    ap.add_argument("--only-unsolved", action="store_true",
                    help="escalation pass: only run on bundles a prior pass left with no "
                         "accepted candidate (e.g. --teacher openai --only-unsolved after a "
                         "qwen pass). Reuses pass-1 bundles/negatives; adds teacher candidates.")
    args = ap.parse_args()
    domains = [d.strip() for d in args.domain.split(",")] if args.domain else [None]
    result = {}
    for dom in domains:
        # Each call accumulates into the same candidates dir and rebuilds the
        # datasets, so the final call's SFT/DPO counts cover all domains.
        result = generate(args.config, limit=args.limit, out_root=args.out,
                          teacher_name=args.teacher, samples=args.samples,
                          seed_golden=not args.no_seed_golden, domain=dom,
                          only_unsolved=args.only_unsolved, concurrency=args.concurrency)
    print(f"[code-gen] FINAL totals across {domains}: sft={result.get('sft')} dpo={result.get('dpo')}")


if __name__ == "__main__":
    main()
