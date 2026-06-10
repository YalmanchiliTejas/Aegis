"""Codex teacher dataset generator (main loop).

    python -m gauntlet_tau_harness.teacher_data.generate_codex_dataset \
      --config gauntlet_tau_harness/teacher_data/codex_dataset_config.yaml

Loop: build answer-free Trace Repair Bundles (real failed/inefficient corrupted
runs over real tau2 tasks, covering all seven failure types) -> for each, create
an isolated workspace -> run the teacher (real Codex CLI by default; simulated
author only when explicitly enabled for smoke tests) to produce candidate
patches -> collect the git diff -> VERIFY by re-running the real task ->
accumulate accepted/rejected candidates until the SFT/DPO targets are met (or
budget/limits hit). Resumable and never overwrites existing candidates.

Every dataset row comes from a verified rerun. No Codex transcript or reasoning
is stored — only the typed RepairOutput and the verifier's verdict.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

from ..common import load_config, write_json, write_jsonl
from ..adapters import task_loader
from ..model_client import llm_client
from ..harness.knobs import resolve_knobs
from ..repair_data.corruptions import CORRUPTIONS_BY_LABEL
from ..repair_data.verify import apply_config_changes, run_once
from ..repair_data.build_trace_bundle import bundle_from_result
from ..repair_data.dataset_common import (
    load_candidates, build_sft_rows, build_dpo_rows,
    CODEX_SFT_SYSTEM, CODEX_DPO_SYSTEM, is_accepted,
)
from .codex_runner import CodexRunner
from .create_codex_workspace import create_workspace, remove_workspace
from .collect_codex_candidate import collect as collect_candidate
from .verify_codex_candidate import verify as verify_candidate
from .quota_manager import QuotaManager
from .quality_filter import filter_candidates
from ..common import read_json

# Generic rejected repairs (wrong or unsafe), used for every corruption.
# Real corruptions first; the DPO builder drops a no-op when a real reject
# exists, so keep "noop" last to avoid wasting a negative slot.
REJECTED_INTENTS = [
    ("weaken", {"strict_final_verifier": False}, False),
    ("wrongfix", {"prevent_repeated_calls": True, "max_repeated_calls": 5}, False),
    ("wrongfix2", {"render_all_tools": True}, False),
    ("noop", {}, False),
]

_USAGE_LIMIT_HINTS = (
    "usage limit",
    "rate limit",
    "rate_limit",
    "quota",
    "insufficient_quota",
    "billing",
    "429",
    "too many requests",
)


class StopGeneration(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _intents(corruption, candidates_per_bundle: int):
    chosen = ("chosen", corruption.repair_changes, True)
    rejected = REJECTED_INTENTS[:max(candidates_per_bundle, 1)]
    return [chosen] + rejected


def _source_for(accepted: bool, rec) -> str:
    if accepted:
        return "teacher_verified_patch"
    if not rec.patch_diff.strip():
        return "noop_rejected"
    return "student_attempt"


def _is_usage_limit_error(message: str) -> bool:
    lower = (message or "").lower()
    return any(h in lower for h in _USAGE_LIMIT_HINTS)


def _run_real_codex_or_stop(runner: CodexRunner, workspace: Path, quota: QuotaManager) -> None:
    ok, err = runner.run_real(workspace)
    quota.record_run()
    if ok:
        return
    # err already holds the tail of codex's output (real cause last); keep the end.
    reason = f"codex_run_failed:{err[-160:] or 'unknown'}"
    quota.record_failure(reason)
    quota.save()
    if _is_usage_limit_error(err):
        raise StopGeneration("codex_usage_limit")
    raise RuntimeError(reason)


def _process_bundle(*, harness_cfg, ccfg, task, corruption, client, runner,
                    use_real, quota, paths) -> None:
    domain = task.domain
    bundle_id = f"{domain}_{task.id}_{corruption.label}"
    candidates_dir = Path(paths["candidates_dir"])
    bundles_dir = Path(paths["bundles_dir"])
    ws_dir = Path(paths["workspaces_dir"]) / f"codex_{bundle_id}"

    flawed_dict = corruption.flawed_knobs(task)
    flawed_kn = apply_config_changes(resolve_knobs("baseline"), flawed_dict)

    # The flawed run is both the bundle's source trace AND the verify `before`.
    before = run_once(harness_cfg, task, flawed_kn, "flawed", client=client)
    bundle = bundle_from_result(
        before, harness_cfg,
        failure_override=corruption.label,
        extra_metadata={
            "flawed_knobs": flawed_dict,
            "corruption_label": corruption.label,
            "data_source": "synthetic_corrupted_real_task",
            "teacher_backend": "codex" if use_real else "codex_simulated",
        },
    )
    bundle_path = bundles_dir / f"{bundle_id}.json"
    if not bundle_path.exists():
        write_json(bundle_path, bundle.model_dump())
    bundle_json = bundle.model_dump()

    create_workspace(str(bundle_path), str(ws_dir), flawed_knobs=flawed_dict,
                     workspace_mode=ccfg["codex"].get("workspace_mode", "minimal"))

    teacher = "codex" if use_real else "codex_simulated"
    n_cand = int(ccfg["generation"].get("candidates_per_bundle", 3))
    n_neg = int(ccfg["generation"].get("negatives_per_bundle", 2))
    if use_real:
        # Codex authors the high-quality "chosen" repairs; cheap deterministic
        # corruptions supply verified negatives so each bundle yields DPO pairs.
        attempts = [(f"{i:03d}", None, None, "codex") for i in range(n_cand)]
        attempts += [(f"neg_{name}", cc, add_eval, "sim")
                     for name, cc, add_eval in REJECTED_INTENTS[:n_neg]]
    else:
        attempts = [(name, cc, add_eval, "sim")
                    for name, cc, add_eval in _intents(corruption, n_cand)]

    try:
        for name, cc, add_eval, kind in attempts:
            cand_id = f"{bundle_id}__{teacher}_{name}"
            out = candidates_dir / f"{cand_id}.json"
            if out.exists():  # resume / no overwrite
                continue
            cont, _ = quota.should_continue()
            if not cont:
                break

            runner.reset(ws_dir)
            if kind == "codex":
                _run_real_codex_or_stop(runner, ws_dir, quota)
            else:
                runner.apply_simulated(ws_dir, cc, add_eval=add_eval, label=corruption.label)
                quota.record_run()

            rec = collect_candidate(str(ws_dir), str(bundle_path), cand_id, out=None,
                                    teacher=teacher)
            rec, _ = verify_candidate(harness_cfg, bundle_json, rec, client=client, before=before)
            accepted = bool(rec.verification and rec.verification.accepted)
            rec.source = _source_for(accepted, rec)
            write_json(out, rec.model_dump())
            quota.record_candidate(accepted, rec.verification.rejection_reason if rec.verification else "no_verification")

        quota.mark_bundle_done(bundle_id, domain)
    finally:
        remove_workspace(ws_dir)


def _process_existing_bundle(*, harness_cfg, ccfg, bundle_path: Path, client,
                             runner, quota, paths) -> None:
    bundle = read_json(bundle_path)
    bundle_id = bundle_path.stem
    ws_root = Path(paths["workspaces_dir"])
    candidates_dir = Path(paths["candidates_dir"])
    n_cand = int(ccfg["generation"].get("candidates_per_bundle", 3))
    n_neg = int(ccfg["generation"].get("negatives_per_bundle", 2))
    neg_label = bundle.get("metadata", {}).get("corruption_label", "repair")

    if quota.is_bundle_done(bundle_id):
        return

    create_workspace(
        str(bundle_path),
        str(ws_root / f"codex_{bundle_id}"),
        workspace_mode=ccfg["codex"].get("workspace_mode", "minimal"),
    )
    ws_dir = ws_root / f"codex_{bundle_id}"
    hcfg = dict(harness_cfg)
    hcfg["domain"] = bundle["domain"]
    # Codex attempts (positives) + deterministic verified negatives (DPO contrast).
    attempts = [(f"{i:03d}", None, None, "codex") for i in range(n_cand)]
    attempts += [(f"neg_{name}", cc, add_eval, "sim")
                 for name, cc, add_eval in REJECTED_INTENTS[:n_neg]]
    try:
        for name, cc, add_eval, kind in attempts:
            cont, _ = quota.should_continue()
            if not cont:
                break
            cand_id = f"{bundle_id}__codex_{name}"
            out = candidates_dir / f"{cand_id}.json"
            if out.exists():
                continue
            runner.reset(ws_dir)
            if kind == "codex":
                _run_real_codex_or_stop(runner, ws_dir, quota)
            else:
                runner.apply_simulated(ws_dir, cc, add_eval=add_eval, label=neg_label)
                quota.record_run()
            rec = collect_candidate(str(ws_dir), str(bundle_path), cand_id, out=None,
                                    teacher="codex")
            rec, _ = verify_candidate(hcfg, bundle, rec, client=client)
            accepted = bool(rec.verification and rec.verification.accepted)
            rec.source = _source_for(accepted, rec)
            write_json(out, rec.model_dump())
            quota.record_candidate(
                accepted,
                rec.verification.rejection_reason if rec.verification else "no_verification",
            )
        quota.mark_bundle_done(bundle_id, bundle.get("domain"))
    finally:
        remove_workspace(ws_dir)


def _rebuild_datasets(paths) -> tuple[int, int, dict]:
    cands = [c for c in load_candidates(paths["candidates_dir"])
             if (c.teacher or "") == "codex"]
    kept, dropped = filter_candidates(cands)
    sft = build_sft_rows(kept, system=CODEX_SFT_SYSTEM)
    dpo = build_dpo_rows(kept, system=CODEX_DPO_SYSTEM)
    write_jsonl(paths["sft_out"], sft)
    write_jsonl(paths["dpo_out"], dpo)
    return len(sft), len(dpo), {"kept": kept, "dropped": dropped}


def _write_manifest_and_report(paths, quota, kept, dropped):
    accepted = [c for c in kept if is_accepted(c)]
    rejected = [c for c in kept if not is_accepted(c)]
    # failure distribution + domains from bundles
    fail_dist, domains, src_labels = {}, {}, {}
    tok_reds, succ_imps = [], []
    for c in accepted:
        try:
            b = read_json(c.bundle_path)
        except Exception:
            b = {}
        label = b.get("metadata", {}).get("corruption_label") or b.get("failure_report", {}).get("primary", "unknown")
        fail_dist[label] = fail_dist.get(label, 0) + 1
        domains[b.get("domain", "?")] = domains.get(b.get("domain", "?"), 0) + 1
        src_labels[c.teacher or "?"] = src_labels.get(c.teacher or "?", 0) + 1
        v = c.verification
        if v:
            tok_reds.append(v.token_reduction_percent)
            succ_imps.append(1 if (v.success_after and not v.success_before) else 0)
    n_acc = len(accepted)
    total_cands = quota.state["accepted_candidates"] + quota.state["rejected_candidates"]
    manifest = {
        "sft_examples": quota.state["sft_rows"],
        "dpo_pairs": quota.state["dpo_pairs"],
        "domains": domains,
        "failure_type_distribution": fail_dist,
        "accepted_candidates": quota.state["accepted_candidates"],
        "rejected_candidates": quota.state["rejected_candidates"],
        "avg_token_reduction_percent": round(sum(tok_reds) / len(tok_reds), 2) if tok_reds else 0.0,
        "avg_success_improvement_rate": round(sum(succ_imps) / len(succ_imps), 3) if succ_imps else 0.0,
        "verifier_pass_rate": round(n_acc / total_cands, 3) if total_cands else 0.0,
        "codex_runs_used": quota.state["total_codex_runs"],
        "estimated_cost": quota.state.get("estimated_cost", 0.0),
        "data_source_labels": src_labels,
        "dropped_by_quality_filter": dropped,
        "targets": {"sft": quota.target_sft, "dpo": quota.target_dpo},
        "targets_met": quota.targets_met(),
    }
    write_json(paths["manifest_out"], manifest)

    L = ["# Codex Dataset — Quality Report", "",
         f"- SFT examples: **{manifest['sft_examples']}** (target {quota.target_sft})",
         f"- DPO pairs: **{manifest['dpo_pairs']}** (target {quota.target_dpo})",
         f"- Accepted candidates: {manifest['accepted_candidates']}  |  Rejected: {manifest['rejected_candidates']}",
         f"- Verifier pass rate: {manifest['verifier_pass_rate']}",
         f"- Avg token reduction (accepted): {manifest['avg_token_reduction_percent']}%",
         f"- Avg success-improvement rate (accepted): {manifest['avg_success_improvement_rate']}",
         f"- Codex runs used: {manifest['codex_runs_used']}",
         f"- Teacher backends: {manifest['data_source_labels']}",
         "", "## Domains", ""]
    for d, n in sorted(domains.items()):
        L.append(f"- {d}: {n}")
    L += ["", "## Failure-type distribution (accepted)", ""]
    for k, n in sorted(fail_dist.items()):
        L.append(f"- {k}: {n}")
    L += ["", "## Dropped by quality filter", ""]
    if dropped:
        for k, n in sorted(dropped.items()):
            L.append(f"- {k}: {n}")
    else:
        L.append("- none")
    Path(paths["quality_report_out"]).write_text("\n".join(L) + "\n")


def generate(config_path: str, rebuild_every: int = 25, *, resume: bool = True):
    ccfg = load_config(config_path)
    harness_cfg = load_config(ccfg["harness_config"])
    gen = ccfg["generation"]
    paths = ccfg["paths"]
    for key in ("candidates_dir", "bundles_dir", "workspaces_dir", "training_dir"):
        Path(paths[key]).mkdir(parents=True, exist_ok=True)

    quota = QuotaManager(paths["state_file"], gen, resume=resume)
    runner = CodexRunner(ccfg["codex"])
    use_real = runner.available()
    if not use_real and not ccfg["codex"].get("allow_simulated_fallback", False):
        raise RuntimeError(
            "Real Codex CLI is required for this dataset. Set codex.enabled=true "
            "with a valid codex_command, or set codex.allow_simulated_fallback=true "
            "only for local smoke tests."
        )
    client = llm_client.build_client(harness_cfg)
    print(f"[codex] teacher={'real-codex' if use_real else 'simulated'} "
          f"targets sft>={quota.target_sft} dpo>={quota.target_dpo} "
          f"resume={resume}(sft={quota.state['sft_rows']},dpo={quota.state['dpo_pairs']})")

    failure_types = [l for l in gen.get("failure_types", []) if l in CORRUPTIONS_BY_LABEL]
    bundles_since_rebuild = 0
    stop_reason = "exhausted_supply"

    if gen.get("prefer_real_bundles", True):
        real_paths = []
        for raw in sorted(glob.glob(gen.get("real_bundle_glob", paths["bundles_dir"] + "/*.json"))):
            p = Path(raw)
            try:
                b = read_json(p)
            except Exception:
                continue
            meta = b.get("metadata", {})
            if meta.get("source_run_dir") or meta.get("data_source") == "real_failed_or_inefficient_run":
                real_paths.append(p)
        for bundle_path in real_paths:
            cont, why = quota.should_continue()
            if not cont:
                stop_reason = why
                break
            try:
                _process_existing_bundle(
                    harness_cfg=harness_cfg,
                    ccfg=ccfg,
                    bundle_path=bundle_path,
                    client=client,
                    runner=runner,
                    quota=quota,
                    paths=paths,
                )
            except StopGeneration as e:
                stop_reason = e.reason
                break
            except Exception as e:
                quota.record_candidate(False, f"exception:{type(e).__name__}")
                print(f"  [warn] real bundle {bundle_path.name} failed: {e}")
            bundles_since_rebuild += 1
            if bundles_since_rebuild >= rebuild_every:
                sft_n, dpo_n, ds = _rebuild_datasets(paths)
                quota.set_dataset_counts(sft_n, dpo_n)
                quota.save()
                bundles_since_rebuild = 0
                print(f"  progress: sft={sft_n} dpo={dpo_n} "
                      f"acc={quota.state['accepted_candidates']} "
                      f"rej={quota.state['rejected_candidates']} "
                      f"runs={quota.state['total_codex_runs']} rate={quota.acceptance_rate}")

    if stop_reason == "exhausted_supply":
        for domain in gen.get("domains", ["retail"]):
            cont, why = quota.should_continue()
            if not cont:
                stop_reason = why
                break
            hcfg = dict(harness_cfg)
            hcfg["domain"] = domain
            hcfg["num_tasks"] = int(gen.get("tasks_per_domain", 60))
            hcfg["task_ids"] = None
            try:
                tasks = task_loader.load_tasks(hcfg)
            except Exception as e:
                print(f"[codex] skip domain {domain}: {e}")
                continue
            print(f"[codex] domain={domain} tasks={len(tasks)}")

            for task in tasks:
                for label in failure_types:
                    cont, why = quota.should_continue()
                    if not cont:
                        stop_reason = why
                        break
                    corruption = CORRUPTIONS_BY_LABEL[label]
                    bundle_id = f"{domain}_{task.id}_{label}"
                    if quota.is_bundle_done(bundle_id):
                        continue
                    try:
                        _process_bundle(harness_cfg=hcfg, ccfg=ccfg, task=task,
                                        corruption=corruption, client=client, runner=runner,
                                        use_real=use_real, quota=quota, paths=paths)
                    except StopGeneration as e:
                        stop_reason = e.reason
                        break
                    except Exception as e:
                        quota.record_candidate(False, f"exception:{type(e).__name__}")
                        print(f"  [warn] bundle {bundle_id} failed: {e}")
                    bundles_since_rebuild += 1
                    if bundles_since_rebuild >= rebuild_every:
                        sft_n, dpo_n, ds = _rebuild_datasets(paths)
                        quota.set_dataset_counts(sft_n, dpo_n)
                        quota.save()
                        bundles_since_rebuild = 0
                        print(f"  progress: sft={sft_n} dpo={dpo_n} "
                              f"acc={quota.state['accepted_candidates']} "
                              f"rej={quota.state['rejected_candidates']} "
                              f"runs={quota.state['total_codex_runs']} rate={quota.acceptance_rate}")
                else:
                    continue
                break
            else:
                continue
            break

    # Final rebuild + manifest + report.
    sft_n, dpo_n, ds = _rebuild_datasets(paths)
    quota.set_dataset_counts(sft_n, dpo_n)
    quota.save()
    _write_manifest_and_report(paths, quota, ds["kept"], ds["dropped"])
    print(f"[codex] DONE stop_reason={stop_reason} sft={sft_n} dpo={dpo_n} "
          f"accepted={quota.state['accepted_candidates']} runs={quota.state['total_codex_runs']}")
    return {"sft": sft_n, "dpo": dpo_n, "stop_reason": stop_reason}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="gauntlet_tau_harness/teacher_data/codex_dataset_config.yaml")
    ap.add_argument("--rebuild-every", type=int, default=25)
    ap.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from the progress state file and skip existing candidates (default: true).",
    )
    args = ap.parse_args()
    generate(args.config, rebuild_every=args.rebuild_every, resume=args.resume)


if __name__ == "__main__":
    main()
