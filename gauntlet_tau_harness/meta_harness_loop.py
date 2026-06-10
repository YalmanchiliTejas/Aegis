"""The closed meta-harness loop: run -> bundle -> small-model patch -> re-verify
on a fresh clone -> keep iff verified.

This is the product the whole pipeline was built for. Claude (the teacher) is no
longer in the loop; the fine-tuned repair-coder (`harness/repair_model.py`)
proposes the fix, and the REAL tau2 verifier — not a model — decides whether to
keep it. A patch is accepted only if re-running the task on a clean clone shows
the codex win (success up, or tokens down >=15%, or fewer bad tool calls) with no
regression and no risk flags. Unverified patches are discarded for free.

What it does for one (defect, task):
  1. run_broken  — run the harness with the code defect on the real tau2 env
                   ("before"); this also yields the answer-free Trace Repair Bundle.
  2. propose     — the small model emits one or more RepairOutput patches.
  3. verify      — for each patch, apply it to a fresh defect-injected clone, rerun
                   the task, and score with the same `evaluate_pair` codex rule.
  4. accept      — keep the best verified patch (max token reduction, success-first);
                   write it + the verdict to data/repairs/.

Today the "bug" is one of the injected CODE_DEFECTS (the only thing we can verify
end-to-end). That is exactly the eval harness, now driven by the student instead
of the teacher — i.e. an honest dry run of the live loop. The production path
(an unknown real bug, no injected defect) needs a bite/clean baseline instead of
a known defect; see the note at the bottom of this file.

Usage
-----
    PY=/Users/tejas/anaconda3/envs/CS348/bin/python
    $PY -m gauntlet_tau_harness.meta_harness_loop \
        --config gauntlet_tau_harness/config.yaml \
        --domain retail --task-id 0 --defect prompt_policy_always_full --samples 4

    # sweep every defect on a task:
    $PY -m gauntlet_tau_harness.meta_harness_loop --domain retail --task-id 0 --all-defects
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from .common import load_config, write_json
from .harness.repair_model import build_repair_model
from .repair_data.build_trace_bundle import bundle_from_result
from .repair_data.code_defects import CODE_DEFECTS, CODE_DEFECTS_BY_LABEL, CodeDefect
from .repair_data.generate_code_dataset import (
    _decouple_label,
    _inject_broken_source,
    _verify_candidate,
)
from .repair_data.verify_code_defect import run_broken
# Reuse the eval verify path: it scrubs the bundle + repo identically so the
# student's diff (written against scrubbed source) applies cleanly.
from .train.eval_fixrate import _run_patched_scrubbed, _scrub_bundle

REPAIRS_DIR = Path("gauntlet_tau_harness/data/repairs")


def _token_reduction(v) -> float:
    return v.token_reduction_percent if v else 0.0


def run_loop(cfg: dict, defect: CodeDefect, domain: str, task_id: str,
             model, samples: int) -> dict:
    """One full loop for (defect, task). Returns a verdict dict."""
    label = defect.label
    tag = f"{domain}_{task_id}_{label}"

    # 1. run the broken harness on the real env -> "before" + answer-free bundle.
    before, bflags = run_broken(cfg, defect, domain, task_id)
    if before is None:
        return {"tag": tag, "status": f"broken_run_failed:{bflags}", "accepted": False}

    bundle = bundle_from_result(SimpleNamespace(**before), cfg, failure_override=defect.symptom)
    _decouple_label(bundle, defect.symptom)
    _inject_broken_source(bundle, defect)
    bundle_dict = _scrub_bundle(bundle.model_dump())  # strip "# BUG" tells, as in training

    # 2. the small model proposes repair(s).
    proposals = model.propose(bundle_dict, samples)
    if not proposals:
        return {"tag": tag, "status": "no_proposal", "accepted": False,
                "before_success": before["success"],
                "before_tokens": before["metrics"]["total_tokens"]}

    # 3. verify each on a fresh clone; keep the best accepted one.
    attempts = []
    best = None
    for i, repair in enumerate(proposals, 1):
        patch_diff = "\n".join(p.unified_diff for p in repair.patches)
        changed = [p.path for p in repair.patches]
        after, aflags = _run_patched_scrubbed(cfg, defect, domain, task_id, patch_diff)
        data = after if after is not None else {"error": ";".join(aflags) or "patch_failed"}
        ver = _verify_candidate(before, data, repair, cfg, changed, patch_diff)
        attempts.append({
            "sample": i, "accepted": bool(ver.accepted),
            "status": "accepted" if ver.accepted else (ver.rejection_reason or "rejected"),
            "token_reduction_percent": _token_reduction(ver),
            "success_after": ver.success_after,
        })
        if ver.accepted and (best is None
                             or (ver.success_after, _token_reduction(ver))
                             > (best[1].success_after, _token_reduction(best[1]))):
            best = (repair, ver, patch_diff)

    verdict = {
        "tag": tag, "domain": domain, "task_id": str(task_id), "defect": label,
        "accepted": best is not None,
        "n_proposals": len(proposals), "n_accepted": sum(a["accepted"] for a in attempts),
        "before_success": before["success"],
        "before_tokens": before["metrics"]["total_tokens"],
        "attempts": attempts,
    }
    if best:
        repair, ver, patch_diff = best
        verdict.update({
            "status": "accepted",
            "success_after": ver.success_after,
            "tokens_after": ver.tokens_after,
            "token_reduction_percent": ver.token_reduction_percent,
            "diagnosis": repair.diagnosis[:300],
            "patch": patch_diff,
        })
        REPAIRS_DIR.mkdir(parents=True, exist_ok=True)
        write_json(REPAIRS_DIR / f"{tag}.json", verdict)
    else:
        verdict["status"] = "no_verified_repair"
    return verdict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="gauntlet_tau_harness/config.yaml")
    ap.add_argument("--domain", default="retail")
    ap.add_argument("--task-id", default="0")
    ap.add_argument("--defect", default=None, help="defect label (see code_defects.CODE_DEFECTS)")
    ap.add_argument("--all-defects", action="store_true", help="sweep every defect on the task")
    ap.add_argument("--backend", default="student", help="config.teacher.backends entry to serve")
    ap.add_argument("--samples", type=int, default=4, help="patches sampled per bundle")
    args = ap.parse_args()

    cfg = load_config(args.config)
    model = build_repair_model(cfg, args.backend)
    if model is None:
        raise SystemExit("repair model unavailable — serve the adapter and set "
                         f"config.teacher.backends.{args.backend}.base_url")

    if args.all_defects:
        defects = CODE_DEFECTS
    elif args.defect:
        d = CODE_DEFECTS_BY_LABEL.get(args.defect)
        if d is None:
            raise SystemExit(f"unknown defect '{args.defect}'; have: "
                             f"{list(CODE_DEFECTS_BY_LABEL)}")
        defects = [d]
    else:
        raise SystemExit("pass --defect <label> or --all-defects")

    print(f"[loop] domain={args.domain} task={args.task_id} model={model.name} "
          f"samples={args.samples} defects={len(defects)}")
    results = []
    for d in defects:
        v = run_loop(cfg, d, args.domain, args.task_id, model, args.samples)
        results.append(v)
        mark = "ACCEPT" if v["accepted"] else "----- "
        extra = (f"tok -{v['token_reduction_percent']:.0f}% succ={v.get('success_after')}"
                 if v["accepted"] else v["status"])
        print(f"  [{mark}] {d.label:<28} {extra}")

    n_acc = sum(r["accepted"] for r in results)
    print(f"[loop] verified repairs: {n_acc}/{len(results)}")
    print(json.dumps({"accepted": n_acc, "total": len(results)}))


if __name__ == "__main__":
    main()


# --------------------------------------------------------------------------- #
# Production path (next step, not yet wired):
#   In production there is no injected defect — the harness has a real, unknown
#   bug. The loop is the same except for steps 1 and 3's baseline:
#     * step 1: run the live harness (no defect.apply_to_repo); build the bundle
#       from that run with `relevant_harness_files` = the live sources.
#     * step 3: apply the patch to a clone of the LIVE repo (not a defect clone)
#       and accept on `_materially_better` vs the live "before" (a bite baseline),
#       since there is no golden to diff against.
#   The accepted patch is then a real PR against the harness. This file keeps the
#   defect-driven path because that is what is verifiable end-to-end today.
# --------------------------------------------------------------------------- #
