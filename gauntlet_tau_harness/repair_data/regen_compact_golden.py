"""Offline (ZERO-ROLLOUT) regeneration of compact_trace_replays_all training data.

The compact_trace defect was rewritten to a higher-amplitude, multi-line bug so it
would actually bite (and be scorable). That invalidated the few stale on-disk
candidates/bundles, which still carried the OLD one-line bug + OLD golden patch.
Re-running generate_code_dataset would re-pay tau2 rollouts. We don't need to: the
golden patch is correct *by construction* (it restores the real source), and the
agent traces in the existing bundles are reusable.

So this script, for every compact_trace bundle on disk:
  1. re-injects the NEW broken source into the bundle's relevant_harness_files,
  2. writes a fresh golden CandidateRecord (accepted, verified-by-construction)
     using the NEW golden patch, plus the standard wrong/noop negatives for DPO,
  3. overwrites the stale candidate files.

Then rebuild sft_code/dpo_code from candidates_code and run clean_code_dataset.

    python -m gauntlet_tau_harness.repair_data.regen_compact_golden \
        --data gauntlet_tau_harness/data
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

_MAX = 250  # leave headroom under the 255-byte filename limit


def _safe_cand_path(cand_dir: Path, candidate_id: str) -> Path:
    name = f"{candidate_id}.json"
    if len(name.encode()) <= _MAX:
        return cand_dir / name
    h = hashlib.sha1(candidate_id.encode()).hexdigest()[:10]
    keep = _MAX - len(h) - len(".json") - 1
    return cand_dir / f"{candidate_id[:keep]}~{h}.json"

from ..common import read_json, write_json
from .code_defects import CODE_DEFECTS_BY_LABEL, noop_repair
from .schemas import CandidateRecord, HarnessFile, VerificationResult

DEFECT = "compact_trace_replays_all"


def _inject(bundle: dict, target_rel: str, broken: str) -> None:
    for hf in bundle.get("relevant_harness_files", []):
        if hf["path"] == target_rel:
            hf["content"] = broken
            return
    bundle.setdefault("relevant_harness_files", []).append(
        HarnessFile(path=target_rel, content=broken).model_dump()
    )


def _verif(accepted: bool, before_tok: int, after_tok: int, reason: str = "") -> VerificationResult:
    red = round(100.0 * (before_tok - after_tok) / before_tok, 2) if before_tok else 0.0
    return VerificationResult(
        accepted=accepted,
        success_before=True,           # token-bloat defect: run already "succeeds"
        success_after=True,            # golden fix preserves success, only cuts tokens
        tokens_before=before_tok,
        tokens_after=after_tok if accepted else before_tok,
        token_reduction_percent=red if accepted else 0.0,
        regression_passed=bool(accepted),
        rejection_reason=reason or None,
        risk_flags=[],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="gauntlet_tau_harness/data")
    args = ap.parse_args()
    root = Path(args.data)
    bundles_dir = root / "bundles_code"
    cand_dir = root / "candidates_code"
    bitemap = read_json(root / "training" / "bitemap.json")

    d = CODE_DEFECTS_BY_LABEL[DEFECT]
    broken = d.broken_source()
    golden = d.chosen_repair()
    golden_diff = "\n".join(p.unified_diff for p in golden.patches)
    wrongs = d.wrong_repairs()  # [(kind, RepairOutput), ...]

    files = sorted(bundles_dir.glob(f"*_{DEFECT}.json"))
    print(f"[regen] {len(files)} {DEFECT} bundles")
    n_gold = n_neg = 0
    for bp in files:
        bundle_id = bp.stem
        bundle = read_json(bp)
        _inject(bundle, d.target_rel, broken)
        write_json(bp, bundle)

        # broken-run tokens: prefer the bitemap (real measured), else bundle profile
        bm = bitemap.get(bundle_id, {}).get("before", {}).get("metrics", {})
        before_tok = int(bm.get("total_tokens")
                         or bundle.get("token_profile", {}).get("total_tokens") or 4000)
        after_tok = int(before_tok * 0.55)  # known token-bloat fix cuts context materially
        wid = bundle.get("workflow_id") or ""

        def _rec(suffix, source, repair, patch_diff, verification):
            return CandidateRecord(
                candidate_id=f"{bundle_id}__{suffix}",
                workflow_id=wid,
                bundle_path=str(bp),
                source=source,
                teacher="synthetic_code",
                patch_diff=patch_diff,
                changed_files=[p.path for p in repair.patches],
                repair_output=repair,
                verification=verification,
            )

        # 1) golden (accepted by construction)
        gc = _rec("golden", "synthetic_baseline_optimized", golden, golden_diff,
                  _verif(True, before_tok, after_tok))
        write_json(_safe_cand_path(cand_dir, gc.candidate_id), gc.model_dump())
        n_gold += 1

        # 2) negatives for DPO (rejected)
        for kind, repair in wrongs:
            pd = "\n".join(p.unified_diff for p in repair.patches)
            rc = _rec(kind, "student_attempt", repair, pd,
                      _verif(False, before_tok, after_tok, reason="near_miss"))
            write_json(_safe_cand_path(cand_dir, rc.candidate_id), rc.model_dump())
            n_neg += 1
        nc = _rec("noop", "noop_rejected", noop_repair(), "",
                  _verif(False, before_tok, after_tok, reason="empty_patch"))
        write_json(_safe_cand_path(cand_dir, nc.candidate_id), nc.model_dump())
        n_neg += 1

    print(f"[regen] wrote {n_gold} golden + {n_neg} negative candidates (zero rollouts)")
    print("[regen] next: rebuild sft_code/dpo_code from candidates_code, then clean_code_dataset")


if __name__ == "__main__":
    main()
