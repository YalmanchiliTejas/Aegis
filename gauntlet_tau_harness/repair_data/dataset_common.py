"""Shared dataset construction used by both the repair_data and teacher_data
SFT/DPO builders.

Invariants enforced here:
  * SFT only from ACCEPTED, verified candidates.
  * DPO chosen = accepted; rejected = a real rejected candidate for the SAME
    workflow (no-op is used only if no real rejected candidate exists).
  * No Claude Code chat transcript or teacher reasoning is ever included — the
    assistant target is purely the typed RepairOutput JSON.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..common import read_json
from .schemas import CandidateRecord

SFT_SYSTEM = (
    "You are Gauntlet Repair Coder. Given a Trace Repair Bundle, return only "
    "valid JSON matching the RepairOutput schema. Produce a minimal "
    "harness/config/eval repair with code patches."
)
DPO_SYSTEM = (
    "You are Gauntlet Repair Coder. Given a Trace Repair Bundle, return only "
    "valid JSON matching the RepairOutput schema."
)
# Codex-dataset system prompts (SETUP spec wording).
CODEX_SFT_SYSTEM = (
    "You are Gauntlet Repair Coder. Given a Trace Repair Bundle, return only "
    "valid JSON with diagnosis, repair type, code patches, config changes, "
    "regression eval, expected effect, and risk checks."
)
CODEX_DPO_SYSTEM = (
    "You are Gauntlet Repair Coder. Given a Trace Repair Bundle, return only "
    "valid JSON with diagnosis, repair type, code patches, config changes, "
    "regression eval, expected effect, and risk checks."
)

# Preferred source ordering for choosing the canonical accepted candidate.
_SOURCE_RANK = {
    "teacher_verified_patch": 0,
    "synthetic_baseline_optimized": 1,
    "student_attempt": 2,
    "noop_rejected": 9,
}


def load_candidates(candidates_dir: str | Path) -> list[CandidateRecord]:
    out = []
    for p in sorted(Path(candidates_dir).glob("*.json")):
        try:
            rec = CandidateRecord(**read_json(p))
            out.append(rec)
        except Exception:
            continue
    return out


def _bundle_json(bundle_path: str) -> dict:
    return read_json(bundle_path)


def _bundle_user_content(bundle: dict) -> str:
    return json.dumps(bundle, ensure_ascii=False)


def is_accepted(rec: CandidateRecord) -> bool:
    return bool(rec.verification and rec.verification.accepted)


def build_sft_rows(candidates: list[CandidateRecord], system: str = SFT_SYSTEM) -> list[dict]:
    rows = []
    for rec in candidates:
        if not is_accepted(rec):
            continue
        if rec.source not in ("teacher_verified_patch", "synthetic_baseline_optimized"):
            continue
        bundle = _bundle_json(rec.bundle_path)
        v = rec.verification
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": _bundle_user_content(bundle)},
                    {"role": "assistant", "content": rec.repair_output.model_dump_json()},
                ],
                "metadata": {
                    "source": rec.source,
                    "workflow_id": rec.workflow_id,
                    "candidate_id": rec.candidate_id,
                    "success_before": v.success_before,
                    "success_after": v.success_after,
                    "tokens_before": v.tokens_before,
                    "tokens_after": v.tokens_after,
                },
            }
        )
    return rows


def build_dpo_rows(candidates: list[CandidateRecord], system: str = DPO_SYSTEM) -> list[dict]:
    by_bundle: dict[str, list[CandidateRecord]] = {}
    for rec in candidates:
        by_bundle.setdefault(rec.bundle_path, []).append(rec)

    rows = []
    for bundle_path, recs in by_bundle.items():
        accepted = [r for r in recs if is_accepted(r)]
        rejected = [r for r in recs if not is_accepted(r)]
        if not accepted or not rejected:
            continue
        accepted.sort(key=lambda r: _SOURCE_RANK.get(r.source, 5))
        chosen = accepted[0]
        bundle = _bundle_json(chosen.bundle_path)
        user = _bundle_user_content(bundle)
        # Prefer real rejected candidates over a no-op.
        real_rejected = [r for r in rejected if r.source != "noop_rejected"]
        pool = real_rejected or rejected
        for rej in pool:
            rows.append(
                {
                    "prompt": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "chosen": [
                        {"role": "assistant", "content": chosen.repair_output.model_dump_json()}
                    ],
                    "rejected": [
                        {"role": "assistant", "content": rej.repair_output.model_dump_json()}
                    ],
                    "metadata": {
                        "workflow_id": chosen.workflow_id,
                        "bundle_path": bundle_path,
                        "chosen_candidate_id": chosen.candidate_id,
                        "rejected_candidate_id": rej.candidate_id,
                    },
                }
            )
    return rows
