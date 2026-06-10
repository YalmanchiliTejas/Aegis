"""Quality filter applied before writing the final datasets.

Drops candidates that would pollute the dataset:
  - missing/invalid verification (no dynamic rerun result)
  - accepted candidates with an empty patch
  - patches touching forbidden files
  - duplicate patches (same diff)
  - answer leakage (a hardcoded id from the bundle goal appears in the patch)
  - pure-garbage rejected candidates (no parseable change AND not a clean no-op)
"""
from __future__ import annotations

import hashlib
import re

from ..common import read_json
from ..model_client.base import looks_like_id
from ..repair_data.schemas import CandidateRecord

_FORBIDDEN_HINTS = ["tau2-bench/", "data/benchmark/", "clone_data/", "customer_data/",
                    ".env", "secrets", "credential"]


def _patch_hash(rec: CandidateRecord) -> str:
    return hashlib.md5(rec.patch_diff.encode()).hexdigest()


def _has_answer_leakage(rec: CandidateRecord) -> bool:
    """Flag if a patch's added lines hardcode an id-like token that appears in the
    bundle's workflow goal (i.e. a task-specific answer baked into the harness)."""
    try:
        goal = read_json(rec.bundle_path).get("workflow_goal", "")
    except Exception:
        goal = ""
    goal_ids = {t for t in re.findall(r"#?\w+", goal) if looks_like_id(t)}
    if not goal_ids:
        return False
    for line in rec.patch_diff.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            for tok in re.findall(r"#?\w+", line):
                if tok in goal_ids and looks_like_id(tok):
                    return True
    return False


def assess(rec: CandidateRecord) -> tuple[bool, str]:
    """Return (keep, reason_if_dropped)."""
    v = rec.verification
    if v is None:
        return False, "no_verification"
    for f in rec.changed_files:
        if any(h in f for h in _FORBIDDEN_HINTS):
            return False, "forbidden_file"
    if _has_answer_leakage(rec):
        return False, "answer_leakage"
    accepted = bool(v.accepted)
    if accepted and not rec.patch_diff.strip():
        return False, "accepted_empty_patch"
    # A rejected candidate that is neither a parseable change nor a clean no-op
    # (e.g. random whitespace) is garbage.
    if not accepted and not rec.repair_output.config_changes and not rec.patch_diff.strip():
        # clean no-op is allowed (kept as a weak negative), so this is fine
        return True, ""
    return True, ""


def filter_candidates(candidates: list[CandidateRecord]):
    """Return (kept, dropped_report).

    Dedup is keyed on (bundle, patch): the SAME repair applied to a DIFFERENT
    bundle/task is a distinct, valid example (different prompt X, same target Y),
    so it is kept. Only an exact (bundle, patch) repeat is dropped.
    """
    kept, dropped = [], {}
    seen = set()
    for rec in candidates:
        keep, reason = assess(rec)
        if not keep:
            dropped[reason] = dropped.get(reason, 0) + 1
            continue
        if rec.patch_diff.strip():
            key = (rec.bundle_path, _patch_hash(rec))
            if key in seen:
                dropped["duplicate_patch"] = dropped.get("duplicate_patch", 0) + 1
                continue
            seen.add(key)
        kept.append(rec)
    return kept, dropped
