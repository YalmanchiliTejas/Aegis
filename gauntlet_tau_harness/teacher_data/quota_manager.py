"""Resumable quota / budget tracker for the Codex generation loop.

Persists progress to a JSON state file so an interrupted run resumes where it
left off (and never reprocesses a finished bundle). Decides when to stop: targets
met, max runs hit, or too many consecutive failures.
"""
from __future__ import annotations

from pathlib import Path

from ..common import read_json, write_json


class QuotaManager:
    def __init__(self, state_file: str, gen_cfg: dict, *, resume: bool = True):
        self.state_file = Path(state_file)
        self.target_sft = int(gen_cfg.get("target_sft_examples", 1000))
        self.target_dpo = int(gen_cfg.get("target_dpo_pairs", 2000))
        self.max_runs = int(gen_cfg.get("max_total_codex_runs", 5000))
        self.max_consecutive_failures = int(gen_cfg.get("max_consecutive_failures", 50))
        self.budget_limit = gen_cfg.get("budget_limit")
        self.budget_limit = float(self.budget_limit) if self.budget_limit is not None else None

        self.state = {
            "total_codex_runs": 0,
            "accepted_candidates": 0,
            "rejected_candidates": 0,
            "sft_rows": 0,
            "dpo_pairs": 0,
            "consecutive_failures": 0,
            "estimated_cost": 0.0,
            "failures_by_reason": {},
            "processed_bundles": [],
            "domains": [],
        }
        if resume and self.state_file.exists():
            try:
                self.state.update(read_json(self.state_file))
            except Exception:
                pass
        self._processed = set(self.state.get("processed_bundles", []))

    # --- queries ------------------------------------------------------- #
    @property
    def acceptance_rate(self) -> float:
        n = self.state["accepted_candidates"] + self.state["rejected_candidates"]
        return round(self.state["accepted_candidates"] / n, 4) if n else 0.0

    def targets_met(self) -> bool:
        return (self.state["sft_rows"] >= self.target_sft
                and self.state["dpo_pairs"] >= self.target_dpo)

    def should_continue(self) -> tuple[bool, str]:
        if self.targets_met():
            return False, "targets_met"
        if self.state["total_codex_runs"] >= self.max_runs:
            return False, "max_total_codex_runs"
        if self.budget_limit is not None and self.state["estimated_cost"] >= self.budget_limit:
            return False, "budget_limit"
        if self.state["consecutive_failures"] >= self.max_consecutive_failures:
            return False, "too_many_consecutive_failures"
        return True, ""

    def is_bundle_done(self, bundle_id: str) -> bool:
        return bundle_id in self._processed

    # --- updates ------------------------------------------------------- #
    def record_run(self, cost: float = 0.0) -> None:
        self.state["total_codex_runs"] += 1
        self.state["estimated_cost"] += cost

    def record_candidate(self, accepted: bool, reason: str | None = None) -> None:
        if accepted:
            self.state["accepted_candidates"] += 1
            self.state["consecutive_failures"] = 0
        else:
            self.state["rejected_candidates"] += 1
            self.state["consecutive_failures"] += 1
            key = (reason or "unspecified").split(":")[0]
            fb = self.state["failures_by_reason"]
            fb[key] = fb.get(key, 0) + 1

    def record_failure(self, reason: str | None = None) -> None:
        self.state["consecutive_failures"] += 1
        key = (reason or "unspecified").split(":")[0]
        fb = self.state["failures_by_reason"]
        fb[key] = fb.get(key, 0) + 1

    def mark_bundle_done(self, bundle_id: str, domain: str | None = None) -> None:
        if bundle_id not in self._processed:
            self._processed.add(bundle_id)
            self.state["processed_bundles"].append(bundle_id)
        if domain and domain not in self.state["domains"]:
            self.state["domains"].append(domain)

    def set_dataset_counts(self, sft_rows: int, dpo_pairs: int) -> None:
        self.state["sft_rows"] = sft_rows
        self.state["dpo_pairs"] = dpo_pairs

    def save(self) -> None:
        self.state["processed_bundles"] = sorted(self._processed)
        write_json(self.state_file, self.state)

    def snapshot(self) -> dict:
        return {**self.state, "acceptance_rate": self.acceptance_rate,
                "targets": {"sft": self.target_sft, "dpo": self.target_dpo}}
