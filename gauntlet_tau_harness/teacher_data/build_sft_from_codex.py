"""Build SFT JSONL from accepted, verified, quality-filtered Codex candidates.

    python -m gauntlet_tau_harness.teacher_data.build_sft_from_codex \
      --candidates gauntlet_tau_harness/data/candidates \
      --out gauntlet_tau_harness/data/training/sft_codex.jsonl

Only real Codex-authored (teacher="codex"), accepted, verified
candidates that pass the quality filter enter SFT. One accepted candidate = one
SFT example. No transcripts/reasoning included — assistant content is the typed
RepairOutput JSON only.
"""
from __future__ import annotations

import argparse

from ..common import write_jsonl
from ..repair_data.dataset_common import (
    build_sft_rows,
    load_candidates,
    CODEX_SFT_SYSTEM,
)
from .quality_filter import filter_candidates

CODEX_TEACHERS = {"codex"}


def codex_candidates(candidates_dir: str):
    cands = [c for c in load_candidates(candidates_dir) if (c.teacher or "") in CODEX_TEACHERS]
    kept, dropped = filter_candidates(cands)
    return kept, dropped


def build(candidates_dir: str, out_path: str) -> int:
    kept, _ = codex_candidates(candidates_dir)
    rows = build_sft_rows(kept, system=CODEX_SFT_SYSTEM)
    write_jsonl(out_path, rows)
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="gauntlet_tau_harness/data/candidates")
    ap.add_argument("--out", default="gauntlet_tau_harness/data/training/sft_codex.jsonl")
    args = ap.parse_args()
    n = build(args.candidates, args.out)
    print(f"[build_sft_from_codex] wrote {n} SFT rows to {args.out}")


if __name__ == "__main__":
    main()
