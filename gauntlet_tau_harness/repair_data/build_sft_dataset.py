"""Build the SFT JSONL from accepted verified candidates (shared implementation).

teacher_data/build_sft_from_candidates.py calls into this. Only accepted,
verified candidates with an allowed source enter SFT.

    python -m gauntlet_tau_harness.repair_data.build_sft_dataset \
      --candidates gauntlet_tau_harness/data/candidates \
      --bundles gauntlet_tau_harness/data/bundles \
      --out gauntlet_tau_harness/data/training/sft.jsonl
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..common import write_jsonl
from .dataset_common import build_sft_rows, load_candidates


def build(candidates_dir: str, out_path: str) -> int:
    candidates = load_candidates(candidates_dir)
    rows = build_sft_rows(candidates)
    write_jsonl(out_path, rows)
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="gauntlet_tau_harness/data/candidates")
    ap.add_argument("--bundles", default="gauntlet_tau_harness/data/bundles")
    ap.add_argument("--out", default="gauntlet_tau_harness/data/training/sft.jsonl")
    args = ap.parse_args()
    n = build(args.candidates, args.out)
    print(f"[build_sft_dataset] wrote {n} SFT rows to {args.out}")


if __name__ == "__main__":
    main()
