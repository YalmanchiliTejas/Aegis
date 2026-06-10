"""Build the DPO JSONL from accepted vs rejected candidates (shared implementation).

teacher_data/build_dpo_from_candidates.py calls into this.

    python -m gauntlet_tau_harness.repair_data.build_dpo_dataset \
      --candidates gauntlet_tau_harness/data/candidates \
      --bundles gauntlet_tau_harness/data/bundles \
      --out gauntlet_tau_harness/data/training/dpo.jsonl
"""
from __future__ import annotations

import argparse

from ..common import write_jsonl
from .dataset_common import build_dpo_rows, load_candidates


def build(candidates_dir: str, out_path: str) -> int:
    candidates = load_candidates(candidates_dir)
    rows = build_dpo_rows(candidates)
    write_jsonl(out_path, rows)
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="gauntlet_tau_harness/data/candidates")
    ap.add_argument("--bundles", default="gauntlet_tau_harness/data/bundles")
    ap.add_argument("--out", default="gauntlet_tau_harness/data/training/dpo.jsonl")
    args = ap.parse_args()
    n = build(args.candidates, args.out)
    print(f"[build_dpo_dataset] wrote {n} DPO rows to {args.out}")


if __name__ == "__main__":
    main()
