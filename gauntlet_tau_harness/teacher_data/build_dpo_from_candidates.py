"""Build DPO JSONL from accepted vs rejected candidates (teacher entrypoint).

Shares implementation with repair_data.build_dpo_dataset.

    python -m gauntlet_tau_harness.teacher_data.build_dpo_from_candidates \
      --candidates gauntlet_tau_harness/data/candidates \
      --bundles gauntlet_tau_harness/data/bundles \
      --out gauntlet_tau_harness/data/training/dpo.jsonl
"""
from __future__ import annotations

import argparse

from ..repair_data.build_dpo_dataset import build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="gauntlet_tau_harness/data/candidates")
    ap.add_argument("--bundles", default="gauntlet_tau_harness/data/bundles")
    ap.add_argument("--out", default="gauntlet_tau_harness/data/training/dpo.jsonl")
    args = ap.parse_args()
    n = build(args.candidates, args.out)
    print(f"[build_dpo_from_candidates] wrote {n} DPO rows to {args.out}")


if __name__ == "__main__":
    main()
