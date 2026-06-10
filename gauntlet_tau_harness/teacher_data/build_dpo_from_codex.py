"""Build DPO JSONL from accepted vs rejected Codex candidates for the same bundle.

    python -m gauntlet_tau_harness.teacher_data.build_dpo_from_codex \
      --candidates gauntlet_tau_harness/data/candidates \
      --out gauntlet_tau_harness/data/training/dpo_codex.jsonl

chosen = accepted verified Codex candidate; rejected = a rejected Codex candidate
for the SAME bundle. 1 accepted + 3 rejected -> 3 pairs. Real rejected candidates
are preferred over no-ops.
"""
from __future__ import annotations

import argparse

from ..common import write_jsonl
from ..repair_data.dataset_common import build_dpo_rows, CODEX_DPO_SYSTEM
from .build_sft_from_codex import codex_candidates


def build(candidates_dir: str, out_path: str) -> int:
    kept, _ = codex_candidates(candidates_dir)
    rows = build_dpo_rows(kept, system=CODEX_DPO_SYSTEM)
    write_jsonl(out_path, rows)
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="gauntlet_tau_harness/data/candidates")
    ap.add_argument("--out", default="gauntlet_tau_harness/data/training/dpo_codex.jsonl")
    args = ap.parse_args()
    n = build(args.candidates, args.out)
    print(f"[build_dpo_from_codex] wrote {n} DPO rows to {args.out}")


if __name__ == "__main__":
    main()
