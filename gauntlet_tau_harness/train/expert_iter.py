"""Phase 0: expert-iteration (rejection-sampling) RL for the repair-coder.

The model is the *only* model in the loop. We make it temporarily "expert" by
sampling K patches per problem and letting the REAL verifier (`evaluate_pair`,
via eval_fixrate._verify_one) keep only the ones that actually fix the task.
Those verified winners become new SFT data, so next round the model gets them
right on the first try. No human labels anywhere.

Cost model (what we optimise for)
---------------------------------
Modal GPU (sampling/training) is cheap & fast. The expensive thing is each tau2
*rollout* (calls the agent model in config.yaml, e.g. OpenAI). So `harvest`:
  * drops invalid_json / non-applying patches for free (no rollout),
  * dedups identical patches per problem (temperature emits many duplicates; for
    these task-invariant fixes, duplicates are rampant),
  * caches every (task, patch-hash) verdict in verify_cache.json and reuses it
    across rounds (a repeat patch is free forever),
  * caps distinct patches verified per problem,
  * optionally PROPAGATES a verified-correct canonical patch to other bitten
    problems of the same defect with ZERO extra rollouts (the fix is
    task-invariant, so it is a valid training target for every bitten task).
Net: #rollouts ~ #distinct-new-(task,patch) pairs, not K x #problems.

One round
---------
    export PATH="/Users/tejas/anaconda3/envs/CS348/bin:$PATH"   # so `modal` resolves
    PY=/Users/tejas/anaconda3/envs/CS348/bin/python

    # 1. build the problem pool (bitten tasks for ONE defect) + upload prompts
    $PY -m gauntlet_tau_harness.train.eval_fixrate prep \
        --from-bitemap --only-defect compact_trace_replays_all --limit 200

    # 2. sample K patches per prompt on Modal (one GPU job, k-return batched)
    modal run gauntlet_tau_harness/train/modal_train.py::sample_generate --k 8

    # 3. verify (deduped + cached + parallel), keep winners, build iter SFT  <-- HERE
    $PY -m gauntlet_tau_harness.train.expert_iter harvest --round 1 --concurrency 16

    # 4. retrain a fresh LoRA from base on base+winners -> new adapter dir
    modal run gauntlet_tau_harness/train/modal_train.py::sft \
        --data-file sft_code_iter.jsonl --output-dir /vol/out/sft_iter1

    # 5. re-eval the new adapter (reuses bitemap + verify cache; cheap)
    $PY -m gauntlet_tau_harness.train.eval_fixrate prep --from-bitemap --held-out --limit 200
    modal run gauntlet_tau_harness/train/modal_train.py::eval_generate --adapter /vol/out/sft_iter1
    $PY -m gauntlet_tau_harness.train.eval_fixrate verify --use-bitemap

Repeat from step 2 with `--adapter /vol/out/sft_iter1` to compound. The verify
cache means round 2+ only pays for genuinely new patches.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from ..common import load_config
from .eval_fixrate import (BITEMAP, LOCAL_PROMPTS, ROOT, SFT_CLEAN, VOLUME,
                           _patch_diff_of, _vcache_load, _vcache_save, _verify_many,
                           _vkey)

LOCAL_SAMPLES = ROOT / "training" / "sample_generations.jsonl"
WINNERS = ROOT / "training" / "winners_sft.jsonl"
ITER_SFT = ROOT / "training" / "sft_code_iter.jsonl"


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p) if l.strip()]


def harvest(args) -> None:
    # 1. pull the K-sample generations from the volume
    cmd = ["modal", "volume", "get", "--force", VOLUME,
           "/out/sample_generations.jsonl", str(LOCAL_SAMPLES)]
    print("[harvest] downloading:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    samples = _read_jsonl(LOCAL_SAMPLES)
    prompts = {r["bundle_id"]: r for r in _read_jsonl(LOCAL_PROMPTS)}
    cfg = load_config(args.config)
    bm = json.loads(BITEMAP.read_text()) if BITEMAP.exists() else {}
    cache = _vcache_load()
    problems = {s["bundle_id"] for s in samples}
    print(f"[harvest] {len(samples)} candidates over {len(problems)} problems; "
          f"cache has {len(cache)} prior verdicts; concurrency={args.concurrency}")

    # 2. verify — deduped, cached, parallel. Only new (task,patch) pairs roll out.
    items = [{"bundle_id": s["bundle_id"], "defect_label": s["defect_label"],
              "domain": s["domain"], "task_id": s["task_id"],
              "generation": s["generation"]} for s in samples]
    n_cache_before = len(cache)
    results = _verify_many(items, cfg, bm, cache, args.concurrency,
                           max_per_bundle=args.max_verify_per_bundle)
    _vcache_save(cache)
    rollouts = len(cache) - n_cache_before
    print(f"[harvest] rollouts this round: {rollouts}  "
          f"(vs {len(samples)} naive -> {1 - rollouts/max(1,len(samples)):.0%} saved)")

    # 3. winners: distinct correct patches per problem (capped)
    wins: dict[str, list[tuple[str, str]]] = defaultdict(list)   # bundle -> [(key, gen)]
    seen: dict[str, set] = defaultdict(set)
    for r, s in zip(results, samples):
        if not r["fixed"]:
            continue
        bid, gen = s["bundle_id"], s["generation"]
        patch = _patch_diff_of(gen)
        if patch is None:
            continue
        key = _vkey(s["domain"], s["task_id"], patch)
        if key in seen[bid] or len(wins[bid]) >= args.max_keep:
            continue
        seen[bid].add(key)
        wins[bid].append((key, gen))
    solved = len(wins)

    # 4. propagation (free): a verified canonical patch for a defect is a valid
    #    training target for EVERY bitten problem of that defect. Use it to rescue
    #    bitten problems where no sample won — no extra rollouts.
    propagated = 0
    if not args.no_propagate:
        by_defect: dict[str, dict[str, str]] = defaultdict(dict)   # defect -> {key: gen}
        for bid, lst in wins.items():
            d = prompts[bid]["defect_label"]
            for key, gen in lst:
                by_defect[d].setdefault(key, gen)
        for bid, pr in prompts.items():
            if not (bm.get(bid) or {}).get("bitten"):
                continue
            for key, gen in by_defect.get(pr["defect_label"], {}).items():
                if key in seen[bid] or len(wins[bid]) >= args.max_keep:
                    continue
                seen[bid].add(key)
                wins[bid].append((key, gen))
                propagated += 1

    print(f"\n[harvest] solved {solved}/{len(problems)} by sampling; "
          f"+{propagated} examples via propagation; "
          f"{len(wins)}/{len(problems)} problems now have >=1 target.")
    by_def = Counter(prompts[b]["defect_label"] for b in wins)
    for lbl, c in sorted(by_def.items()):
        print(f"  {lbl:30} problems with targets: {c}")

    # 5. build SFT examples: prompt messages + the winning assistant patch.
    new_rows = []
    for bid, lst in wins.items():
        pr = prompts[bid]
        for j, (_key, gen) in enumerate(lst):
            new_rows.append({
                "messages": pr["messages"] + [{"role": "assistant", "content": gen}],
                "metadata": {
                    "workflow_id": f"tau2-bench:{pr['domain']}:{pr['task_id']}",
                    "candidate_id": f"{bid}__ei{args.round}_{j}",
                    "source": "expert_iter", "round": args.round,
                },
            })
    WINNERS.write_text("\n".join(json.dumps(r) for r in new_rows) + "\n")
    print(f"[harvest] wrote {len(new_rows)} winner examples -> {WINNERS}")

    # 6. mix with base SFT (train fresh from base = no forgetting), upload
    base = _read_jsonl(SFT_CLEAN) if SFT_CLEAN.exists() else []
    with open(ITER_SFT, "w") as f:
        for r in base + new_rows:
            f.write(json.dumps(r) + "\n")
    print(f"[harvest] mixed set: {len(base)} base + {len(new_rows)} new -> {ITER_SFT}")
    up = ["modal", "volume", "put", "--force", VOLUME, str(ITER_SFT),
          "/data/sft_code_iter.jsonl"]
    print("[harvest] uploading:", " ".join(up))
    subprocess.run(up, check=True)
    print("[harvest] done. Next: modal run gauntlet_tau_harness/train/modal_train.py::sft "
          f"--data-file sft_code_iter.jsonl --output-dir /vol/out/sft_iter{args.round}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("harvest", help="verify K-sample patches, keep winners, build iter SFT")
    h.add_argument("--config", default="gauntlet_tau_harness/config.yaml")
    h.add_argument("--concurrency", type=int, default=16)
    h.add_argument("--max-keep", type=int, default=2,
                   help="max winning patches kept per problem (class balance)")
    h.add_argument("--max-verify-per-bundle", type=int, default=6,
                   help="cap distinct uncached patches rolled out per problem")
    h.add_argument("--no-propagate", action="store_true",
                   help="disable zero-cost reuse of a canonical patch across bitten tasks")
    h.add_argument("--round", type=int, default=1)
    h.set_defaults(func=harvest)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
