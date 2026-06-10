"""Re-verify already-authored Codex candidates without re-running Codex.

Use when the authoring step was fine but verification rejected candidates for a
fixable harness reason (e.g. the old `patch_does_not_apply` bug). Loads each
stored CandidateRecord, normalizes its diff, re-runs `verify()`, rewrites the
record with the fresh verdict, and rebuilds the SFT/DPO datasets.

    python -m gauntlet_tau_harness.teacher_data.reverify_codex_candidates \
      --config gauntlet_tau_harness/teacher_data/codex_dataset_config.yaml \
      [--limit N] [--candidate <id-substr>]

No Codex calls and no workspaces are created; only the tau2 verification runs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..common import load_config, read_json, write_json
from ..model_client import llm_client
from ..repair_data.schemas import CandidateRecord
from .codex_runner import CodexRunner
from .collect_candidate_patch import normalize_git_diff
from .collect_codex_candidate import collect as collect_candidate
from .create_codex_workspace import create_workspace, remove_workspace
from .generate_codex_dataset import REJECTED_INTENTS, _rebuild_datasets, _source_for
from .verify_codex_candidate import verify as verify_candidate


def reverify(config_path: str, *, limit: int | None = None,
             candidate: str | None = None, rebuild: bool = True) -> dict:
    ccfg = load_config(config_path)
    harness_cfg = load_config(ccfg["harness_config"])
    paths = ccfg["paths"]
    client = llm_client.build_client(harness_cfg)

    cand_dir = Path(paths["candidates_dir"])
    files = sorted(p for p in cand_dir.glob("*codex*.json"))
    n_acc = n_rej = n_skip = 0
    for path in files:
        rec = CandidateRecord.model_validate(read_json(path))
        if (rec.teacher or "") != "codex":
            n_skip += 1
            continue
        if candidate and candidate not in rec.candidate_id:
            continue
        rec.patch_diff = normalize_git_diff(rec.patch_diff)

        bundle = read_json(rec.bundle_path)
        hcfg = dict(harness_cfg)
        hcfg["domain"] = bundle["domain"]
        rec, _ = verify_candidate(hcfg, bundle, rec, client=client)

        accepted = bool(rec.verification and rec.verification.accepted)
        rec.source = _source_for(accepted, rec)
        write_json(path, rec.model_dump())
        n_acc += accepted
        n_rej += not accepted
        reason = (rec.verification.rejection_reason if rec.verification else "no_verification")
        print(f"  [{'ACCEPT' if accepted else 'reject'}] {rec.candidate_id}"
              f"{'' if accepted else ' :: ' + str(reason)}")
        if limit and (n_acc + n_rej) >= limit:
            break

    result = {"accepted": n_acc, "rejected": n_rej, "skipped": n_skip}
    if rebuild:
        sft_n, dpo_n, _ = _rebuild_datasets(paths)
        result.update(sft=sft_n, dpo=dpo_n)
    print(f"[reverify] DONE accepted={n_acc} rejected={n_rej} "
          f"sft={result.get('sft')} dpo={result.get('dpo')}")
    return result


def add_negatives(config_path: str, *, n_neg: int = 2, rebuild: bool = True) -> dict:
    """Backfill deterministic verified negatives for existing bundles (no Codex).

    For every bundle that already has an accepted candidate but no rejected one,
    recreate a workspace and author `n_neg` REJECTED_INTENTS via the simulated
    author, verify them, and write them as DPO-contrast negatives.
    """
    ccfg = load_config(config_path)
    harness_cfg = load_config(ccfg["harness_config"])
    paths = ccfg["paths"]
    client = llm_client.build_client(harness_cfg)
    runner = CodexRunner(ccfg["codex"])
    cand_dir = Path(paths["candidates_dir"])
    ws_root = Path(paths["workspaces_dir"])

    # Group existing candidates by bundle to find ones lacking a negative.
    by_bundle: dict[str, list[CandidateRecord]] = {}
    for p in sorted(cand_dir.glob("*codex*.json")):
        rec = CandidateRecord.model_validate(read_json(p))
        if (rec.teacher or "") == "codex":
            by_bundle.setdefault(rec.bundle_path, []).append(rec)

    n_added = 0
    for bundle_path, recs in by_bundle.items():
        has_accepted = any(r.verification and r.verification.accepted for r in recs)
        if not has_accepted:
            continue  # negatives only make sense where there's a "chosen" to pair against
        # Additive: REJECTED_INTENTS already present are skipped via out.exists() below.
        bundle = read_json(bundle_path)
        bundle_id = Path(bundle_path).stem
        neg_label = bundle.get("metadata", {}).get("corruption_label", "repair")
        ws_dir = ws_root / f"neg_{bundle_id}"
        create_workspace(str(bundle_path), str(ws_dir),
                         workspace_mode=ccfg["codex"].get("workspace_mode", "minimal"))
        hcfg = dict(harness_cfg)
        hcfg["domain"] = bundle["domain"]
        try:
            for name, cc, add_eval in REJECTED_INTENTS[:n_neg]:
                cand_id = f"{bundle_id}__codex_neg_{name}"
                out = cand_dir / f"{cand_id}.json"
                if out.exists():
                    continue
                runner.reset(ws_dir)
                runner.apply_simulated(ws_dir, cc, add_eval=add_eval, label=neg_label)
                rec = collect_candidate(str(ws_dir), str(bundle_path), cand_id, out=None,
                                        teacher="codex")
                rec, _ = verify_candidate(hcfg, bundle, rec, client=client)
                accepted = bool(rec.verification and rec.verification.accepted)
                rec.source = _source_for(accepted, rec)
                write_json(out, rec.model_dump())
                n_added += not accepted
                print(f"  [{'reject' if not accepted else 'ACCEPT'}] {cand_id}")
        finally:
            remove_workspace(ws_dir)

    result = {"negatives_added": n_added}
    if rebuild:
        sft_n, dpo_n, _ = _rebuild_datasets(paths)
        result.update(sft=sft_n, dpo=dpo_n)
    print(f"[add-negatives] DONE negatives_added={n_added} "
          f"sft={result.get('sft')} dpo={result.get('dpo')}")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--candidate", default=None, help="only re-verify ids containing this substring")
    ap.add_argument("--no-rebuild", action="store_true")
    ap.add_argument("--add-negatives", type=int, metavar="N", default=None,
                    help="instead of re-verifying, backfill N deterministic negatives "
                         "per bundle that lacks one (for DPO contrast)")
    args = ap.parse_args()
    if args.add_negatives is not None:
        add_negatives(args.config, n_neg=args.add_negatives, rebuild=not args.no_rebuild)
    else:
        reverify(args.config, limit=args.limit, candidate=args.candidate,
                 rebuild=not args.no_rebuild)


if __name__ == "__main__":
    main()
