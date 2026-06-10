# Gauntlet Tau Harness Instructions

This repository contains the Gauntlet tau2 repair-data pipeline. Keep changes
focused on generating verified SFT/DPO datasets from Codex-authored repair
patches.

## Dataset Goal

Generate datasets only. Do not train models.

Target outputs:

- `gauntlet_tau_harness/data/training/sft_codex.jsonl`
- `gauntlet_tau_harness/data/training/dpo_codex.jsonl`
- `gauntlet_tau_harness/data/training/dataset_manifest.json`
- `gauntlet_tau_harness/data/training/quality_report.md`

Every SFT row must come from an accepted, verified Codex patch. Every DPO pair
must use the same Trace Repair Bundle prompt for the chosen and rejected
responses.

## Codex Teacher Rules

When repairing a bundle, read `trace_repair_bundle.json` first.

Generate a minimal code/config/eval patch that:

- fixes the root cause in the failed trace
- reduces token usage if possible
- improves workflow success if possible
- adds or updates a regression eval
- does not edit benchmark, clone, customer, secret, or raw task-answer data
- does not weaken verifier logic
- does not hardcode task-specific answers
- keeps the patch minimal
- leaves the repo runnable

Allowed repair targets:

- `gauntlet_tau_harness/harness/`
- `gauntlet_tau_harness/config.yaml`
- `gauntlet_tau_harness/evals/`
- `gauntlet_tau_harness/repair_data/`

Forbidden targets:

- benchmark data
- clone/customer data
- `.env`, secrets, credentials
- raw task answers

After editing, leave only the intended patch in `git diff`.

## Commands

Generate the Codex dataset, resuming after interruptions or usage limits:

```bash
python -m gauntlet_tau_harness.teacher_data.generate_codex_dataset \
  --config gauntlet_tau_harness/teacher_data/codex_dataset_config.yaml \
  --resume
```

Build SFT from verified Codex candidates:

```bash
python -m gauntlet_tau_harness.teacher_data.build_sft_from_codex \
  --candidates gauntlet_tau_harness/data/candidates \
  --out gauntlet_tau_harness/data/training/sft_codex.jsonl
```

Build DPO from verified Codex candidates:

```bash
python -m gauntlet_tau_harness.teacher_data.build_dpo_from_codex \
  --candidates gauntlet_tau_harness/data/candidates \
  --out gauntlet_tau_harness/data/training/dpo_codex.jsonl
```

## Verification

Before considering a pipeline change complete, run:

```bash
python -m py_compile \
  gauntlet_tau_harness/teacher_data/generate_codex_dataset.py \
  gauntlet_tau_harness/teacher_data/verify_codex_candidate.py \
  gauntlet_tau_harness/teacher_data/verify_patch_runtime.py \
  gauntlet_tau_harness/teacher_data/create_codex_workspace.py \
  gauntlet_tau_harness/teacher_data/quota_manager.py
```

For dataset generation, rely on the verifier outputs and manifest, not raw Codex
output. Do not include Codex transcripts or hidden reasoning in training rows.
