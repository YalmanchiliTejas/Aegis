# Aegis

Aegis is a project repository. This README provides an overview and basic usage information.

## Overview

- Name: Aegis
- Purpose: Repository for the Aegis project.

## Getting Started

1. Clone the repository:
   ```bash
   git clone <repository-url>
   ```
2. Navigate into the project directory:
   ```bash
   cd Aegis
   ```
3. Follow repository-specific setup and usage instructions once available.

## Gauntlet Codex Dataset

Generate answer-free Trace Repair Bundles:

```bash
python -m gauntlet_tau_harness.repair_data.build_trace_bundle \
  --runs gauntlet_tau_harness/data/runs/baseline \
  --out gauntlet_tau_harness/data/bundles
```

Generate the verified Codex dataset:

```bash
python -m gauntlet_tau_harness.teacher_data.generate_codex_dataset \
  --config gauntlet_tau_harness/teacher_data/codex_dataset_config.yaml
```

Resume after a Codex usage/rate limit or interrupted run:

```bash
python -m gauntlet_tau_harness.teacher_data.generate_codex_dataset \
  --config gauntlet_tau_harness/teacher_data/codex_dataset_config.yaml \
  --resume
```

Start a fresh quota state while still refusing to overwrite existing candidate
files:

```bash
python -m gauntlet_tau_harness.teacher_data.generate_codex_dataset \
  --config gauntlet_tau_harness/teacher_data/codex_dataset_config.yaml \
  --no-resume
```

Build SFT:

```bash
python -m gauntlet_tau_harness.teacher_data.build_sft_from_codex \
  --candidates gauntlet_tau_harness/data/candidates \
  --out gauntlet_tau_harness/data/training/sft_codex.jsonl
```

Build DPO:

```bash
python -m gauntlet_tau_harness.teacher_data.build_dpo_from_codex \
  --candidates gauntlet_tau_harness/data/candidates \
  --out gauntlet_tau_harness/data/training/dpo_codex.jsonl
```

## Contributing

Contributions are welcome. Please open issues or pull requests with improvements.

## License

Specify the project license here once decided.
