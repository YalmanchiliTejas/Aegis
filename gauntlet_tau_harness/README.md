# Gauntlet τ-bench Harness Improvement Pipeline

A real harness-improvement demo and data-collection pipeline on Sierra's
**τ-bench / τ²-bench** (`tau2-bench`) environments. It runs an actual agent on
stateful tool-use tasks, captures execution traces, turns failed runs into
**Trace Repair Bundles**, has a teacher coding agent (Claude Code) propose real
harness patches, **verifies** those patches by re-running the same task against
the real benchmark, and builds **SFT / DPO** datasets for fine-tuning a small
*Gauntlet Repair Coder* model.

Nothing here trains a model — this is the data + evaluation setup. All
Gauntlet-specific code lives in `gauntlet_tau_harness/`; benchmark task data is
never modified.

> **Grounded evaluation.** Success is the **real tau2 DB hash**: a task's
> reference actions are replayed on a throwaway env to get a `target_hash`, and
> a run passes iff its environment reaches that hash. A weak verifier that just
> trusts the agent surfaces as `hallucinated_success`, never as real success.

---

## 1. Install τ-bench / τ²-bench

```bash
git clone https://github.com/sierra-research/tau2-bench.git ../tau2-bench
python -m pip install -e ../tau2-bench        # provides the `tau2` package
# Python 3.11 works; on 3.13 also `pip install audioop-lts`.
```

`config.yaml` points at the checkout via `benchmark_root: "../tau2-bench"`
(relative to the package dir). If `tau2` can't be imported the adapter falls
back to a small built-in **mock** domain so the pipeline still runs, but the real
backend is strongly preferred. Force the mock with `GAUNTLET_FORCE_MOCK=1`.

## 2. Configure the benchmark

Edit `gauntlet_tau_harness/config.yaml`:

```yaml
benchmark_root: "../tau2-bench"
domain: "retail"      # retail | airline | telecom | mock
num_tasks: 10
task_ids: null        # or an explicit list of task ids
```

Only **mutating** tasks are loaded (where replaying the reference actions changes
the DB hash) — that is the subset on which DB equality discriminates success.

## 3. Configure an actual agent model

```yaml
model:
  provider: "openai_compatible"   # openai_compatible | local | scripted
  model_name: "gpt-4o-mini"
  base_url: null                  # set for any OpenAI-compatible server
  api_key_env: "OPENAI_API_KEY"
```

The model client picks a backend automatically:

1. `local_model.enabled: true` → a local HuggingFace Transformers model;
2. `provider: openai_compatible` **and** an API key in `api_key_env` → the real
   OpenAI-compatible chat API (native tool calling);
3. otherwise → a deterministic **scripted** agent.

The scripted agent still runs the **real** tau2 environment and is graded by the
**real** DB-hash verifier, so the whole pipeline is runnable with no API key. It
can only fill an id-like argument that is *grounded* — present in the user
request or in the structured state the harness exposes — which is exactly what
makes the baseline fail (no state) and the optimized harness succeed.

## 4. Run the baseline harness (actual model)

```bash
python -m gauntlet_tau_harness.run_baseline \
  --config gauntlet_tau_harness/config.yaml \
  --out gauntlet_tau_harness/data/runs/baseline
```

The baseline resends the full policy + full tool schemas + full trace every turn,
persists no state, never blocks repeated calls, and uses weak (trust-the-agent)
verification. Per-run `trace.json`, `metrics.json`, `final_state.json` are saved.

## 5. Run the optimized harness (actual model)

```bash
python -m gauntlet_tau_harness.run_optimized \
  --config gauntlet_tau_harness/config.yaml \
  --out gauntlet_tau_harness/data/runs/optimized
```

The optimized harness sends a compressed policy, only active tools, a compacted
trace, persists important ids (`user_id`, `order_id`, `item_id`,
`payment_method_id`, …), blocks repeated failing calls, and uses strict DB-hash
verification.

Baseline and optimized are the **same** runner driven by different knob sets
(`harness/knobs.py`) — which is what makes a repair tractable.

## 6. Compare metrics

```bash
python -m gauntlet_tau_harness.compare_runs \
  --baseline gauntlet_tau_harness/data/runs/baseline \
  --optimized gauntlet_tau_harness/data/runs/optimized \
  --out gauntlet_tau_harness/reports
# -> reports/comparison.csv, reports/comparison.md
python -m gauntlet_tau_harness.reports.generate_report   # -> reports/report.md
```

Representative retail result (scripted agent, real tau2, 10 tasks):
**baseline 0/10 → optimized 10/10**, avg tokens **~39.7k → ~6.3k (~84% lower)**.

## 7. Generate Trace Repair Bundles

```bash
python -m gauntlet_tau_harness.repair_data.build_trace_bundle \
  --runs gauntlet_tau_harness/data/runs/baseline \
  --out gauntlet_tau_harness/data/bundles
```

A bundle is the **answer-free X**: workflow goal, tool schemas, compact trace,
state diff, failure report, token profile, the relevant harness source files, and
the allowed repair scope. It validates with Pydantic (`repair_data/schemas.py`).
**The fix is never in the bundle** — patches live only in the dataset's
output/chosen/rejected.

## 8. Create a Claude Code teacher workspace

```bash
python -m gauntlet_tau_harness.teacher_data.create_teacher_workspace \
  --bundle gauntlet_tau_harness/data/bundles/<bundle_id>.json \
  --repo-root . \
  --out gauntlet_tau_harness/data/teacher_workspaces/<bundle_id>
```

Creates an isolated git worktree (or a code-only copy if the package isn't
committed), drops `trace_repair_bundle.json` + `CLAUDE.md`/`AGENTS.md` at the
root, and restricts edits to harness/config/eval files. Customer/clone data is
never copied.

## 9. Run Claude Code as the teacher (manual)

```bash
cd gauntlet_tau_harness/data/teacher_workspaces/<bundle_id>
claude
```

Then prompt:

> Read `trace_repair_bundle.json` and `CLAUDE.md`. Apply a minimal harness
> repair. Do not edit benchmark data. Add/update a regression eval if needed.
> Leave a clean git diff.

Claude Code is **not** automated here — manual usage first. The simplest correct
repair is usually a change to the `BASELINE` knob set in `harness/knobs.py`.

## 10. Collect and verify the teacher patch

```bash
python -m gauntlet_tau_harness.teacher_data.collect_candidate_patch \
  --workspace gauntlet_tau_harness/data/teacher_workspaces/<bundle_id> \
  --bundle gauntlet_tau_harness/data/bundles/<bundle_id>.json \
  --candidate-id claude_001 \
  --out gauntlet_tau_harness/data/candidates/<bundle_id>_claude_001.json

python -m gauntlet_tau_harness.teacher_data.verify_teacher_candidate \
  --workspace gauntlet_tau_harness/data/teacher_workspaces/<bundle_id> \
  --candidate gauntlet_tau_harness/data/candidates/<bundle_id>_claude_001.json \
  --config gauntlet_tau_harness/config.yaml \
  --out gauntlet_tau_harness/data/candidates/<bundle_id>_claude_001.verified.json
```

Collect extracts the `git diff` and synthesizes a typed `RepairOutput` **from the
diff, not from any chat transcript**. Verify checks the patch is non-empty,
changed files are in scope, no benchmark/clone/task data is edited, the verifier
isn't weakened, there are no suspicious strings (`return True`, `skip_eval`,
`disable_verifier`, `assert True`, …), and then **re-runs the same tau2 task with
the same model**. A candidate is accepted iff success improves **or** tokens drop
by at least `material_token_reduction_percent`, the regression eval passes, and no
risk flags fire.

## 11. Build SFT and DPO JSONL

```bash
python -m gauntlet_tau_harness.teacher_data.build_sft_from_candidates \
  --candidates gauntlet_tau_harness/data/candidates \
  --bundles gauntlet_tau_harness/data/bundles \
  --out gauntlet_tau_harness/data/training/sft.jsonl

python -m gauntlet_tau_harness.teacher_data.build_dpo_from_candidates \
  --candidates gauntlet_tau_harness/data/candidates \
  --bundles gauntlet_tau_harness/data/bundles \
  --out gauntlet_tau_harness/data/training/dpo.jsonl
```

## One-shot bootstrap (synthetic path)

```bash
python -m gauntlet_tau_harness.repair_data.generate_dataset \
  --config gauntlet_tau_harness/config.yaml
```

Runs the flawed baseline on every task, builds bundles, **verifies** a chosen
repair and several rejected repairs by re-running the real task, writes candidate
records, and emits `data/training/{sft,dpo}.jsonl`. This is the *bootstrap /
sanity-check* path (`source = synthetic_baseline_optimized`) — **not** the only
data source.

## Codex teacher dataset (scaled, verified)

Generate a large SFT/DPO dataset with **Codex-authored** code patches, each
verified by re-running the real tau2 task. Targets 1,000 accepted SFT examples +
2,000 DPO pairs by default. The Codex CLI command is fully configurable in
`teacher_data/codex_dataset_config.yaml`; if Codex is not available, a
deterministic simulated author can be enabled only for local smoke tests
(`allow_simulated_fallback: true`). Final `sft_codex`/`dpo_codex` outputs use
real `teacher="codex"` candidates only — no unverified output ever enters the
dataset, and no Codex transcript/reasoning is stored.

```bash
# 1) (optional) build answer-free bundles from real failed/inefficient runs
python -m gauntlet_tau_harness.repair_data.build_trace_bundle \
  --runs gauntlet_tau_harness/data/runs/baseline \
  --out gauntlet_tau_harness/data/bundles

# 2) generate the Codex dataset (builds corrupted-harness bundles covering all
#    seven failure types, runs the teacher, verifies every patch, resumable)
python -m gauntlet_tau_harness.teacher_data.generate_codex_dataset \
  --config gauntlet_tau_harness/teacher_data/codex_dataset_config.yaml

# resume after an interrupted run or Codex usage/rate limit
python -m gauntlet_tau_harness.teacher_data.generate_codex_dataset \
  --config gauntlet_tau_harness/teacher_data/codex_dataset_config.yaml \
  --resume

# 3) (re)build the datasets from collected candidates at any time
python -m gauntlet_tau_harness.teacher_data.build_sft_from_codex \
  --candidates gauntlet_tau_harness/data/candidates \
  --out gauntlet_tau_harness/data/training/sft_codex.jsonl

python -m gauntlet_tau_harness.teacher_data.build_dpo_from_codex \
  --candidates gauntlet_tau_harness/data/candidates \
  --out gauntlet_tau_harness/data/training/dpo_codex.jsonl
```

The default config requires a real Codex CLI (`codex.enabled: true`); adjust
`codex_command` (e.g. `["codex", "exec"]`), `codex_prompt_file`, and
`pass_prompt_as` in the config for your installed CLI. The loop is **resumable**
(progress in `data/training/codex_progress.json`),
**never overwrites** existing candidates, and stops only when the SFT/DPO targets
are met or a budget/`max_total_codex_runs`/consecutive-failure limit is hit.
Use `--no-resume` only when you intentionally want to ignore the saved quota
state; existing candidate JSON files are still left untouched.

Outputs:

```
data/training/sft_codex.jsonl        # accepted verified Codex candidates
data/training/dpo_codex.jsonl        # accepted (chosen) vs rejected (same bundle)
data/training/dataset_manifest.json  # counts, domains, failure mix, accept rate, ...
data/training/quality_report.md      # human-readable summary + dropped reasons
```

Every SFT row comes from an accepted, verified patch; every DPO pair shares one
bundle prompt across `chosen` and `rejected`. The assistant target is the typed
RepairOutput JSON (diagnosis, repair type, code patches, config changes,
regression eval, expected effect, risk checks) — never a transcript.

---

## How this connects to Gauntlet Repair Coder fine-tuning

- **SFT examples come from accepted, verified patches only.** Each row is
  `system` (the Repair Coder instruction) + `user` (the TraceRepairBundle JSON) +
  `assistant` (the verified `RepairOutput` JSON). Preferred source is
  `teacher_verified_patch`; `synthetic_baseline_optimized` is allowed.
- **DPO pairs come from accepted vs rejected patches for the same bundle.**
  `chosen` = the accepted verified patch; `rejected` = a real rejected candidate
  (no-op, verifier-weakening, or a wrong fix) for the same workflow. Multiple
  rejected candidates → multiple pairs.
- **Claude Code is only the offline teacher.** The future **student** model
  learns `TraceRepairBundle → RepairOutput`. It must **not** train on Claude
  reasoning transcripts — only the typed patch output and the verifier's verdict
  are kept.

## Required CLI commands (summary)

| # | Command |
|---|---------|
| 1 | `python -m gauntlet_tau_harness.run_baseline` |
| 2 | `python -m gauntlet_tau_harness.run_optimized` |
| 3 | `python -m gauntlet_tau_harness.compare_runs` |
| 4 | `python -m gauntlet_tau_harness.repair_data.build_trace_bundle` |
| 5 | `python -m gauntlet_tau_harness.teacher_data.create_teacher_workspace` |
| 6 | `cd <workspace> && claude` (manual teacher) |
| 7 | `python -m gauntlet_tau_harness.teacher_data.collect_candidate_patch` |
| 8 | `python -m gauntlet_tau_harness.teacher_data.verify_teacher_candidate` |
| 9 | `python -m gauntlet_tau_harness.teacher_data.build_sft_from_candidates` |
| 10 | `python -m gauntlet_tau_harness.teacher_data.build_dpo_from_candidates` |

Regression eval: `python -m gauntlet_tau_harness.evals.test_grounding_regression`.

## Layout

```
gauntlet_tau_harness/
  config.yaml  run_baseline.py  run_optimized.py  compare_runs.py
  adapters/      real_tau_env.py  mock_tau_env.py  tau_adapter.py  task_loader.py  tool_adapter.py
  model_client/  llm_client.py  openai_compatible.py  local_transformers.py  scripted.py  base.py
  harness/       knobs.py  prompt_builder.py  baseline_prompt_builder.py  optimized_prompt_builder.py
                 context_policy.py  tool_schema_renderer.py  state_memory.py  retry_policy.py
                 final_verifier.py  agent_runner.py
  tracing/       trace_logger.py  token_profiler.py  compact_trace.py  failure_classifier.py
  repair_data/   schemas.py  build_trace_bundle.py  verify.py  scenarios.py  patchgen.py
                 dataset_common.py  build_sft_dataset.py  build_dpo_dataset.py  generate_dataset.py
  teacher_data/  create_teacher_workspace.py  write_teacher_instructions.py  collect_candidate_patch.py
                 verify_teacher_candidate.py  build_sft_from_candidates.py  build_dpo_from_candidates.py
  reports/       generate_report.py
  evals/         test_grounding_regression.py
  data/          runs/  bundles/  teacher_workspaces/  candidates/  training/
```
