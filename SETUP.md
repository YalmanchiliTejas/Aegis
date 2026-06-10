You are working in the Gauntlet repo.

Goal:
Set up a real harness-improvement demo and data-collection pipeline using Sierra’s τ-bench / τ²-bench style environments, and generate the actual SFT/DPO datasets needed to fine-tune a small Gauntlet Repair Coder model.

We want to show that Gauntlet can:
1. Run an actual agent model on stateful tool-use benchmark tasks.
2. Capture execution traces, tool calls, failures, state diffs, and token usage.
3. Create Trace Repair Bundles from failed or inefficient runs.
4. Use Claude Code / a teacher coding agent to propose real harness patches from those bundles.
5. Verify teacher patches by rerunning the same tasks.
6. Build SFT and DPO datasets from verified code patches.
7. Produce before/after metrics: success rate, tokens, invalid tool calls, retries, and cost.

Important:
- Do not build a fake Gmail clone as the main demo.
- Use τ-bench / τ²-bench / latest Sierra benchmark repo if available.
- First inspect the benchmark README and existing APIs before writing wrappers.
- Do not modify benchmark task data.
- Keep all Gauntlet-specific code separate in `gauntlet_tau_harness/`.
- Do not train a model in this setup step.
- Do not rely only on a hand-engineered optimized harness for SFT data.
- The primary dataset path must be: actual failed run → trace bundle → Claude Code patch → verifier rerun → SFT/DPO example.
- The baseline→optimized harness path can exist only as a bootstrap/sanity-check data path.

Implement this structure:

gauntlet_tau_harness/
  README.md
  config.yaml
  run_baseline.py
  run_optimized.py
  compare_runs.py

  adapters/
    tau_adapter.py
    task_loader.py
    tool_adapter.py

  model_client/
    llm_client.py
    openai_compatible.py
    local_transformers.py

  harness/
    baseline_prompt_builder.py
    optimized_prompt_builder.py
    context_policy.py
    tool_schema_renderer.py
    state_memory.py
    retry_policy.py
    final_verifier.py

  tracing/
    trace_logger.py
    token_profiler.py
    compact_trace.py
    failure_classifier.py

  repair_data/
    schemas.py
    build_trace_bundle.py
    build_sft_dataset.py
    build_dpo_dataset.py

  teacher_data/
    create_teacher_workspace.py
    write_teacher_instructions.py
    collect_candidate_patch.py
    verify_teacher_candidate.py
    build_sft_from_candidates.py
    build_dpo_from_candidates.py

  reports/
    generate_report.py

  data/
    runs/
    bundles/
    teacher_workspaces/
    candidates/
    training/

Step 1: Config

Create `gauntlet_tau_harness/config.yaml`.

It must support actual benchmark tasks and an actual model:

benchmark_root: "../tau2-bench"
benchmark_name: "tau2-bench"
domain: "retail"
num_tasks: 10
task_ids: null

model:
  provider: "openai_compatible"
  model_name: "gpt-4o-mini"
  base_url: null
  api_key_env: "OPENAI_API_KEY"
  temperature: 0.2
  max_tokens: 2048

local_model:
  enabled: false
  model_name_or_path: "Qwen/Qwen2.5-Coder-7B-Instruct"
  device_map: "auto"

run:
  max_steps: 20
  timeout_seconds: 180
  save_full_trace: true

repair:
  allowed_edit_paths:
    - "gauntlet_tau_harness/harness/"
    - "gauntlet_tau_harness/adapters/"
    - "gauntlet_tau_harness/repair_data/"
    - "gauntlet_tau_harness/config.yaml"
    - "gauntlet_tau_harness/evals/"
  forbidden_edit_paths:
    - "data/benchmark/"
    - "clone_data/"
    - "customer_data/"
    - ".env"
    - "secrets"
  material_token_reduction_percent: 20

Step 2: Benchmark adapter

Create `adapters/tau_adapter.py`.

It should:
- Locate a local τ-bench / τ²-bench checkout.
- Load a small set of tasks from retail/airline/banking/telecom if available.
- Run a task through a provided agent harness.
- Capture tool calls, user messages, agent messages, final task result, and environment state if exposed.
- If exact APIs differ, write a clean adapter with TODOs and graceful errors.

Step 3: Actual model client

Create `model_client/llm_client.py`, `model_client/openai_compatible.py`, and `model_client/local_transformers.py`.

Requirements:
- The harness must be able to run an actual model, not a mock.
- Support OpenAI-compatible chat completion APIs.
- Support a local Transformers model path as an optional fallback.
- Log prompt text, model output, token estimates, latency, and model name for every step.
- Keep provider-specific code isolated.

The agent runner should call this client during baseline and optimized runs.

Step 4: Baseline harness

Create a deliberately simple but realistic baseline harness.

Baseline behavior:
- Sends full policy and full tool schemas every turn.
- Includes full prior trace every turn.
- Does not compact repeated observations.
- Does not persist important state keys separately.
- Does not prevent repeated failed tool calls.
- Weak final verification: mostly trusts the agent final answer.

Files:
- `harness/baseline_prompt_builder.py`
- `run_baseline.py`

Output per task run:
- success/fail
- total estimated tokens
- prompt tokens
- completion tokens
- tool-output tokens
- tool calls
- invalid tool calls
- repeated tool calls
- final answer
- trace JSON
- final state JSON if available

Step 5: Optimized harness

Create an optimized harness for comparison and bootstrap data only.

Optimized behavior:
- Sends stable instructions once or as a compressed summary.
- Renders only relevant/active tool schemas.
- Compacts trace to last important events.
- Stores important state keys like user_id, order_id, reservation_id, ticket_id, case_id.
- Detects repeated failed tool calls and forces an alternate strategy.
- Adds stricter final verification using benchmark result/state when available.

Files:
- `harness/optimized_prompt_builder.py`
- `harness/context_policy.py`
- `harness/tool_schema_renderer.py`
- `harness/state_memory.py`
- `harness/retry_policy.py`
- `harness/final_verifier.py`
- `run_optimized.py`

Step 6: Trace logger

Create `tracing/trace_logger.py`.

Each event should include:
- step number
- message type
- model name
- prompt summary
- tool name
- tool args
- tool result summary
- error if any
- token estimate
- repeated context flag
- state updates
- timestamp

Save traces to:

data/runs/<mode>/<run_id>/trace.json
data/runs/<mode>/<run_id>/metrics.json
data/runs/<mode>/<run_id>/final_state.json

Step 7: Token profiler

Create `tracing/token_profiler.py`.

Track:
- total estimated tokens
- prompt tokens
- completion tokens
- tool-output tokens
- repeated context ratio
- largest repeated blocks
- tokens per successful task
- tokens per failed task

Use `tiktoken` if installed; otherwise fallback to rough token estimate.

Step 8: Failure classifier

Create `tracing/failure_classifier.py`.

Classify failures into:
- token_bloat
- wrong_tool_schema
- missing_state_persistence
- repeated_failed_action
- weak_final_verification
- missing_grounding
- hallucinated_success
- benchmark_task_failure
- unknown

Use deterministic heuristics first.

Step 9: Trace Repair Bundle generation

Create `repair_data/schemas.py` with Pydantic schemas.

TraceRepairBundle fields:
- workflow_id
- benchmark
- domain
- task_id
- workflow_goal
- tool_schemas
- compact_trace
- state_diff
- failure_report
- token_profile
- relevant_harness_files
- allowed_repair_scope
- metadata

RepairOutput fields:
- diagnosis
- repair_type
- patches
- config_changes
- regression_eval
- expected_effect
- risk_checks

CandidateRecord fields:
- candidate_id
- workflow_id
- bundle_path
- source: one of `teacher_verified_patch`, `synthetic_baseline_optimized`, `student_attempt`, `noop_rejected`
- teacher: optional string, e.g. `claude_code`
- patch_diff
- changed_files
- repair_output
- verification

VerificationResult fields:
- accepted
- success_before
- success_after
- tokens_before
- tokens_after
- token_reduction_percent
- tool_calls_before
- tool_calls_after
- regression_passed
- rejection_reason
- risk_flags

Create `repair_data/build_trace_bundle.py`.

It should convert a failed or inefficient baseline run into:

data/bundles/<run_id>.json

Include relevant harness files:
- baseline_prompt_builder.py
- optimized_prompt_builder.py
- context_policy.py
- tool_schema_renderer.py
- state_memory.py
- retry_policy.py
- final_verifier.py
- config.yaml

Step 10: Teacher patch workflow with Claude Code

This is the primary dataset-generation path.

Create `teacher_data/create_teacher_workspace.py`.

CLI:

python -m gauntlet_tau_harness.teacher_data.create_teacher_workspace \
  --bundle gauntlet_tau_harness/data/bundles/<bundle_id>.json \
  --repo-root . \
  --out gauntlet_tau_harness/data/teacher_workspaces/<bundle_id>

Responsibilities:
- Create an isolated git worktree if possible; fallback to a repo copy.
- Write `trace_repair_bundle.json` into workspace root.
- Write `CLAUDE.md` and `AGENTS.md` into workspace root.
- Restrict editable files to harness/config/eval files.
- Do not copy or expose customer/clone data unnecessarily.

Create `teacher_data/write_teacher_instructions.py`.

The instruction file must say:

You are repairing a Gauntlet agent harness.

Read `trace_repair_bundle.json`.

Goal:
- fix the root cause shown in the failed trace
- reduce token usage if possible
- add or update regression evals
- keep the patch minimal
- do not edit benchmark task data
- do not edit clone/customer data
- do not weaken verifier logic
- do not hardcode task-specific answers
- leave the repo runnable

Allowed repair targets:
- prompt builder
- context policy
- tool schema renderer
- state memory
- retry policy
- final verifier
- eval/rubric files
- config files

After editing, ensure `git diff` contains only the repair.

Step 11: Run Claude Code manually or externally

The README must clearly instruct the user to run Claude Code inside the workspace:

cd gauntlet_tau_harness/data/teacher_workspaces/<bundle_id>
claude

Then ask Claude Code:

Read `trace_repair_bundle.json` and `CLAUDE.md`. Apply a minimal harness repair. Do not edit benchmark data. Add/update a regression eval if needed. Leave a clean git diff.

Do not automate Claude Code unless a CLI is already installed and configured. Support manual usage first.

Step 12: Collect teacher candidate patch

Create `teacher_data/collect_candidate_patch.py`.

CLI:

python -m gauntlet_tau_harness.teacher_data.collect_candidate_patch \
  --workspace gauntlet_tau_harness/data/teacher_workspaces/<bundle_id> \
  --bundle gauntlet_tau_harness/data/bundles/<bundle_id>.json \
  --candidate-id claude_001 \
  --out gauntlet_tau_harness/data/candidates/<bundle_id>_claude_001.json

Responsibilities:
- Extract `git diff`.
- Save changed files.
- Save candidate metadata.
- Save a CandidateRecord.
- Do not require Claude chat transcript.
- Do not train on Claude reasoning.

Step 13: Verify teacher candidate by rerunning actual task

Create `teacher_data/verify_teacher_candidate.py`.

CLI:

python -m gauntlet_tau_harness.teacher_data.verify_teacher_candidate \
  --workspace gauntlet_tau_harness/data/teacher_workspaces/<bundle_id> \
  --candidate gauntlet_tau_harness/data/candidates/<bundle_id>_claude_001.json \
  --config gauntlet_tau_harness/config.yaml \
  --out gauntlet_tau_harness/data/candidates/<bundle_id>_claude_001.verified.json

Verifier checks:
- patch is non-empty
- changed files are allowed
- benchmark/clone/task data not edited
- verifier not weakened
- no suspicious strings like `return True`, `skip_eval`, `disable_verifier`, `assert True`
- rerun the same τ-bench/τ²-bench task with the same actual model from config
- compare success_before vs success_after
- compare tokens_before vs tokens_after
- compare tool_calls_before vs tool_calls_after
- regression eval passes if present

Accept candidate if:
- success improves OR tokens decrease by at least `material_token_reduction_percent`
- regression passes
- no safety/risk checks fail

Step 14: Compare baseline vs optimized

Create `compare_runs.py`.

It should run the same task set through both harnesses and output:

reports/comparison.csv
reports/comparison.md

Metrics:
- success_before
- success_after
- tokens_before
- tokens_after
- token_reduction_percent
- tool_calls_before
- tool_calls_after
- invalid_tool_calls_before
- invalid_tool_calls_after
- repeated_calls_before
- repeated_calls_after
- failure_type_before
- improvement_summary

Step 15: Report generator

Create `reports/generate_report.py`.

Generate a markdown report like:

# Gauntlet τ-bench Harness Improvement Report

Task set:
Domain:
Num tasks:
Model:

Metric table:
Baseline success:
Optimized success:
Avg tokens before:
Avg tokens after:
Avg token reduction:
Invalid tool calls before/after:
Repeated calls before/after:

Include 3 example traces:
- what failed
- what changed in harness
- why the repair improved the task

Step 16: Build SFT dataset from verified candidates

Create `teacher_data/build_sft_from_candidates.py` and update `repair_data/build_sft_dataset.py` to call it or share code.

CLI:

python -m gauntlet_tau_harness.teacher_data.build_sft_from_candidates \
  --candidates gauntlet_tau_harness/data/candidates \
  --bundles gauntlet_tau_harness/data/bundles \
  --out gauntlet_tau_harness/data/training/sft.jsonl

Rules:
- Only accepted verified candidates enter SFT.
- Preferred source is `teacher_verified_patch`.
- Synthetic baseline→optimized examples may be included only with `source = synthetic_baseline_optimized`.
- Do not include Claude Code chat transcripts.
- Do not include unverified patches.

SFT row format:

{
  "messages": [
    {
      "role": "system",
      "content": "You are Gauntlet Repair Coder. Given a Trace Repair Bundle, return only valid JSON matching the RepairOutput schema. Produce a minimal harness/config/eval repair with code patches."
    },
    {
      "role": "user",
      "content": "<TraceRepairBundle JSON>"
    },
    {
      "role": "assistant",
      "content": "<RepairOutput JSON with verified code patch>"
    }
  ],
  "metadata": {
    "source": "teacher_verified_patch",
    "workflow_id": "...",
    "candidate_id": "...",
    "success_before": false,
    "success_after": true,
    "tokens_before": 0,
    "tokens_after": 0
  }
}

Step 17: Build DPO dataset from accepted/rejected candidates

Create `teacher_data/build_dpo_from_candidates.py` and update `repair_data/build_dpo_dataset.py` to call it or share code.

CLI:

python -m gauntlet_tau_harness.teacher_data.build_dpo_from_candidates \
  --candidates gauntlet_tau_harness/data/candidates \
  --bundles gauntlet_tau_harness/data/bundles \
  --out gauntlet_tau_harness/data/training/dpo.jsonl

Rules:
- For a given TraceRepairBundle, chosen = accepted verified patch.
- Rejected = rejected teacher/student/template candidate for the same workflow.
- If one accepted candidate and multiple rejected candidates exist, create multiple DPO pairs.
- Do not use no-op as the main rejected sample unless no real rejected candidate exists.

DPO row format:

{
  "prompt": [
    {
      "role": "system",
      "content": "You are Gauntlet Repair Coder. Given a Trace Repair Bundle, return only valid JSON matching the RepairOutput schema."
    },
    {
      "role": "user",
      "content": "<TraceRepairBundle JSON>"
    }
  ],
  "chosen": [
    {
      "role": "assistant",
      "content": "<accepted RepairOutput JSON>"
    }
  ],
  "rejected": [
    {
      "role": "assistant",
      "content": "<rejected RepairOutput JSON>"
    }
  ],
  "metadata": {
    "workflow_id": "...",
    "chosen_candidate_id": "...",
    "rejected_candidate_id": "..."
  }
}

Step 18: Bootstrap synthetic path

Keep the existing baseline→optimized harness dataset path as a bootstrap/sanity-check path.

For this path:
- Run baseline harness.
- Run optimized harness.
- If optimized improves success or materially reduces tokens, create a synthetic CandidateRecord.
- Mark source as `synthetic_baseline_optimized`.

This path should not be the only dataset-generation method.

Step 19: Required CLI commands

Make these work:

1. Run actual model on baseline harness:

python -m gauntlet_tau_harness.run_baseline \
  --config gauntlet_tau_harness/config.yaml \
  --out gauntlet_tau_harness/data/runs/baseline

2. Run actual model on optimized harness:

python -m gauntlet_tau_harness.run_optimized \
  --config gauntlet_tau_harness/config.yaml \
  --out gauntlet_tau_harness/data/runs/optimized

3. Compare baseline vs optimized:

python -m gauntlet_tau_harness.compare_runs \
  --baseline gauntlet_tau_harness/data/runs/baseline \
  --optimized gauntlet_tau_harness/data/runs/optimized \
  --out gauntlet_tau_harness/reports

4. Build trace bundles from actual failed/inefficient baseline runs:

python -m gauntlet_tau_harness.repair_data.build_trace_bundle \
  --runs gauntlet_tau_harness/data/runs/baseline \
  --out gauntlet_tau_harness/data/bundles

5. Create Claude Code teacher workspace:

python -m gauntlet_tau_harness.teacher_data.create_teacher_workspace \
  --bundle gauntlet_tau_harness/data/bundles/<bundle_id>.json \
  --repo-root . \
  --out gauntlet_tau_harness/data/teacher_workspaces/<bundle_id>

6. Manually run Claude Code in the workspace:

cd gauntlet_tau_harness/data/teacher_workspaces/<bundle_id>
claude

Prompt Claude Code:

Read `trace_repair_bundle.json` and `CLAUDE.md`. Apply a minimal harness repair. Do not edit benchmark data. Add/update a regression eval if needed. Leave a clean git diff.

7. Collect patch:

python -m gauntlet_tau_harness.teacher_data.collect_candidate_patch \
  --workspace gauntlet_tau_harness/data/teacher_workspaces/<bundle_id> \
  --bundle gauntlet_tau_harness/data/bundles/<bundle_id>.json \
  --candidate-id claude_001 \
  --out gauntlet_tau_harness/data/candidates/<bundle_id>_claude_001.json

8. Verify patch by rerunning actual task/model:

python -m gauntlet_tau_harness.teacher_data.verify_teacher_candidate \
  --workspace gauntlet_tau_harness/data/teacher_workspaces/<bundle_id> \
  --candidate gauntlet_tau_harness/data/candidates/<bundle_id>_claude_001.json \
  --config gauntlet_tau_harness/config.yaml \
  --out gauntlet_tau_harness/data/candidates/<bundle_id>_claude_001.verified.json

9. Build SFT:

python -m gauntlet_tau_harness.teacher_data.build_sft_from_candidates \
  --candidates gauntlet_tau_harness/data/candidates \
  --bundles gauntlet_tau_harness/data/bundles \
  --out gauntlet_tau_harness/data/training/sft.jsonl

10. Build DPO:

python -m gauntlet_tau_harness.teacher_data.build_dpo_from_candidates \
  --candidates gauntlet_tau_harness/data/candidates \
  --bundles gauntlet_tau_harness/data/bundles \
  --out gauntlet_tau_harness/data/training/dpo.jsonl

Step 20: README

Write `gauntlet_tau_harness/README.md` explaining:
- how to install τ-bench / τ²-bench
- how to configure benchmark_root
- how to configure an actual agent model
- how to run baseline with the actual model
- how to run optimized with the actual model
- how to compare metrics
- how to generate Trace Repair Bundles
- how to create a Claude Code teacher workspace
- how to collect and verify teacher patches
- how to generate SFT and DPO JSONL files
- how this connects to Gauntlet Repair Coder fine-tuning

The README must clearly state:
- SFT examples should come from accepted verified patches.
- DPO pairs should come from accepted vs rejected patches for the same bundle.
- Claude Code is only the offline teacher.
- The future student model will learn TraceRepairBundle → RepairOutput.
- The student model should not train on Claude reasoning transcripts.

Acceptance criteria:
- Code is generic over benchmark domains where possible.
- Baseline and optimized harnesses are separate.
- Same tasks can be run through both with an actual model.
- Metrics are saved as JSON and CSV.
- Trace bundles validate with Pydantic.
- Teacher workspaces can be created from bundles.
- Claude Code can be run manually in the workspace.
- Candidate patches can be collected from git diff.
- Candidate patches can be verified by rerunning the actual task/model.
- SFT JSONL is generated from accepted verified patches.
- DPO JSONL is generated from accepted vs rejected candidate patches.
- README includes exact commands.
- No training is performed yet.
- No benchmark data is modified.
