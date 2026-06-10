# Gauntlet τ-bench Harness Improvement Report

- **Task set:** tau2-bench (10 tasks)
- **Domain:** retail
- **Num tasks:** 10
- **Model:** scripted-oracle-replay

## Metrics

| metric | baseline | optimized |
|--------|----------|-----------|
| success | 0/10 | 10/10 |
| avg tokens | 39763 | 6384 |
| avg token reduction | — | 83.9% |
| invalid tool calls | 36 | 0 |
| repeated calls | 11 | 0 |

## Example traces

### Example 1: task 0
- **What failed (baseline):** `missing_state_persistence` — 3 invalid tool call(s); the run did not reach the target DB state.
- **What changed in the harness:** enabled state persistence so ids returned by earlier tools are grounded, compacted policy/tools/trace, kept strict DB-hash verification.
- **Why it improved:** required ids became available to the agent → the mutating call succeeded → target hash reached; tokens 37450 → 6640 (82.27% lower).

### Example 2: task 1
- **What failed (baseline):** `missing_state_persistence` — 3 invalid tool call(s); the run did not reach the target DB state.
- **What changed in the harness:** enabled state persistence so ids returned by earlier tools are grounded, compacted policy/tools/trace, kept strict DB-hash verification.
- **Why it improved:** required ids became available to the agent → the mutating call succeeded → target hash reached; tokens 37474 → 6636 (82.29% lower).

### Example 3: task 5
- **What failed (baseline):** `missing_state_persistence` — 3 invalid tool call(s); the run did not reach the target DB state.
- **What changed in the harness:** enabled state persistence so ids returned by earlier tools are grounded, compacted policy/tools/trace, kept strict DB-hash verification.
- **Why it improved:** required ids became available to the agent → the mutating call succeeded → target hash reached; tokens 35870 → 5228 (85.43% lower).

