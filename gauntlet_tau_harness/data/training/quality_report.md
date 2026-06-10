# Codex Dataset — Quality Report

- SFT examples: **41** (target 1000)
- DPO pairs: **46** (target 2000)
- Accepted candidates: 0  |  Rejected: 26
- Verifier pass rate: 1.577
- Avg token reduction (accepted): -26.11%
- Avg success-improvement rate (accepted): 0.805
- Codex runs used: 28
- Teacher backends: {'codex': 41}

## Domains

- retail: 41

## Failure-type distribution (accepted)

- hallucinated_success: 5
- missing_grounding: 6
- missing_state_persistence: 6
- repeated_failed_action: 4
- token_bloat: 8
- weak_final_verification: 5
- wrong_tool_schema: 7

## Dropped by quality filter

- none
