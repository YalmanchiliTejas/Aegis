# Baseline vs Optimized — Comparison

- Tasks: 10
- Baseline success: 0/10
- Optimized success: 10/10
- Avg tokens: 39763 -> 6384  (84.0% reduction)

| task | succ before | succ after | tokens before | tokens after | tok % | invalid b/a | repeated b/a | failure | summary |
|------|-------------|------------|---------------|--------------|-------|-------------|--------------|---------|---------|
| 0 | False | True | 37450 | 6640 | 82.27 | 3/0 | 1/0 | missing_state_persistence | fixed (fail->pass), -82.27% tokens |
| 1 | False | True | 37474 | 6636 | 82.29 | 3/0 | 1/0 | missing_state_persistence | fixed (fail->pass), -82.29% tokens |
| 5 | False | True | 35870 | 5228 | 85.43 | 3/0 | 0/0 | missing_state_persistence | fixed (fail->pass), -85.43% tokens |
| 6 | False | True | 41744 | 7027 | 83.17 | 4/0 | 1/0 | missing_state_persistence | fixed (fail->pass), -83.17% tokens |
| 7 | False | True | 41758 | 7041 | 83.14 | 4/0 | 1/0 | missing_state_persistence | fixed (fail->pass), -83.14% tokens |
| 8 | False | True | 41737 | 7021 | 83.18 | 4/0 | 1/0 | missing_state_persistence | fixed (fail->pass), -83.18% tokens |
| 9 | False | True | 41800 | 7083 | 83.06 | 4/0 | 1/0 | missing_state_persistence | fixed (fail->pass), -83.06% tokens |
| 11 | False | True | 42101 | 6245 | 85.17 | 4/0 | 2/0 | missing_state_persistence | fixed (fail->pass), -85.17% tokens |
| 13 | False | True | 35868 | 4995 | 86.07 | 3/0 | 1/0 | missing_state_persistence | fixed (fail->pass), -86.07% tokens |
| 14 | False | True | 41829 | 5928 | 85.83 | 4/0 | 2/0 | missing_state_persistence | fixed (fail->pass), -85.83% tokens |
