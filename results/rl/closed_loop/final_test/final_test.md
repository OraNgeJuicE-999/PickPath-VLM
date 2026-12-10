final_test (data/v1, tables data/v1/tables_final/final_test.npz, rear_axle_to_center_m 0.15); evaluated ONCE (2026-12-09 16:24). multi = >= 2 options, STOP counted. The chosen policy run 5 + STOP-streak limit 3 picks exactly like run 5 here: every record is one decision with no history of the policy's own previous STOPs, so the streak limit never triggers offline.

| arm | multi n | collision | ep | STOP | all n | all collision | all ep |
|---|---|---|---|---|---|---|---|
| NAVSIM fixed [5,5,2,2] | 496 | 0.113 | 0.882 | 0.012 | 511 | 0.112 | 0.884 |
| CMA-ES v1 fixed | 496 | 0.093 | 0.846 | 0.075 | 511 | 0.092 | 0.849 |
| SAC 4 weights (run 1) | 496 | 0.107 | 0.884 | 0.018 | 511 | 0.106 | 0.885 |
| SAC 4 weights + STOP bias (run 5) = chosen policy (+ streak limit 3, which cannot trigger offline) | 496 | 0.085 | 0.870 | 0.062 | 511 | 0.084 | 0.872 |
| STOP-gate MLP (limit 0.05) | 496 | 0.079 | 0.881 | 0.069 | 511 | 0.078 | 0.882 |
| weight oracle (hindsight) | 496 | 0.065 | 0.926 | 0.050 | 511 | 0.065 | 0.926 |
| weight + STOP oracle (hindsight) | 496 | 0.000 | 0.969 | 0.115 | 511 | 0.002 | 0.968 |
| oracle (true futures) | 496 | 0.000 | 0.992 | 0.089 | 511 | 0.002 | 0.991 |
