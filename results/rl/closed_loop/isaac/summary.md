Isaac closed loop vs 2D (same arm, same seeds k). Rates % with Wilson 95 % CI.

**kinematic_ax015**

| arm | n | goal | collision | stopped contact | timeout | chosen freeze | time to goal | STOP dec. % | wall contacts / ep | 2D same arm on these k: goal / collision | identical episodes | same pick per decision | decision cycle s (median / p95) | candidates s (median / p95) | selector s (median) | render s (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NAVSIM fixed [5,5,2,2] | 40 | 95.0 [83.5, 98.6] | 0.0 [0.0, 8.8] | 5.0 [1.4, 16.5] | 5.0 [1.4, 16.5] | 0.0 [0.0, 8.8] | 11.1 | 16.1 | 0.00 | 95.0 / 0.0 | 40/40 | 498/498 | 0.88 / 16.84 | 0.38 / 23.08 | 0.012 | 0.378 |
| SAC 4 weights + STOP bias (run 5) | 40 | 92.5 [80.1, 97.4] | 0.0 [0.0, 8.8] | 2.5 [0.4, 12.9] | 7.5 [2.6, 19.9] | 5.0 [1.4, 16.5] | 11.3 | 23.4 | 0.00 | 92.5 / 0.0 | 40/40 | 526/526 | 0.87 / 17.69 | 0.35 / 20.96 | 0.014 | 0.366 |
| STOP-gate MLP (limit 0.05) | 40 | 92.5 [80.1, 97.4] | 0.0 [0.0, 8.8] | 5.0 [1.4, 16.5] | 7.5 [2.6, 19.9] | 2.5 [0.4, 12.9] | 11.5 | 23.9 | 0.00 | 92.5 / 0.0 | 40/40 | 532/532 | 0.95 / 16.54 | 0.53 / 23.16 | 0.013 | 0.368 |

**physics_ax015**

| arm | n | goal | collision | stopped contact | timeout | chosen freeze | time to goal | STOP dec. % | wall contacts / ep | 2D same arm on these k: goal / collision | identical episodes | same pick per decision | decision cycle s (median / p95) | candidates s (median / p95) | selector s (median) | render s (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NAVSIM fixed [5,5,2,2] | 60 | 95.0 [86.3, 98.3] | 1.7 [0.3, 8.9] | 6.7 [2.6, 15.9] | 3.3 [0.9, 11.4] | 0.0 [0.0, 6.0] | 10.9 | 13.6 | 0.00 | 95.0 / 1.7 | 33/60 | 641/685 | 4.05 / 22.05 | 0.48 / 28.40 | 0.014 | 0.457 |
| SAC 4 weights + STOP bias (run 5) | 60 | 96.7 [88.6, 99.1] | 0.0 [0.0, 6.0] | 5.0 [1.7, 13.7] | 3.3 [0.9, 11.4] | 3.3 [0.9, 11.4] | 11.2 | 17.1 | 0.00 | 95.0 / 0.0 | 33/60 | 676/729 | 4.18 / 23.30 | 0.55 / 28.44 | 0.017 | 0.465 |
| run 5 + STOP-streak limit 3 (fix, tuned on these seeds) | 60 | 100.0 [94.0, 100.0] | 0.0 [0.0, 6.0] | 5.0 [1.7, 13.7] | 0.0 [0.0, 6.0] | 0.0 [0.0, 6.0] | 11.3 | 11.0 | 0.00 | 98.3 / 0.0 | 31/60 | 644/698 | 4.63 / 28.15 | 0.64 / 29.04 | 0.018 | 0.518 |
| STOP-gate MLP (limit 0.05) | 60 | 96.7 [88.6, 99.1] | 0.0 [0.0, 6.0] | 5.0 [1.7, 13.7] | 3.3 [0.9, 11.4] | 0.0 [0.0, 6.0] | 11.3 | 16.4 | 0.00 | 95.0 / 0.0 | 36/60 | 667/713 | 4.21 / 24.18 | 0.48 / 24.76 | 0.016 | 0.455 |

**physics_ax016**

| arm | n | goal | collision | stopped contact | timeout | chosen freeze | time to goal | STOP dec. % | wall contacts / ep | 2D same arm on these k: goal / collision | identical episodes | same pick per decision | decision cycle s (median / p95) | candidates s (median / p95) | selector s (median) | render s (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NAVSIM fixed [5,5,2,2] | 30 | 93.3 [78.7, 98.2] | 0.0 [0.0, 11.4] | 6.7 [1.8, 21.3] | 6.7 [1.8, 21.3] | 0.0 [0.0, 11.4] | 11.0 | 18.1 | 0.00 | 93.3 / 0.0 | 16/30 | 326/357 | 4.24 / 26.92 | 0.42 / 29.15 | 0.014 | 0.544 |
| SAC 4 weights + STOP bias (run 5) | 30 | 93.3 [78.7, 98.2] | 0.0 [0.0, 11.4] | 3.3 [0.6, 16.7] | 6.7 [1.8, 21.3] | 6.7 [1.8, 21.3] | 11.3 | 22.8 | 0.00 | 90.0 / 0.0 | 18/30 | 363/387 | 4.32 / 27.26 | 0.47 / 29.36 | 0.020 | 0.481 |

