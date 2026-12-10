Isaac closed loop vs 2D (same arm, same seeds k). Rates % with Wilson 95 % CI.

**physics_ax015**

| arm | n | goal | collision | stopped contact | timeout | chosen freeze | time to goal | STOP dec. % | wall contacts / ep | 2D same arm on these k: goal / collision | identical episodes | same pick per decision | decision cycle s (median / p95) | candidates s (median / p95) | selector s (median) | render s (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NAVSIM fixed [5,5,2,2] | 25 | 92.0 [75.0, 97.8] | 4.0 [0.7, 19.5] | 8.0 [2.2, 25.0] | 4.0 [0.7, 19.5] | 0.0 [0.0, 13.3] | 11.0 | 15.7 | 19.56 | 100.0 / 0.0 | 10/25 | 263/274 | 2.11 / 12.97 | 0.19 / 14.96 | 0.008 | 0.246 |
| run 5 + STOP-streak limit 3 (fix, tuned on these seeds) | 25 | 92.0 [75.0, 97.8] | 4.0 [0.7, 19.5] | 4.0 [0.7, 19.5] | 4.0 [0.7, 19.5] | 0.0 [0.0, 13.3] | 11.2 | 18.4 | 0.00 | 96.0 / 4.0 | 11/25 | 262/285 | 2.12 / 11.05 | 0.19 / 15.35 | 0.008 | 0.243 |

