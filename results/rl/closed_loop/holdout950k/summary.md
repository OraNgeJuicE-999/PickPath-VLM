Closed loop, 2D kinematic sim, 200 common scenes (seeds 950000+k), rear_axle_to_center_m 0.15. Rates in % with Wilson 95 % CI; time to goal = mean over goal episodes (bootstrap CI); freeze = outcome timeout and ego stopped (|v| < 0.05) > 50% of the episode; chosen freeze = freeze and >= 10 consecutive STOP decisions taken while a valid driving candidate existed; chosen STOP = STOP although a valid driving candidate existed.

| arm | n | goal | collision | stopped contact | timeout | freeze (all) | chosen freeze | time to goal (s) | STOP dec. % (chosen %) | longest chosen STOP streak (mean / p90 / max) | monitor brakes / ep |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NAVSIM fixed [5,5,2,2] | 200 | 97.5 [94.3, 98.9] | 1.0 [0.3, 3.6] | 5.0 [2.7, 9.0] | 1.5 [0.5, 4.3] | 1.5 [0.5, 4.3] | 0.0 [0.0, 1.9] | 10.8 [10.7, 11.0] | 9.3 (0.6) | 0.06 / 0 / 2 | 0.14 |
| SAC 4 weights + STOP bias (run 5) | 200 | 90.5 [85.6, 93.8] | 3.0 [1.4, 6.4] | 2.5 [1.1, 5.7] | 6.5 [3.8, 10.8] | 6.5 [3.8, 10.8] | 4.0 [2.0, 7.7] | 11.4 [11.1, 11.7] | 24.1 (16.9) | 1.81 / 3 / 30 | 0.10 |
| run 5 + STOP-streak limit 3 (fix, tuned on these seeds) | 200 | 94.5 [90.4, 96.9] | 3.0 [1.4, 6.4] | 2.5 [1.1, 5.7] | 2.5 [1.1, 5.7] | 2.5 [1.1, 5.7] | 0.0 [0.0, 1.9] | 11.5 [11.3, 11.8] | 17.2 (8.6) | 0.76 / 3 / 3 | 0.10 |
| STOP-gate MLP (limit 0.05) | 200 | 94.0 [89.8, 96.5] | 1.5 [0.5, 4.3] | 3.5 [1.7, 7.0] | 4.5 [2.4, 8.3] | 4.5 [2.4, 8.3] | 3.0 [1.4, 6.4] | 11.4 [11.1, 11.7] | 20.4 (14.1) | 1.53 / 3 / 30 | 0.09 |

Per level (goal / collision / chosen freeze %, n):

| arm | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| NAVSIM fixed [5,5,2,2] | 100 / 0 / 0 (n 17) | 98 / 0 / 0 (n 50) | 98 / 1 / 0 (n 83) | 96 / 2 / 0 (n 50) |
| SAC 4 weights + STOP bias (run 5) | 100 / 0 / 0 (n 17) | 88 / 0 / 8 (n 50) | 90 / 6 / 2 (n 83) | 90 / 2 / 4 (n 50) |
| run 5 + STOP-streak limit 3 (fix, tuned on these seeds) | 100 / 0 / 0 (n 17) | 96 / 0 / 0 (n 50) | 93 / 6 / 0 (n 83) | 94 / 2 / 0 (n 50) |
| STOP-gate MLP (limit 0.05) | 100 / 0 / 0 (n 17) | 92 / 0 / 6 (n 50) | 95 / 4 / 1 (n 83) | 92 / 0 / 4 (n 50) |

Paired vs NAVSIM on the same seeds (difference in % points, bootstrap 95 % CI; discordant episodes arm-only / NAVSIM-only; exact sign-test p):

| arm | collision | goal | freeze | chosen freeze | stopped contact |
|---|---|---|---|---|---|
| SAC 4 weights + STOP bias (run 5) | +2.0 [-0.5, +5.0] (6/2, p 0.289) | -7.0 [-11.5, -2.5] (4/18, p 0.004) | +5.0 [+1.5, +9.0] (12/2, p 0.013) | +4.0 [+1.5, +7.0] (8/0, p 0.008) | -2.5 [-5.5, +0.0] (2/7, p 0.180) |
| run 5 + STOP-streak limit 3 (fix, tuned on these seeds) | +2.0 [-0.5, +5.0] (6/2, p 0.289) | -3.0 [-6.5, +0.5] (4/10, p 0.180) | +1.0 [-1.5, +3.5] (4/2, p 0.688) | +0.0 [+0.0, +0.0] (0/0, p 1.000) | -2.5 [-5.5, +0.0] (2/7, p 0.180) |
| STOP-gate MLP (limit 0.05) | +0.5 [-1.5, +2.5] (3/2, p 1.000) | -3.5 [-7.5, +0.0] (4/11, p 0.118) | +3.0 [+0.0, +6.5] (8/2, p 0.109) | +3.0 [+1.0, +5.5] (6/0, p 0.031) | -1.5 [-4.5, +1.0] (2/5, p 0.453) |

Freezing detail (stopped share of the episode, histogram 0.0-0.1 ... 0.9-1.0; timeouts: mean stopped share and mean final distance to goal):

- NAVSIM fixed [5,5,2,2]: hist [160, 27, 9, 1, 0, 0, 0, 0, 3, 0]; timeouts 3 (stopped share 0.84, goal dist 4.52 m); longest chosen-STOP streak counts {0: 189, 1: 10, 2: 1}; streak overrides 0
- SAC 4 weights + STOP bias (run 5): hist [124, 38, 16, 7, 0, 2, 0, 3, 2, 8]; timeouts 13 (stopped share 0.91, goal dist 6.60 m); longest chosen-STOP streak counts {0: 115, 1: 45, 2: 13, 3: 12, 4: 2, 5: 2, 6: 1, 7: 1, 10: 1, 17: 1, 22: 1, 26: 1, 30: 5}; streak overrides 0
- run 5 + STOP-streak limit 3 (fix, tuned on these seeds): hist [124, 38, 20, 11, 2, 0, 0, 3, 1, 1]; timeouts 5 (stopped share 0.80, goal dist 4.57 m); longest chosen-STOP streak counts {0: 115, 1: 45, 2: 13, 3: 27}; streak overrides 19
- STOP-gate MLP (limit 0.05): hist [134, 30, 19, 3, 3, 2, 0, 1, 1, 7]; timeouts 9 (stopped share 0.92, goal dist 6.55 m); longest chosen-STOP streak counts {0: 124, 1: 43, 2: 11, 3: 9, 4: 2, 5: 1, 7: 1, 8: 1, 9: 2, 24: 1, 27: 2, 30: 3}; streak overrides 0
