Closed loop, 2D kinematic sim, 492 common scenes (seeds 910000+k), rear_axle_to_center_m 0.15. Rates in % with Wilson 95 % CI; time to goal = mean over goal episodes (bootstrap CI); freeze = outcome timeout and ego stopped (|v| < 0.05) > 50% of the episode; chosen freeze = freeze and >= 10 consecutive STOP decisions taken while a valid driving candidate existed; chosen STOP = STOP although a valid driving candidate existed.

| arm | n | goal | collision | stopped contact | timeout | freeze (all) | chosen freeze | time to goal (s) | STOP dec. % (chosen %) | longest chosen STOP streak (mean / p90 / max) | monitor brakes / ep |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NAVSIM fixed [5,5,2,2] | 492 | 95.9 [93.8, 97.4] | 2.2 [1.3, 4.0] | 3.9 [2.5, 6.0] | 1.8 [1.0, 3.4] | 1.8 [1.0, 3.4] | 0.0 [0.0, 0.8] | 10.7 [10.6, 10.9] | 9.8 (0.4) | 0.04 / 0 / 2 | 0.12 |
| SAC 4 weights + STOP bias (run 5) | 492 | 94.1 [91.7, 95.9] | 0.8 [0.3, 2.1] | 2.2 [1.3, 4.0] | 5.1 [3.5, 7.4] | 5.1 [3.5, 7.4] | 2.6 [1.6, 4.5] | 11.1 [11.0, 11.3] | 19.6 (11.8) | 1.28 / 2 / 30 | 0.10 |
| run 5 + STOP-streak limit 3 (fix, tuned on these seeds) | 492 | 96.7 [94.8, 98.0] | 0.8 [0.3, 2.1] | 2.2 [1.3, 4.0] | 2.4 [1.4, 4.2] | 2.4 [1.4, 4.2] | 0.0 [0.0, 0.8] | 11.2 [11.0, 11.3] | 14.5 (5.8) | 0.53 / 2 / 3 | 0.10 |
| STOP-gate MLP (limit 0.05) | 492 | 96.1 [94.0, 97.5] | 0.8 [0.3, 2.1] | 3.0 [1.9, 5.0] | 3.0 [1.9, 5.0] | 3.0 [1.9, 5.0] | 1.2 [0.6, 2.6] | 11.1 [10.9, 11.2] | 15.6 (8.0) | 0.81 / 2 / 30 | 0.08 |

Per level (goal / collision / chosen freeze %, n):

| arm | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| NAVSIM fixed [5,5,2,2] | 100 / 0 / 0 (n 41) | 98 / 0 / 0 (n 123) | 96 / 3 / 0 (n 205) | 93 / 3 / 0 (n 123) |
| SAC 4 weights + STOP bias (run 5) | 100 / 0 / 0 (n 41) | 97 / 0 / 3 (n 123) | 95 / 0 / 1 (n 205) | 88 / 3 / 5 (n 123) |
| run 5 + STOP-streak limit 3 (fix, tuned on these seeds) | 100 / 0 / 0 (n 41) | 100 / 0 / 0 (n 123) | 97 / 0 / 0 (n 205) | 93 / 3 / 0 (n 123) |
| STOP-gate MLP (limit 0.05) | 100 / 0 / 0 (n 41) | 98 / 0 / 1 (n 123) | 96 / 1 / 1 (n 205) | 93 / 1 / 2 (n 123) |

Paired vs NAVSIM on the same seeds (difference in % points, bootstrap 95 % CI; discordant episodes arm-only / NAVSIM-only; exact sign-test p):

| arm | collision | goal | freeze | chosen freeze | stopped contact |
|---|---|---|---|---|---|
| SAC 4 weights + STOP bias (run 5) | -1.4 [-3.0, +0.0] (4/11, p 0.118) | -1.8 [-4.3, +0.6] (15/24, p 0.200) | +3.3 [+1.2, +5.1] (20/4, p 0.002) | +2.6 [+1.2, +4.1] (13/0, p 0.000) | -1.6 [-3.3, -0.2] (3/11, p 0.057) |
| run 5 + STOP-streak limit 3 (fix, tuned on these seeds) | -1.4 [-3.0, +0.0] (4/11, p 0.118) | +0.8 [-1.2, +2.8] (16/12, p 0.572) | +0.6 [-0.8, +2.0] (8/5, p 0.581) | +0.0 [+0.0, +0.0] (0/0, p 1.000) | -1.6 [-3.3, -0.2] (3/11, p 0.057) |
| STOP-gate MLP (limit 0.05) | -1.4 [-2.6, -0.4] (0/7, p 0.016) | +0.2 [-1.4, +1.8] (8/7, p 1.000) | +1.2 [+0.0, +2.6] (8/2, p 0.109) | +1.2 [+0.4, +2.2] (6/0, p 0.031) | -0.8 [-1.8, -0.2] (0/4, p 0.125) |

Freezing detail (stopped share of the episode, histogram 0.0-0.1 ... 0.9-1.0; timeouts: mean stopped share and mean final distance to goal):

- NAVSIM fixed [5,5,2,2]: hist [423, 40, 14, 4, 2, 0, 0, 1, 7, 1]; timeouts 9 (stopped share 0.85, goal dist 5.14 m); longest chosen-STOP streak counts {0: 474, 1: 16, 2: 2}; streak overrides 0
- SAC 4 weights + STOP bias (run 5): hist [358, 63, 35, 7, 2, 2, 0, 4, 7, 14]; timeouts 25 (stopped share 0.91, goal dist 6.42 m); longest chosen-STOP streak counts {0: 323, 1: 114, 2: 18, 3: 17, 4: 3, 5: 1, 7: 1, 10: 1, 11: 1, 23: 1, 30: 12}; streak overrides 0
- run 5 + STOP-streak limit 3 (fix, tuned on these seeds): hist [358, 63, 46, 11, 2, 0, 0, 4, 7, 1]; timeouts 12 (stopped share 0.82, goal dist 4.92 m); longest chosen-STOP streak counts {0: 323, 1: 114, 2: 18, 3: 37}; streak overrides 22
- STOP-gate MLP (limit 0.05): hist [380, 46, 37, 8, 6, 0, 0, 2, 8, 5]; timeouts 15 (stopped share 0.87, goal dist 5.72 m); longest chosen-STOP streak counts {0: 341, 1: 101, 2: 18, 3: 15, 4: 4, 5: 3, 6: 1, 7: 1, 8: 1, 9: 1, 22: 1, 23: 2, 27: 1, 30: 2}; streak overrides 0
