Closed loop, 2D kinematic sim, 330 common scenes (seeds 910000+k), rear_axle_to_center_m 0.15. Rates in % with Wilson 95 % CI; time to goal = mean over goal episodes (bootstrap CI); freeze = outcome timeout and ego stopped (|v| < 0.05) > 50% of the episode; chosen freeze = freeze and >= 10 consecutive STOP decisions taken while a valid driving candidate existed; chosen STOP = STOP although a valid driving candidate existed.

| arm | n | goal | collision | stopped contact | timeout | freeze (all) | chosen freeze | time to goal (s) | STOP dec. % (chosen %) | longest chosen STOP streak (mean / p90 / max) | monitor brakes / ep |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NAVSIM fixed [5,5,2,2] | 330 | 96.4 [93.8, 97.9] | 2.4 [1.2, 4.7] | 3.9 [2.3, 6.6] | 1.2 [0.5, 3.1] | 1.2 [0.5, 3.1] | 0.0 [0.0, 1.2] | 10.8 [10.6, 11.0] | 8.5 (0.5) | 0.05 / 0 / 2 | 0.13 |
| CMA-ES v1 fixed | 330 | 93.9 [90.8, 96.0] | 2.4 [1.2, 4.7] | 3.3 [1.9, 5.9] | 3.6 [2.1, 6.2] | 3.6 [2.1, 6.2] | 0.0 [0.0, 1.2] | 11.4 [11.2, 11.6] | 17.3 (6.2) | 0.62 / 2 / 7 | 0.14 |
| SAC 4 weights (run 1) | 330 | 94.2 [91.2, 96.3] | 2.4 [1.2, 4.7] | 4.5 [2.8, 7.4] | 3.3 [1.9, 5.9] | 3.3 [1.9, 5.9] | 0.0 [0.0, 1.2] | 10.8 [10.7, 11.0] | 13.0 (0.9) | 0.09 / 0 / 3 | 0.14 |
| SAC 4 weights + STOP bias (run 5) | 330 | 93.6 [90.5, 95.8] | 0.9 [0.3, 2.6] | 2.4 [1.2, 4.7] | 5.5 [3.5, 8.5] | 5.5 [3.5, 8.5] | 3.3 [1.9, 5.9] | 11.2 [11.0, 11.4] | 20.7 (13.4) | 1.50 / 2 / 30 | 0.10 |
| run 5 + STOP-streak limit 3 (fix, tuned on these seeds) | 330 | 97.0 [94.5, 98.3] | 0.9 [0.3, 2.6] | 2.4 [1.2, 4.7] | 2.1 [1.0, 4.3] | 2.1 [1.0, 4.3] | 0.0 [0.0, 1.2] | 11.3 [11.1, 11.5] | 14.3 (6.1) | 0.57 / 2 / 3 | 0.10 |
| STOP-gate MLP (limit 0.05) | 330 | 96.4 [93.8, 97.9] | 0.9 [0.3, 2.6] | 2.7 [1.4, 5.1] | 2.7 [1.4, 5.1] | 2.7 [1.4, 5.1] | 1.2 [0.5, 3.1] | 11.2 [11.0, 11.4] | 15.6 (8.7) | 0.89 / 2 / 30 | 0.08 |
| planner E0 | 330 | 97.0 [94.5, 98.3] | 2.4 [1.2, 4.7] | 3.3 [1.9, 5.9] | 0.6 [0.2, 2.2] | 0.6 [0.2, 2.2] | 0.0 [0.0, 1.2] | 10.7 [10.6, 10.8] | 6.5 (0.0) | 0.00 / 0 / 0 | 0.14 |
| expert, TRUE futures (privileged) | 330 | 97.6 [95.3, 98.8] | 0.0 [0.0, 1.2] | 1.2 [0.5, 3.1] | 2.4 [1.2, 4.7] | 2.4 [1.2, 4.7] | 0.3 [0.1, 1.7] | 10.7 [10.6, 10.8] | 11.5 (3.1) | 0.30 / 1 / 23 | 0.05 |

Per level (goal / collision / chosen freeze %, n):

| arm | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| NAVSIM fixed [5,5,2,2] | 100 / 0 / 0 (n 28) | 99 / 0 / 0 (n 82) | 96 / 4 / 0 (n 138) | 93 / 4 / 0 (n 82) |
| CMA-ES v1 fixed | 100 / 0 / 0 (n 28) | 99 / 0 / 0 (n 82) | 93 / 4 / 0 (n 138) | 88 / 2 / 0 (n 82) |
| SAC 4 weights (run 1) | 100 / 0 / 0 (n 28) | 99 / 0 / 0 (n 82) | 94 / 3 / 0 (n 138) | 88 / 5 / 0 (n 82) |
| SAC 4 weights + STOP bias (run 5) | 100 / 0 / 0 (n 28) | 96 / 0 / 4 (n 82) | 96 / 0 / 1 (n 138) | 85 / 4 / 7 (n 82) |
| run 5 + STOP-streak limit 3 (fix, tuned on these seeds) | 100 / 0 / 0 (n 28) | 100 / 0 / 0 (n 82) | 97 / 0 / 0 (n 138) | 93 / 4 / 0 (n 82) |
| STOP-gate MLP (limit 0.05) | 100 / 0 / 0 (n 28) | 98 / 0 / 1 (n 82) | 97 / 1 / 1 (n 138) | 93 / 1 / 2 (n 82) |
| planner E0 | 100 / 0 / 0 (n 28) | 99 / 0 / 0 (n 82) | 97 / 3 / 0 (n 138) | 94 / 5 / 0 (n 82) |
| expert, TRUE futures (privileged) | 100 / 0 / 0 (n 28) | 99 / 0 / 0 (n 82) | 98 / 0 / 0 (n 138) | 95 / 0 / 1 (n 82) |

Paired vs NAVSIM on the same seeds (difference in % points, bootstrap 95 % CI; discordant episodes arm-only / NAVSIM-only; exact sign-test p):

| arm | collision | goal | freeze | chosen freeze | stopped contact |
|---|---|---|---|---|---|
| CMA-ES v1 fixed | +0.0 [-0.9, +0.9] (1/1, p 1.000) | -2.4 [-4.2, -0.9] (1/9, p 0.021) | +2.4 [+0.9, +4.2] (8/0, p 0.008) | +0.0 [+0.0, +0.0] (0/0, p 1.000) | -0.6 [-2.4, +1.2] (3/5, p 0.727) |
| SAC 4 weights (run 1) | +0.0 [-0.9, +0.9] (1/1, p 1.000) | -2.1 [-3.9, -0.6] (1/8, p 0.039) | +2.1 [+0.6, +3.9] (7/0, p 0.016) | +0.0 [+0.0, +0.0] (0/0, p 1.000) | +0.6 [-1.2, +2.1] (5/3, p 0.727) |
| SAC 4 weights + STOP bias (run 5) | -1.5 [-3.6, +0.3] (3/8, p 0.227) | -2.7 [-5.8, +0.3] (10/19, p 0.136) | +4.2 [+1.8, +7.0] (16/2, p 0.001) | +3.3 [+1.5, +5.5] (11/0, p 0.001) | -1.5 [-3.6, +0.3] (3/8, p 0.227) |
| run 5 + STOP-streak limit 3 (fix, tuned on these seeds) | -1.5 [-3.6, +0.3] (3/8, p 0.227) | +0.6 [-1.8, +3.3] (10/8, p 0.815) | +0.9 [-0.6, +2.4] (5/2, p 0.453) | +0.0 [+0.0, +0.0] (0/0, p 1.000) | -1.5 [-3.6, +0.3] (3/8, p 0.227) |
| STOP-gate MLP (limit 0.05) | -1.5 [-3.0, -0.3] (0/5, p 0.062) | +0.0 [-1.8, +1.8] (5/5, p 1.000) | +1.5 [+0.3, +3.0] (5/0, p 0.062) | +1.2 [+0.3, +2.4] (4/0, p 0.125) | -1.2 [-2.4, -0.3] (0/4, p 0.125) |
| planner E0 | +0.0 [-0.9, +0.9] (1/1, p 1.000) | +0.6 [-0.6, +1.8] (3/1, p 0.625) | -0.6 [-1.5, +0.0] (0/2, p 0.500) | +0.0 [+0.0, +0.0] (0/0, p 1.000) | -0.6 [-2.1, +0.9] (2/4, p 0.688) |
| expert, TRUE futures (privileged) | -2.4 [-4.2, -0.9] (0/8, p 0.008) | +1.2 [-1.2, +3.6] (9/5, p 0.424) | +1.2 [-0.6, +3.0] (6/2, p 0.289) | +0.3 [+0.0, +0.9] (1/0, p 1.000) | -2.7 [-4.5, -1.2] (0/9, p 0.004) |

Freezing detail (stopped share of the episode, histogram 0.0-0.1 ... 0.9-1.0; timeouts: mean stopped share and mean final distance to goal):

- NAVSIM fixed [5,5,2,2]: hist [283, 30, 9, 3, 1, 0, 0, 1, 3, 0]; timeouts 4 (stopped share 0.83, goal dist 4.74 m); longest chosen-STOP streak counts {0: 316, 1: 12, 2: 2}; streak overrides 0
- CMA-ES v1 fixed: hist [232, 51, 25, 7, 3, 0, 1, 2, 6, 3]; timeouts 12 (stopped share 0.84, goal dist 5.15 m); longest chosen-STOP streak counts {0: 214, 1: 69, 2: 23, 3: 12, 4: 9, 5: 1, 7: 2}; streak overrides 0
- SAC 4 weights (run 1): hist [268, 36, 12, 2, 1, 0, 1, 2, 7, 1]; timeouts 11 (stopped share 0.82, goal dist 4.74 m); longest chosen-STOP streak counts {0: 308, 1: 15, 2: 6, 3: 1}; streak overrides 0
- SAC 4 weights + STOP bias (run 5): hist [237, 42, 24, 6, 2, 1, 0, 2, 4, 12]; timeouts 18 (stopped share 0.93, goal dist 6.70 m); longest chosen-STOP streak counts {0: 211, 1: 79, 2: 11, 3: 12, 4: 3, 5: 1, 7: 1, 11: 1, 23: 1, 30: 10}; streak overrides 0
- run 5 + STOP-streak limit 3 (fix, tuned on these seeds): hist [237, 42, 34, 8, 2, 0, 0, 2, 4, 1]; timeouts 7 (stopped share 0.84, goal dist 5.00 m); longest chosen-STOP streak counts {0: 211, 1: 79, 2: 11, 3: 29}; streak overrides 18
- STOP-gate MLP (limit 0.05): hist [252, 30, 28, 6, 5, 0, 0, 1, 5, 3]; timeouts 9 (stopped share 0.87, goal dist 5.66 m); longest chosen-STOP streak counts {0: 221, 1: 69, 2: 13, 3: 13, 4: 3, 5: 3, 6: 1, 7: 1, 8: 1, 9: 1, 23: 2, 27: 1, 30: 1}; streak overrides 0
- planner E0: hist [289, 30, 7, 1, 1, 0, 0, 1, 1, 0]; timeouts 2 (stopped share 0.83, goal dist 4.35 m); longest chosen-STOP streak counts {0: 330}; streak overrides 0
- expert, TRUE futures (privileged): hist [279, 34, 9, 0, 0, 0, 0, 1, 4, 3]; timeouts 8 (stopped share 0.88, goal dist 5.50 m); longest chosen-STOP streak counts {0: 274, 1: 40, 2: 10, 3: 5, 23: 1}; streak overrides 0
