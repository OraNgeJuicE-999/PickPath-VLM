# Candidate-generation methods

44 decision points (24 scenes, levels 0-3, seeds 700000+), regenerate with `PYTHONPATH=. python3 scripts/compare_candidate_methods.py`

| method | options | choice | gt_safe | best_sep (m) | detour | time (s) |
|---|---|---|---|---|---|---|
| full_gap | 1.30 | 0.39 | 0.82 | 0.59 | 1.06 | 2.84 |
| fixed_width_1m | 1.14 | 0.25 | 0.82 | 0.59 | 1.03 | 2.28 |
| full_gap+wide | 1.48 | 0.43 | 0.82 | 0.63 | 1.07 | 3.10 |

- **options**: driving options per decision (STOP not counted); **choice**: share with >= 2
- **gt_safe**: share where at least one driving option is collision-free under the TRUE future
- **best_sep**: best option's smallest true gap to an actor; **detour**: longest / normal length

![methods](compare_methods.png)
