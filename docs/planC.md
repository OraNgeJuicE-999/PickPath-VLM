# Plan C: Papers, Rationale and Milestones

Short record of **which papers this project builds on, what we take from each, why**, and the
milestones with their current status. The full architecture lives in `docs/PLAN.md`.

Last updated: 2026-12-04 (4.7 RL steps 2-6 written; baseline results; weight-oracle ceiling)

---

## 1. The project in one paragraph

A classical planner (Hybrid Space-Time A\*) proposes a few **different, feasible** trajectories
for the ego car (Leatherback) in Isaac Sim, for example pass left, pass right, yield, or STOP.
A vision-language model (Qwen2.5-VL-7B, later fine-tuned with LoRA) looks at the scene and the
drawn candidates and **picks one by ID**. A geometric validator re-checks the choice, and pure
pursuit drives it. The VLM selects. It never generates steering commands.

```
Isaac Sim -> occupancy grid -> Hybrid ST-A* -> K candidates + STOP -> validator
          -> VLM picks an ID -> validator re-check -> pure pursuit -> car
```

---

## 2. Papers we use, and why

| Paper | What we take from it | Why we need it | Where it lives in the code |
|---|---|---|---|
| **DEFT-RLVR** (arXiv 2608.01755) | Select among **explicit candidate trajectories** (a multiple-choice question), so the answer is **exactly verifiable**. | Asking a VLM to output raw controls is unreliable and hard to check. Picking one option from a small set keeps the VLM's job tractable, and every choice can be scored. **Our own addition:** DEFT builds options from a k-means codebook of logged human trajectories (correct answer + "hard negative" decoys, never collision-checked). We instead make every option a **real, feasible path from our planner**, because the car has to drive whatever is picked. | `planning/hybrid_st_astar/`, `planning/candidate_generator.py`, `planning/validator.py`, `planning/scorer.py` |
| **NaVILA** | **Navigation-specific supervised fine-tuning** of a pretrained VLM. | A general VLM has no notion of our candidates, car limits or traffic situations. Fine-tuning on navigation decisions is how it learns to choose well. We measure zero-shot first, so we can tell how much fine-tuning adds. | `vlm/backbone/`, `vlm/dataset.py`, `vlm/train_lora.py` |
| **DPed-VLN** | **Expert demonstrations generated in simulation**. | We need thousands of labelled decisions, and labelling them by hand is not feasible. Isaac Sim randomises scenes, and an expert scorer that can see the true future labels the best candidate automatically. | `sim/scene_generator.py`, `data/collect.py`, `data/label.py`, `data/split.py` |

### What we deliberately do NOT take (version 1)
- **No reinforcement learning.** Training is supervised (SFT/LoRA) only.
- **No end-to-end trajectory generation by the VLM.** The planner makes the paths; the VLM only chooses.

### Scope note
The original plan (pasted 2026-11-11) said "static obstacles only, no motion prediction" for
version 1. `docs/PLAN.md` adds a **time dimension** (space-time A\*, a WAIT move, moving actors with
constant-velocity prediction), so candidates can differ by **timing** (go first or yield) as well as
by **side**. The build order keeps the original static scope as the first milestone (M1), with time
added in M2.

---

## 3. Rules that keep the experiments honest

1. **Same candidates for every selector.** The planner's own choice, the geometric scorer, the zero-shot VLM, the fine-tuned VLM and the MLP all choose from the same candidates and pass through the same validator. Otherwise we cannot tell better *selection* from better *generation*.
2. **No privileged information in model inputs.** Only the expert scorer (labels) may use ground-truth future actor motion. The planner, the predictor and the VLM prompt use observable history only.
3. **STOP is always a candidate**, so the VLM is never forced to pick between unsafe options.
4. **Avoid shortcuts.** Randomise candidate order, colours and IDs, so "A is usually right" or "green is usually right" can't be learned.
5. **Split by scene configuration**, freeze the test split early, and report hard and easy subsets separately (lessons from jetracer_nav v1-v23).

---

## 4. Milestones

| M | Build | Done when | Status |
|---|---|---|---|
| **M0** | `common/types.py`, `common/vehicle.py`, `configs/vehicle.yaml` | constant-steer arc matches turning radius L/tan(delta_max) ~ 0.96 m | ✅ done 2026-11-11 |
| **M1** | Hybrid A\* without time: `state`, `motion_primitives`, `collision` (static), `heuristics`, `search` | reaches the goal, never leaves free space, respects the turning limit (`tests/test_hybrid_st_astar.py::static_*`) | ✅ done 2026-11-18: 7 tests pass (`pytest tests/test_hybrid_st_astar.py`); see 4.1 for deferred items |
| **M2** | add time: `prediction.py`, `DynamicChecker` in the search, WAIT, `max_waits` | yields to a crossing actor; passes an oncoming one on the free side (`dynamic_*` tests) | ✅ done 2026-11-19: car waits for a crossing pedestrian and passes an oncoming car on the free side; 10 tests pass. `use_time: true`, horizon 15 s |
| **M3** | `candidate_generator.py` (side and timing variants + STOP), `validator.py` | block-in-centre scene gives distinct left / right / STOP; never returns a colliding candidate | ✅ done 2026-11-26: generator + validator, 26 candidate tests pass (`tests/test_candidates.py`, pictures in `results/tests/summary.md`). Ablation pieces (fixed-width walls, comparison) and timing variants deferred, see 4.3 |
| **M3b** | `data/collect.py`, `label.py`, `split.py`, `planning/scorer.py` | zero leakage across splits; label histogram printed; near-tie margin applied | 🔨 plumbing done 2026-11-27 (see 4.4); `scorer.py` (user) left |
| **M4** | VLM backbone + selector, zero-shot (`vlm/rendering.py`, `prompts.py`, `parse_output.py`, `selector.py`) | reproducible accuracy, invalid-output rate and latency on a frozen test split | ⏳ |
| **M5** | `vlm/dataset.py` (answer-only loss, custom collator) + `train_lora.py` | beats zero-shot on the **hard** subset, not just overall | ⏳ |
| **M6** | closed loop in Isaac Sim (`control/`, `eval/closed_loop.py`) | success / collision / path-ratio over fixed seeds per difficulty level | ⏳ |
| **M7** | experiments E0-E5 (`eval/`) | every arm uses the same candidates and validator | ⏳ |

### 4.1 M1 progress (as of 2026-11-16)

| File | Status |
|---|---|
| `state.py` (`Node`, `Discretization`, `node_key`) | ✅ |
| `motion_primitives.py` (`build_primitives`, `apply`, `transition_cost`) | ✅ |
| `collision.py` (`StaticChecker`; `DynamicChecker` ready for M2) | ✅ |
| `heuristics.py` (Dijkstra lookup, Dubins, `make_heuristic`) | ✅ except rotated grids (`origin_yaw`) |
| `search.py` | ✅ static search runs (2026-11-18): wall map goals (3,1), (7,1) over the wall, (1,3) all succeed; start-in-wall -> `start_in_collision`. Deferred: DynamicChecker/`max_waits` (M2), analytic shot, smoothing |

Done: `scripts/plot_plan.py` draws a plan; `tests/test_hybrid_st_astar.py` has 7 passing tests (static + WAIT + time-monotonic), 2 dynamic tests skipped until M2. M2 done 2026-11-19 (prediction.py, DynamicChecker in plan(), max_waits, 3 dynamic tests + time-coloured pictures). Deferred: early give-up when the goal is beyond the horizon; last-N velocity window. Next: M3 (user builds it); first M3 need: the `constraints` hook in `plan()` is still unimplemented.

### 4.2 Open items
- `holonomic_with_obstacles` ignores `grid.origin_yaw` (fix before using car-frame local grids).
- `"scipy"` missing from `pyproject.toml` dependencies (also needed for `ndimage.label` in M3 step 4).
- `rear_axle_to_center_m: 0.15` in `vehicle.yaml` is an estimate; verify in Isaac.
- Optional: `tests/test_vehicle.py`.
- Planner: no early give-up when the goal is beyond the horizon; `history_n` velocity window unused; analytic shot and smoothing not done; `search.horizon_s: 15` is for the test maps (lower to ~5-8 s for real driving).
- `make_stop_candidate` with negative speed (reversing) returns a single point.

### 4.3 M3 progress and design (as of 2026-11-24)

**Why candidates need a generator.** A\* returns only its single cheapest path. The VLM needs a
few *genuinely different* options, so we re-run the same planner with **fake walls**: cells marked
occupied in a *copy* of the map, for one `plan()` call only, which force it around the other side
of an obstacle. The VLM never sees the fake walls; each candidate is still a real planner path and
is re-checked on the real map by the validator. The same generator runs during data collection
(the expert picks) and at run time (the VLM picks), and it re-runs every decision cycle.

**Chosen design (v1, "full-gap walls").**
1. Plan normally -> path #1.
2. Find the 1-2 **decision obstacles** path #1 passes close to (static wall groups, or an actor at its
   predicted position when the car passes it).
3. For each, find which side path #1 used, and wall off **the whole gap** on that side: a strip about
   0.1-0.2 m thick, perpendicular to the path, from the obstacle out to the next real wall or the map
   edge. Never paint near the car or the goal.
4. Re-plan once per wall (all walls are based on path #1, not chained) -> one path per real decision.
5. Add STOP. Drop a path only if it has the **same side label** as a kept one (left/right per decision
   obstacle, a simple homotopy label) **and** is closer than `min_path_gap` (1.0 m) to it; same side but
   far apart is kept as a real "wide berth" option. Then `deduplicate` by average distance as a safety net.
6. Up to `max_candidates: 4` driving paths + STOP; never pad with near-copies (the count varies by scene).

| Step | Function | Status |
|---|---|---|
| 1 | `make_stop_candidate` (brake in a straight line at `max_decel`) | ✅ 2026-11-24 |
| 2 | `deduplicate` + `path_gap` (both-direction average nearest-point distance, like DEFT's similarity) | ✅ 2026-11-24 |
| 3 | `plan()` accepts `constraints["forbidden_cells"]` (bool mask, OR-ed into a copy of the grid) | ✅ 2026-11-25 |
| 4 | full-gap walls + side labels: `find_obstacles`, `closest_approach`, `near_static_obstacles`, `near_actors`, `side_of`, `side_label`, `paint_gap_wall` (logic lives in `generate_candidates`; `enumerate_constraint_sets` stub unused) | ✅ 2026-11-26 |
| 5 | `generate_candidates` (user-written): box -> above/below/STOP, oncoming -> both sides/STOP, crossing -> normal/STOP (timing), two boxes -> 3 routes/STOP. `candidates.method` setting not added yet | ✅ 2026-11-26 |
| 6 | second method: fixed-width walls (for the ablation in 5.1) | ⏳ |
| 7 | comparison script: table + side-by-side pictures | ⏳ |
| 8 | `validator.py` (written by Claude on request; wired into `generate_candidates`), `tests/test_candidates.py`, pictures in the test report | ✅ 2026-11-26 |

**Validator notes.** Checks in order: discontinuity, dynamics (speed only), curvature, static
collision, actor collision, clearance (off by default), no_progress (not for STOP). Returns a copy
with `valid`, `reject_reason` and `metrics` (length, duration, max curvature, wait time, min static
clearance, min actor separation, goal progress). Not checked yet: acceleration (the planner changes
speed instantly, so an accel check would reject every planned path) and steering rate. STOP is
validated and flagged but always offered; in the "path #1 failed" early return it is not validated.

**Deferred candidate types.**
- **Timing** variants (go first vs wait and go behind): walls can't express these.
- **Wide berth** variants (same side, extra clearance, e.g. a fake ring that makes the obstacle
  ~0.5 m bigger). Only useful together with a **clearance reward in the expert scorer**, otherwise the
  expert never labels "wide" as best and the VLM never learns it.
- Timing of a full decision cycle (~3 planner calls; one call took 0.06-0.85 s on the test scenes).
- For M3b (from DEFT): shuffle option labels; consider a two-turn prompt (decide a high-level
  maneuver first, then see the candidates), which DEFT shows reduces anchoring on the shown paths.

### 4.4 M3b progress (as of 2026-11-27)

Chosen 2026-11-27: collect from a **pure-Python 2D simulator first**; Isaac plugs in later behind
the same interface (`sim/isaac_bridge.py` still a stub). The VLM will see a BEV rendered from the
stored geometry (PLAN.md "render BEV"), so no camera images are needed for v0.

| File | What | Status |
|---|---|---|
| `sim/scene_generator.py` | levels 0-3: boxes; + constant-velocity actor; + actors that change motion (pedestrian stop_midway / turn_back, car brake / swerve); + up to 2 actors. `scene_hash`, `scene_fingerprints` | ✅ Claude |
| `sim/kinematic_sim.py` | actors follow ground-truth scripts, ego follows the chosen candidate exactly; `observe()` -> (Observation, privileged true futures). Contact while the ego is stopped doesn't count as its collision (scripted actors don't react) | ✅ Claude |
| `data/records.py` | on-disk format: `records.jsonl` (model-visible), `privileged.jsonl` (true futures), `labels.jsonl`, `scenes/`, `grids/`, `splits/` | ✅ Claude |
| `data/collect.py` | decision every 1 s; records all "hard" decisions (>= 2 options or an actor within 1 m), 30 % of easy ones; drives `mixed` policy (planner, 20 % random) | ✅ Claude |
| `data/label.py` | applies `scorer.expert_label` to every record; re-runnable; checks returned uids | ✅ Claude (needs the scorer) |
| `data/split.py` | split by scene hash, deterministic, frozen `final_test`, leakage check on scene hash + randomized-parameter tuples, label histogram | ✅ Claude |
| `planning/scorer.py` | `expert_label` (true future, near-tie margin) + `geometric_score` (E1 baseline); weights in `planner.yaml` `scorer:` (see 4.6) | ✅ user (stretch, actor check) + Claude (cost, core, labels); `tests/test_scorer.py` 12 tests |
| `tests/test_data_pipeline.py` | 16 tests (dummy scorer); sabotage-checked: leaking 1 s of future fails 2 tests | ✅ |

Trial run (16 scenes): 92 records, 15 reached the goal, 1 collision; ~13 s per scene on average
(level 3 up to ~50 s). The default config (600 scenes) takes a few hours; run several processes
with different `--base-seed` / `--out`.

Evaluation plumbing (Claude, 2026-11-27): `eval/metrics.py` (exact / acceptable / invalid /
effective-after-STOP-fallback / collision-pick / stop rate / latency, each for all, hard, easy;
closed-loop aggregates) and `eval/offline_eval.py` (selectors planner=E0, stop, random, geometric,
vlm; writes `results/eval/<name>_<split>.jsonl` + metrics). 9 tests in `tests/test_eval.py`.
Metrics are measurement only; the training loss lives in the backbone's `build_inputs` (user).

Deferred: Isaac backend; driving candidates have `kind = OTHER` (could map side labels to
PASS_LEFT / PASS_RIGHT); `policy: expert` needs the scorer; actors don't react to the ego; the
static grid is ground truth (not from lidar).

### 4.5 Infrastructure written by Claude (2026-11-27)

Ownership agreed 2026-11-27: the USER writes the scorer, backbone / LoRA / dataset / training /
loss, prompts, rendering, and the scene-generation LOGIC (actor behaviours, conflict-targeted
spawning, levels, `should_record` / `choose_drive`). Claude writes plumbing:

| File | What | Tested |
|---|---|---|
| `vlm/parse_output.py` | ID from model text: JSON, bare ID, cue word, single whole-word ID; never raises | ✅ |
| `vlm/selector.py` | `VLMSelector` (glue to the user's renderer / prompts / backbone; generate or score_options; invalid / timeout -> None) and `GeometricSelector` (E1, wraps `geometric_score`) | ✅ with fakes |
| `tests/test_vlm_pipeline.py` | parser, selector glue, split overlap; prompt / ID / loss-mask / collator tests skip until the user's code exists | ✅ |
| `control/path_tracker.py` | timed pure pursuit (jetracer_nav formula), WAIT-aware, accel-limited | ✅ |
| `control/safety_monitor.py` | 1 s look-ahead re-check at the actual pose; brake on wall / actor | ✅ |
| `sim/kinematic_sim.py` | + `apply_control(steer, speed)` (bicycle model) for closed loop | ✅ |
| `eval/closed_loop.py` | M6 episodes: slow decide loop + fast track / monitor loop; seeds 900000+ (never training seeds). Planner E0: 12/12 goal on a trial | ✅ |
| `planning/local_grid.py` | lidar points -> world-aligned grid (ported, z-band filter) | ✅ |
| `candidate_generator`: `method` (full_gap / fixed_width), `wide_berth` + `paint_ring` | ablation options | ✅ |
| `scripts/compare_candidate_methods.py` | ablation table + picture (`results/candidates/compare_methods.md`) | run on 24 scenes |
| `hybrid_st_astar/analytic_expansion.py` | timed Dubins shot to the goal, wired into `plan()`; **off** (`analytic_shot_every: 0`): greedy shots change path #1 and the candidates | ✅ |
| `hybrid_st_astar/smoothing.py` | `smooth` (falls back to the original if unsafe) and `assign_speed_profile` (stops at the end); not wired in | ✅ |
| `sim/isaac_bridge.py` | KinematicSim + USD scene + onboard camera frames; `collect: sim: isaac` | ❌ NOT live-tested (Isaac wasn't running) |

First ablation result (44 decision points): full_gap 1.30 options / 39 % with a choice; fixed_width
1.14 / 25 % (the planner sneaks around short walls); full_gap+wide 1.48 / 43 % (wide-berth needs
`min_path_gap` ~0.3, the default 1.0 drops it). gt_safe 0.82 for all. Mean generate time 2.3-3.1 s.

### 4.6 Scorer cost and weight tuning (planned 2026-11-27)

`planning/scorer.py` (user) gives every candidate one cost, lower = better. Every option is first
**stretched to a common end time** (the latest candidate end, car parked at its last pose), so a short
option like STOP is checked over the same window as a long detour (the "horizon bug"). Collisions
count only **while the ego moves** (same rule as the simulator).

| Term | Formula | Default (`cfg.get`) |
|---|---|---|
| crash | `+ w_collision` if a moving overlap with an actor | 1000 (fixed, never tuned) |
| too close | `+ w_close * (safe_sep_m - min_sep)` when `min_sep < safe_sep_m` | 10, 0.5 m |
| time | `+ w_time * duration_s` (original, un-stretched points) | 1 per s |
| progress | `+ w_progress * distance from the path's end to the goal` | 3 per m |

The defaults are hand-picked. Weights live in a `scorer:` section of `configs/planner.yaml`
(`data/label.py` passes it in as `cfg`), so they can be changed without touching the code.

**Tuning plan: black-box search on a closed-loop driving reward (option 2 of 3).** Considered:
(1) inverse RL from human picks: no demonstrations exist, skipped; (2) black-box search: chosen;
(3) RL on the VLM itself (DEFT-RLVR style): later, in M6+, where this cost becomes the reward.
Full RL (PPO) is overkill for 4 numbers; a derivative-free optimiser needs only one reward per try.

1. **Parameters:** `w_close`, `safe_sep_m`, `w_progress` (searched in log space). `w_time` stays 1:
   only ratios between weights change which option wins, so fixing one weight loses nothing and
   removes a dimension. `w_collision` stays 1000 (a hard rule, not a trade-off).
2. **One trial:** write the weights into the scorer cfg, run closed-loop episodes
   (`eval/closed_loop.py`) where the car always drives the scorer's best candidate:
   the **expert** (true futures) for tuning the label weights.
3. **Reward per trial:** `goal_rate - 5 * collision_rate - 0.5 * contact_while_stopped_rate
   - 0.2 * mean_time / episode_s`. The stopped-contact term stops the weights from "winning" by
   parking in an actor's way (those contacts don't count as ego collisions).
4. **Optimiser:** CMA-ES (`cma` package) or Optuna TPE; ~100 trials. Not installed yet.
5. **Seeds:** a separate tuning range **800000+**, never the data seeds (1000+) or the closed-loop
   evaluation seeds (900000+), so the weights can't overfit the test scenes.
6. **Cost:** ~13 s per scene; 40 scenes (level mix as `data.yaml`) x 100 trials ~ 14 h on one
   process; run trials in parallel processes, or tune on 20 scenes and confirm the best 5 weight
   sets on 100.
7. **Output:** the best weights go into `planner.yaml` `scorer:`, plus a log of every trial
   (`results/tuning/scorer_weights.jsonl`) and a reward-vs-trial plot. Then re-run `label.py`
   (labels are re-made from the stored records, no re-collection needed).

**Fairness for E1.** `geometric_score` uses the same cost. If the expert's weights are tuned, E1 uses
the same tuned weights (or gets its own search with the same budget, using predicted futures);
report which.

Status: planned; `scorer.py` done 2026-11-27 (trial set: 92 labels, 16 hard, best = STOP 8x, 17 near-ties). Script: `scripts/tune_scorer_weights.py`
(not written yet).

### 4.7 Adopted method: NAVSIM/PDM score + adaptive weights (SFW-SAC) + ranking labels (HiPro-AD) (planned 2026-11-30)

Three papers, one per gap in the pipeline. Facts below were checked against the papers (and the NAVSIM
code) on 2026-11-30; things a paper does NOT state are marked.

| Paper | What we take | Checked facts that matter for us |
|---|---|---|
| **NAVSIM** (Dauner et al., NeurIPS 2024, arXiv 2406.15349) + its code | how to score one candidate: `S = NC x DAC x (5 EP + 5 TTC + 2 C) / 12` | the **code** differs from the paper: EP = progress / max progress over the *current candidates* (masked by the gates), and EP = 1 for all if that max < 5 m; TTC is **binary**: at each step, project the ego 1 s ahead at constant speed, 0 if it would hit something in front, ego skipped when stopped (< 5e-3 m/s); NC: at-fault only (rear hits ignored), 0 for agents, 0.5 for static objects; comfort is binary (thresholds for full-size cars, e.g. lat accel 4.89 m/s^2, yaw rate 0.95 rad/s); 4 s horizon at 10 Hz |
| **Adaptive SFW / SFW-SAC** (Martini et al., arXiv 2404.13678) | a network that picks the cost **weights** every decision, trained with SAC in simulation | state = goal (2) + previous weights (5) + 4 nearest people (16) + 36 lidar ranges (3 m) = 59 (our count; the paper gives no total); action = 5 weights, 2 Hz, 2 x 256 layers; reward coefficients are **hand-picked** (progress 10, heading 0.4, obstacle 2, proxemics 2, social 2.5, collision -400; none given for velocity). Not stated: training steps, time, termination. **No ablation**; 10 runs per environment; the paper's average success (58.6 / 76.7 / 89.0 %) does not match the plain mean of its own table (45.8 / 67.5 / 88.3 %). The fixed-weight baseline was human-tuned |
| **HiPro-AD** (Chen et al., Sensors 26(1):185, 2025) | train the selector with a **pairwise ranking loss** on PDM-score labels | 64 learned proposals (not a vocabulary); target = one PDMS per proposal; loss `-mean log sigmoid(s_i - s_j)` over pairs where i is preferred; pair selection, near-tie handling and the total loss weights are **not stated**; ablation: pairwise vs BCE scorer, same encoder: PDMS 89.4 -> 92.6 (+3.2) |

**How they fit our pipeline**

```
generate_candidates (unchanged) -> PDM-style sub-scores per candidate -> S = gates x weighted average
     weights: fixed (hand / CMA-ES tuned, 4.6)  or  w(s) from the SAC policy
-> labels: best, acceptable, sub-scores, total score, preference pairs
-> selector training: SFT (best) + pairwise ranking on option scores (VLM and MLP)
```

**A. PDM-style scorer** (replaces the weighted-sum `_cost`; keep the old one as `scorer.mode: weighted_sum`
for comparison). Every sub-score is in [0, 1]:

| Score | Our version | Kind |
|---|---|---|
| NC | 0 if a moving overlap with an actor where the ego is not hit from behind; static hits are already removed by the validator | gate |
| DAC -> feasible | the validator's `valid` (on the map, curvature, continuity) | gate |
| EP | progress toward the goal **at a fixed horizon H** (position at t0 + H on the stretched path) / max over the gated candidates; 1 for all if that max < `ep_min_m`. A fixed horizon is how NAVSIM charges for waiting, so no separate time term is needed | weighted |
| TTC | NAVSIM style: at each step project the ego 1 s ahead at constant speed with the existing `DynamicChecker`; 0 on a hit ahead; skipped while stopped. Optional continuous version `clip(min_ttc / ttc_max, 0, 1)` | weighted |
| Clearance (ours) | `clip(min_sep / safe_sep_m, 0, 1)` vs actors, plus static clearance from `min_static_clearance_m` | weighted |
| Comfort | binary, thresholds **rescaled for the Leatherback** (max 1 m/s): lat accel `v^2 * kappa` <= 1.0 m/s^2 (same as `assign_speed_profile`), yaw rate <= 1.0 rad/s, speed change per step; NAVSIM's car thresholds would never trigger | weighted |

`best` = highest S; `acceptable` = within `margin` (now on a 0-1 scale, e.g. 0.03). The `ExpertLabel`
gains `subscores: {uid: {nc, feasible, ep, ttc, clear, comfort}}` (needed by B and C). Safety stays a
gate, never a learned weight. Note: the weighted average divides by the weight sum, so only weight
**ratios** matter (3 free numbers for 4 weights).

**B. Fixed-weight baselines.** E1-hand (defaults) and E1-tuned (CMA-ES on closed-loop reward, 4.6).
The paper's fixed baseline was human-tuned; ours must be tuned with a comparable budget, or the
adaptive result is inflated.

**C. Adaptive weights (SAC).** Policy `w(s)` called once per decision (1 Hz; theirs 2 Hz), output 4
weights in [0.1, 5] (tanh-squashed). It drives the **predicted-futures** scorer (deployable: "E1-SAC").
- State (~58, mirrors theirs): goal distance + angle (2), previous weights (4), 4 nearest actors
  (polar position, speed, heading: 16), 36 ray ranges cast on the occupancy grid, saturated at 3 m.
- **The reward question** ("aren't we just moving the hand-tuning into the reward?"). Answer: make
  the reward measure **outcomes**, not trajectory quality, and treat safety as a **constraint**
  (CMDP, Lagrangian SAC) instead of a weighted term:
  - reward `r_t = progress toward the goal this step (m)`, `+1` on reaching the goal (one efficiency
    term: no coefficients to balance)
  - cost `c_t = 1` on a collision **or** a contact while stopped (blocks the exploit "park in the
    actor's way", since those contacts don't count as ego collisions), optionally `+` near-miss
    (`min_sep < 0.1 m`)
  - constraint `E[sum c_t] <= eps` per episode; the multiplier lambda is learned. The only design
    number left is `eps` (e.g. 0.02 = "at most 2 % of episodes have a contact"), which is a
    requirement you can state and defend, not a trade-off weight.
- **Compute problem.** `generate_candidates` takes ~2.5 s, so SAC's ~1e5 decisions would take ~70 h
  in one process. Two stages:
  - **C1 offline contextual bandit (cheap, first).** On collected records, candidates + true futures
    are already stored. Action = weights -> predicted-futures scorer picks a candidate -> reward from the
    TRUE outcome of that pick (`-1` if it truly collides, else its true EP). One decision = one step,
    so this trains in minutes, no simulator. It learns *when to distrust predictions* (e.g. raise TTC
    near pedestrians).
  - **C2 closed-loop SAC-Lagrangian** in `KinematicSim` with parallel processes, starting from C1.
    Needs `run_episode` to accept a per-decision weight provider. Isaac only for a final check.
- Seeds: RL training 700000+, tuning 800000+, evaluation 900000+, data 1000+.
- Library: Stable-Baselines3 SAC (C1: `gamma = 0`); Lagrangian variant is a small addition (or
  OmniSafe). torch must be installed first (not in the system Python; use a conda env).

**D. Ranking labels (HiPro-AD).** From each label: pairs `(i, j)` with `S_i - S_j > delta` (our
near-tie rule; the paper doesn't state one), at most 10 pairs for 5 options.
- MLP baseline (E5): candidate features -> score, pairwise loss. Closest copy of HiPro-AD; do first.
- VLM: use the logits of the option letters (A, B, ..., STOP) at the answer position as `s_i`;
  loss = SFT cross-entropy on the best + `lambda_rank * pairwise`. Same model, no new head. DPO later.

**Teacher baselines.** If adaptive weights make the labels, the scorer that made them must be an
experiment arm too, or we can't show the VLM adds anything beyond copying its teacher. Arms to add:
E1-hand, E1-tuned, E1-SAC (predicted futures), oracle (true futures, upper bound); VLM SFT vs SFT +
ranking.

**Order:** A (scorer v2 + tests, relabel) -> B (CMA-ES) -> C1 (bandit) -> D (pairs; MLP with ranking)
-> M4/M5 VLM with ranking -> C2 (closed-loop SAC) -> experiments.

**Clarifications agreed 2026-12-01**
- **Baseline weights = NAVSIM's** (EP 5, TTC 5, comfort 2; our new clearance term starts at 2). SFW's
  weights belong to a different (social-force) cost and do not carry over. Two fixed baselines:
  NAVSIM weights as-is, and NAVSIM weights tuned by CMA-ES (4.6).
- **The RL does not compute the reward; it learns the weights.** The reward is a fixed formula we
  write once (progress + goal bonus, collisions as a CMDP constraint). The policy outputs weights ->
  the scorer picks an option -> the car drives -> the reward grades it -> the policy learns which
  weights earn more reward in which situation.
- **One dataset, not several.** `collect.py` stores candidates + true futures once; labels are made
  separately by `label.py`, so a new scorer or new weights only need a re-label, never a re-collect.
  `split.py` keeps train / val / test / final_test apart by scene: the bandit (C1) and the selectors
  learn on train; test scenes stay unseen.

| Step | Needs the dataset? |
|---|---|
| C1 offline bandit | yes (stored decisions + true futures) |
| C2 closed-loop SAC | no (drives in the simulator, makes its own experience) |
| VLM / MLP training | yes (the same decisions, labelled) |

- Size: the 92-record trial set is too small; the full config (600 scenes) should give ~3000-4000
  decisions in a few hours. Collection doesn't use the scorer, so it can run in the background while
  scorer v2 is written.

**Next steps (in order):** 1. full collection in the background; 2. scorer v2 (A); 3. label + split;
4. B (tuned fixed weights) and C1 (bandit).

**RL-first plan and file layout (2026-12-01).** The user chose to train the RL first. Key trick: the
sub-scores don't depend on the weights, so step 3 computes every table ONCE; after that an RL step
or a CMA-ES evaluation is a dot product + argmax (no simulator in the loop; but see the speed note in the test results below). Config for all
steps: `configs/rl.yaml`. Environment: conda env **`pickpath`** (torch cu128, gymnasium,
stable-baselines3, cma; pip uses the system CA bundle because of the company HTTPS proxy).

| # | Step | Files | State |
|---|---|---|---|
| 0 | environment | `scripts/check_env.py` | ✅ |
| 1 | full collection (background) | `scripts/collect_parallel.sh`, `scripts/merge_datasets.py` (+ existing `collect` / `label` / `split`) | ✅ run: `data/v0`, 600 scenes, 4385 records |
| 2 | sub-scores (scorer v2) | `planning/subscores.py` (`subscore_table`, `pdm_scores`, gates, ep / ttc / clear / comfort), `tests/test_subscores.py` | ✅ (user wrote the sub-scores + `pdm_scores`; Claude `subscore_table`); hand-checked, test file still a placeholder |
| 3 | precompute tables (predicted + true) | `rl/tables.py`, `rl/features.py`, `scripts/build_tables.py`, `tests/test_rl_tables.py` | ✅ built `data/v0/tables/*.npz` (~20 s, 472 KB) |
| 4 | reward + bandit env (C1) | `rl/reward.py` (pick, reward / cost, Lagrangian), `rl/bandit_env.py` (`WeightBanditEnv`), `tests/test_rl_env.py` | ✅ (user); gym `check_env` passes |
| 5 | baselines | `rl/baselines.py`, `scripts/tune_fixed_weights.py` (NAVSIM, random, oracle, CMA-ES, weight oracle) | ✅ results below |
| 6 | train + compare | `scripts/train_weight_policy.py` (SAC, gamma 0, lambda update), `scripts/eval_weight_policy.py` | written (user wrote the training loop); smoke-tested; full run started 2026-12-04 (`runs/sac_c1_eps006`) |
| 7 | closed-loop check | `rl/weight_provider.py` (`FixedWeights`, `PolicyWeights`, `AdaptiveGeometricSelector`), `scripts/closed_loop_weights.py`; `run_episode` unchanged | template |
| 8 | C2 closed-loop SAC (later) | not created | - |

**Test results (2026-12-04), `data/v0`.** Every arm picks on the PREDICTED table and is graded on the
TRUE table (`scripts/eval_weight_policy.py`; current tables in `results/rl/eval_{val,test}.md`).

*First pass (training set = >= 2 DRIVING options, "drive2"; val n = 191, test n = 150):*

| Arm | val drive2: collision | val drive2: ep | test drive2: collision | test drive2: ep |
|---|---|---|---|---|
| random weights (per record) | 0.126 | 0.831 | 0.107 | 0.847 |
| NAVSIM fixed [5, 5, 2, 2] | 0.126 | 0.864 | 0.107 | 0.886 |
| CMA-ES fixed [0.25, 5.0, 5.0, 0.30] (tuned on train drive2, eps 0.02, 136 evals) | 0.110 | 0.701 | 0.080 | 0.768 |
| **weight oracle** (best weights per record in hindsight, 500 samples) | **0.094** | 0.885 | **0.067** | 0.924 |
| oracle (true futures, NAVSIM weights) | 0.005 | 0.978 | 0.000 | 0.984 |

Findings of the first pass:
1. **epsilon = 0.02 is unreachable for ANY weight policy.** Even the weight oracle crashes 6.5 % (train),
   9.4 % (val), 6.7 % (test) on drive2. Cause: when the predicted sub-scores of a driving path are all ~1
   it dominates STOP for every positive weight vector, so no weights can choose to stop. With
   epsilon = 0.02 the Lagrangian lambda would rise forever. The gap weight oracle -> true oracle is what
   weights can never fix (it needs better prediction or a different action space, e.g. a STOP bias).
2. **CMA-ES could not reach epsilon either** (train 7.7 %); it bought safety with progress (STOP rate
   19 % on val vs 0.5 % for NAVSIM).
3. **"1 driving path vs STOP" records are weight-sensitive too** but were excluded from training: on
   train, 280 of 1830 such records change pick with the weights, and they hold 51 of the 92 NAVSIM
   crashes that some weight vector avoids (drive2 holds 41).
4. **SAC smoke test** (4000 steps): runs end to end, saves `last.zip` + `metrics.json`, lambda
   1.000 -> 1.009, val drive2 collision 0.126 / ep 0.860 (NAVSIM level, too short to learn). **Speed:
   ~4 steps/s** (2000 steps per ~470 s, ~13 h for 200k): PyTorch spread the 2x256 net over ~14 cores.

**Fixes applied (2026-12-04, user approved):**
- **Speed:** `train_weight_policy.py --threads` (default 4) calls `torch.set_num_threads`. Benchmark
  (steps/s): 1 thread 52, 2 threads 79, **4 threads 97**, 8 threads 101, i.e. ~23x faster; 200k steps
  ~35 min. CUDA is currently unavailable (`torch.cuda.is_available() == False`, error 804 "forward
  compatibility attempted on non supported HW"; it worked at env setup, likely a driver change pending a
  reboot). Not needed for this net.
- **Training set:** `bandit.min_options` now counts STOP as an option (`baselines.option_rows`, used by
  the env, CMA-ES and the "multi" column): train 2753 records (was 923), val 540, test 409.
- **epsilon = 0.06** (was 0.02), just above the train weight oracle on the new set (5.0 %).

*After the fixes ("multi" = >= 2 options, STOP counted):*

| Arm | val multi: collision | val multi: ep | val multi: STOP | test multi: collision | test multi: ep |
|---|---|---|---|---|---|
| random weights | 0.072 | 0.894 | 0.043 | 0.054 | 0.920 |
| NAVSIM fixed [5, 5, 2, 2] | 0.078 | 0.909 | 0.017 | 0.056 | 0.937 |
| CMA-ES fixed [0.76, 5.0, 5.0, 5.0] (train multi, eps 0.06, 304 evals; train 0.060 / 0.826) | 0.057 | 0.808 | 0.159 | 0.046 | 0.857 |
| **weight oracle** | **0.050** | 0.943 | 0.031 | **0.037** | 0.960 |
| oracle (true futures) | 0.002 | 0.985 | 0.059 | 0.000 | 0.992 |

Target for SAC: collision <= 0.06 (the CMA-ES level) with ep clearly above CMA-ES's 0.81 (val), toward
the weight oracle's 0.94. Full run started 2026-12-04: `runs/sac_c1_eps006` (200k steps, chunk 5000,
4 threads), log `logs/train_sac_c1_eps006.log`; results to be added here.

---

## 5. Experiments (M7)

All arms use the same Hybrid ST-A\* candidates and the same validator.

| ID | Selector |
|---|---|
| E0 | planner's own best-cost candidate |
| E1 | geometric scorer (observable info only) |
| E2 | pretrained VLM, zero-shot |
| E3 | LoRA-fine-tuned VLM, outputs the ID only |
| E4 | LoRA-fine-tuned VLM, outputs a short grounded reason + the ID |
| E5 | MLP on candidate features |

The expert labels use the **true future**, while E1 only has predictions. That gap is what a
learned selector can close.

### 5.1 Possible ablation: how candidates are generated

Rule 1 (same candidates for every selector) means the generator sets an upper bound on what any
selector can achieve. We may run an **ablation study on the candidate-generation method**, to see
how much the generation design changes the results. The code keeps the method a single setting
(`candidates.method` in `configs/planner.yaml`); planner, STOP, side-label dedup and validator stay shared.

| Method | Idea | Expectation (to be tested) |
|---|---|---|
| `full_gap` (v1 default) | wall off the whole gap on the side path #1 used | always forces the other side; may give long detours in open areas |
| `fixed_width` | wall of fixed length (e.g. 1 m) | simpler; may "sneak around" (same side, wider) in wide gaps |
| `ring` (wide berth) | inflate the obstacle by ~0.5 m | same side with more clearance; complements the others |
| `penalty` (later) | extra cost near path #1 instead of walls | no geometry, but may only give small wiggles |
| codebook / k-means (much later, DEFT-style) | cluster many expert paths into prototypes | needs a large set of expert paths first |

**Two levels of comparison.**
1. *Generator only* (cheap, right after M3): same scene set for every method; report distinct
   sides, sneak-arounds (alternative ended on the same side), coverage (>= 1 option safe under the
   true future), best-option expert score, detour length, planner calls / time, failures; plus
   side-by-side pictures. Scenes: the test scenes plus a narrow gap (box near the edge), a wide gap
   (box in open space) and two boxes.
2. *End to end* (optional, after M5-M6): train / evaluate the selector on candidates from each method
   and compare E2-E4 accuracy and closed-loop success, to show whether better candidates give better
   driving.
