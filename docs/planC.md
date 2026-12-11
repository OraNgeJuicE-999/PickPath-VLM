# Plan C: Papers, Rationale and Milestones

Short record of **which papers this project builds on, what we take from each, why**, and the
milestones with their current status. The full architecture lives in `docs/PLAN.md`.

Last updated: 2026-12-08 (4.7 overfitting fixes + data/v1; 4.8 VLM input: camera-only, no BEV, no time history yet)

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
| **PIVOT** (arXiv 2402.07872) | **Visual prompting + VQA**: candidates drawn and labelled on the image, the VLM answers which label; repeated rounds and parallel calls | It turns action choice into a question a pre-trained VLM can answer without new output heads. We replace its resampling with elimination over planner paths (details in 4.8) | `vlm/rendering.py` (`render_camera_overlay`), `vlm/prompts.py`, `vlm/selector.py` |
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
| **M4** | VLM backbone + selector, zero-shot (`vlm/rendering.py`, `prompts.py`, `parse_output.py`, `selector.py`) | reproducible accuracy, invalid-output rate and latency on a frozen test split | 🔨 `rendering.py` done 2026-12-07; camera-only input (4.8), blocked on Isaac frames |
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
| 6 | train + compare | `scripts/train_weight_policy.py` (SAC, gamma 0, lambda update), `scripts/eval_weight_policy.py` | written (user wrote the training loop); full run done 2026-12-04: overfits, val = NAVSIM level (results below) |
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
4 threads), log `logs/train_sac_c1_eps006.log`.

**SAC result (run `runs/sac_c1_eps006`, finished 2026-12-04, 2071 s = ~97 steps/s):** no chunk reached
val collision <= 0.06, so no `best.zip`; numbers below are `last.zip` ("multi" set).

| Arm | train: collision | train: ep | val: collision | val: ep | test: collision | test: ep |
|---|---|---|---|---|---|---|
| NAVSIM fixed [5, 5, 2, 2] | 0.083 | 0.905 | 0.078 | 0.909 | 0.056 | 0.937 |
| CMA-ES fixed [0.76, 5.0, 5.0, 5.0] | 0.060 | 0.826 | 0.057 | 0.808 | 0.046 | 0.857 |
| **SAC policy (200k steps)** | **0.053** | **0.942** | 0.076 | 0.899 | 0.054 | 0.935 |
| weight oracle | 0.050 | 0.947 | 0.050 | 0.943 | 0.037 | 0.960 |

Findings:
1. **SAC overfits the training scenes.** On train it nearly matches the weight oracle (0.053 / 0.942,
   inside epsilon); on unseen val/test it is back at NAVSIM level (val 0.076 / 0.899; test 0.054 / 0.935).
   Its picks differ from NAVSIM's on only 5 % (val) to 7 % (train) of the multi records.
2. **The weights it outputs are not tied to the scene in a sensible way.** They vary a lot per record
   (std ~1.5 on a 0.1-5 scale) but their mix barely changes with the nearest-actor distance (val, share
   of the total weight, nearest actor < 1.5 m vs >= 1.5 m: ep 0.31 vs 0.29, ttc 0.21 vs 0.25, clear 0.26
   vs 0.23, comfort 0.23 vs 0.23): it memorised records rather than learning "close actor -> caution".
3. **Over training, val barely moved** (collision 0.074-0.080, ep 0.889-0.908 across all 40 chunks), and
   **lambda stayed ~1** (0.997-1.004): the train crash rate (with exploration) sat at ~5-6 %, around
   epsilon, so the constraint never pushed. `lambda_lr` 0.05 is also too small to matter.

Next to try (none done yet): (a) select / stop on val (early stopping) and drive lambda from the VAL
crash rate; (b) a smaller net (e.g. 2 x 64) and/or weight decay; (c) more scenes (the 2753 multi records
come from ~390 scenes; the Isaac collection would add more); (d) richer, more general features (e.g. the
predicted sub-score table itself, or per-candidate min_sep, so the policy sees what the weights act on).

**Overfitting fixes (2026-12-07, Claude, autonomous run).** What changed (all optional / configurable,
v0 defaults unchanged except `lambda_lr` and `lambda_source`):
- `train_weight_policy.py`: **early stopping** on val with one constraint-aware score
  (`reward.selection_key`: chunks with val collision <= epsilon rank by val ep; if none qualifies, the
  lowest val collision, ties by ep), so `best.zip` always exists; `metrics.json` records `best_row`.
  **lambda follows the VAL crash rate** (`bandit.lambda_source: val`; deterministic policy on val multi).
  New flags: `--config --tables_dir --net_arch --weight_decay (AdamW) --lambda_source --lambda_lr
  --obs_pred_table --seed` (all written back into the saved cfg).
- `configs/rl.yaml`: `lambda_lr` 0.05 -> **1.0**, `lambda_source: val`, `sac.weight_decay: 0.0`,
  `obs_pred_table: false`.
- Fix 5, **richer observation**: `tables.with_pred_table` appends the PREDICTED table (pred_gates 6,
  pred_scores 6x4, mask 6 = 36 numbers; obs 55 -> 91 = `tables.OBS_DIM_PRED`) at load time. No table
  rebuild was needed: the predicted table is already stored in every npz. `bandit_env` takes the obs
  size from the tables; `baselines.policy_weights` adds the table when the model expects 91 inputs.
- `eval_weight_policy.py --tables_dir --out_dir` and a weight-dependence line (weight shares, nearest
  actor < 1.5 m vs >= 1.5 m, per-record std); `tune_fixed_weights.py --tables_dir`;
  `build_tables.py --dataset`; `collect_parallel.sh` `LOG=` prefix (keeps the v0 logs).
- Tests: `test_selection_key_...` (test_rl_env.py), `test_with_pred_table_...` (test_rl_tables.py).

*Ablation on `data/v0` (100k steps each, chunk 5000, 4 threads, 6-20 min per run while the collection
ran; `best.zip` = val-selected, so val is optimistic for every SAC row; "multi" set, val n = 540):*

| Run (`runs/...`) | change | best chunk | final lambda | train: coll | train: ep | val: coll | val: ep | val: STOP |
|---|---|---|---|---|---|---|---|---|
| NAVSIM fixed [5, 5, 2, 2] | | | | 0.083 | 0.905 | 0.078 | 0.909 | 0.017 |
| CMA-ES fixed [0.76, 5, 5, 5] | | | | 0.060 | 0.826 | 0.057 | 0.808 | 0.159 |
| random weights | | | | 0.077 | 0.892 | 0.072 | 0.894 | 0.043 |
| `sac_c1_eps006` (before, last.zip) | | 200k | 1.00 | 0.053 | 0.942 | 0.076 | 0.899 | |
| `sac_c1_valstop` (a) | fix 2 | 85k | 1.35 | 0.057 | 0.937 | 0.074 | 0.905 | 0.028 |
| `sac_c1_valstop_n64` (b) | fix 2 + 2x64 | 25k | 1.47 | 0.073 | 0.910 | 0.078 | 0.897 | 0.031 |
| `sac_c1_valstop_n64_wd` | + AdamW wd 0.01 | 70k | 1.38 | 0.064 | 0.920 | 0.076 | 0.906 | 0.026 |
| `sac_c1_valstop_pred` | fix 2 + pred table (2x256) | 60k | 1.36 | 0.057 | 0.935 | 0.074 | 0.898 | 0.037 |
| `sac_c1_valstop_n64_pred` | fix 2 + 2x64 + pred table | 100k | 1.28 | 0.058 | 0.931 | 0.070 | 0.896 | 0.044 |
| `sac_c1_valstop_n64_pred_lr5` | + `lambda_lr` 5 | 30k | 2.31 | 0.062 | 0.907 | 0.067 | 0.892 | 0.057 |
| `sac_c1_valstop_n64_pred_lr5_s1` | same, seed 1 | 75k | 2.06 | 0.058 | 0.914 | 0.065 | 0.891 | 0.061 |
| weight oracle | | | | 0.050 | 0.947 | 0.050 | 0.943 | 0.031 |

Findings on v0:
1. **Nothing reached val collision <= 0.06**; no chunk of any run was feasible, so every `best.zip` is
   the lowest-val-collision chunk. Best: 2x64 + predicted table + `lambda_lr` 5, val 0.067 / 0.892
   (seed 1: 0.065 / 0.891), i.e. between NAVSIM (0.078 / 0.909) and CMA-ES (0.057 / 0.808). The gap
   to the other runs is 3-7 val crashes out of 540, and every SAC row is val-selected, so only the
   predicted-table effect (all 3 pred runs at 0.065-0.070 vs 0.074-0.078 without) looks real.
2. **Fix 2 alone (early stopping + lambda from val, lr 1.0) changed little**: val 0.074 / 0.905.
   lambda now moves (1.0 -> 1.3-1.5 in 100k steps with lr 1; -> 2.3 with lr 5) but val collision
   stays flat (0.074-0.080 over all 20 chunks). Smaller net (2x64) and AdamW weight decay 0.01 did not
   help (0.078 / 0.897, 0.076 / 0.906).
3. **The policy's weights still do not follow the scene.** In every run the per-record weight std is
   ~1.6-1.8 on the 0.1-5 scale (uniform random would be 1.41), and the mix barely moves with the
   nearest actor: e.g. `n64_pred_lr5` val, share [ep, ttc, clear, comfort] < 1.5 m [0.34, 0.26, 0.17,
   0.23] vs >= 1.5 m [0.25, 0.25, 0.23, 0.26] (more ep weight near actors, the opposite of caution).
   Val numbers of all runs sit next to "random weights per record" (0.072 / 0.894): the deterministic
   policy behaves like a per-record random weight generator on unseen scenes.
4. **The safe frontier is steep even for simple policies (offline check, numpy, 3000 random weight
   sets):** the best fixed weights chosen IN HINDSIGHT ON VAL reach only 0.059 / 0.814 at collision
   <= 0.06; a 2-regime rule (one weight set for nearest actor < 1.5 m, one for >= 1.5 m) tuned on
   train gives val 0.059 / 0.824. So "collision <= 0.06 with ep clearly above 0.81" on val is not
   reachable by fixed weights at all and only barely by a simple scene rule; the weight oracle's
   0.050 / 0.943 needs per-record hindsight the 55 (or 91) features do not carry.

*`data/v1` (built 2026-12-07):* v0's 600 scenes + 2400 new scenes (`data/v1_new`, seeds 200000-290239,
10 processes, 09:32-11:16 = 1 h 44 min, 17572 records), merged -> 21957 records, labelled, split with
v0's frozen `scenes.json`: train 2074 scenes / 15135 records, val 318 / 2408, test 531 / 3903,
final_test 74 / 511. Checked: no v0 scene changed split, v0 final_test unchanged (no new scene joins
final_test; new scenes hashed there go to test, so test is larger than val), no scene or record in
two splits, split.py leakage check passed. Tables `data/v1/tables` built in ~2 min (6 workers).
**Not yet done (the tool sandbox's command check failed repeatedly at this point):** CMA-ES, baselines
and SAC on v1. Ready-to-run script: `scripts/run_v1_rl.sh` (CMA-ES ->
`results/rl/v1/fixed_weights.json`; SAC `runs/sac_c1_v1_n64_pred_lr5` and `runs/sac_c1_v1_valstop`;
evals into `<run>/eval`).

**Recommended setting so far:** early stopping + lambda from val (now the rl.yaml default) with
`--net_arch 64 64 --obs_pred_table --lambda_lr 5`; but it does NOT meet the target on v0 val, and test
was not run (no candidate worth a final test yet). If v1 does not move val below 0.06, the next step
is not more SAC tuning but a different action space (e.g. a STOP bias / explicit "be cautious" output)
or better prediction, per finding 4.

### 4.7b Static-only RL (2026-12-08)

Pipeline sanity test: the C1 bandit on scenes with NO actors (Claude, autonomous run). Static = the
scene json has an empty `actors` list; in `data/v1` that is exactly level 0 (248 of 3000 scenes; every
level 1-3 scene has actors). `scripts/filter_tables.py --src data/v1/tables --dst data/v1/tables_static
--which static` (also `--which dynamic`) row-filters the existing npz tables, no rebuild, final_test
never read.

| Split | static records | of all | multi (>= 2 options, STOP counted) |
|---|---|---|---|
| train | 952 | 15135 | 923 |
| val | 162 | 2408 | 162 |
| test | 262 | 3903 | 256 |

**Result: the static problem is trivial; the weights cannot change a single pick.**
- With no actors the predicted and true tables are identical (max difference 0.0), no candidate truly
  collides (0 collisions in all three splits), and TTC, clearance and comfort are 1.0 for every
  candidate. Only ep varies, so the max-ep candidate dominates on all 4 sub-scores in 923 / 923 train
  multi records, and every positive weight vector picks it (checked: 300 random weight sets give the
  same pick on every multi record of train, val and test).
- Baselines (`results/rl/static/eval_{val,test}.md`): random weights, NAVSIM [5, 5, 2, 2], CMA-ES
  (`results/rl/static/fixed_weights.json`: stopped after 8 evals at NAVSIM's weights, nothing to
  improve), weight oracle and oracle ALL give multi collision 0.000, ep 1.000, STOP 0.000, = oracle
  1.000, on val (n = 162) and test (n = 256). ep is 1.0 because it is normalised by the best gated
  candidate, which is always the pick.
- SAC `runs/static_sac_n64_pred` (`--net_arch 64 64 --obs_pred_table --lambda_lr 5`, 20k steps, chunk
  5000, 4 threads, 327 s, log `logs/static_sac_n64_pred.log`): every chunk val collision 0.000 / ep
  1.000 (feasible from the first chunk); lambda fell 1.0 -> 0 (crash rate 0 < 0.06). `best.zip` on
  train / val / test multi: 0.000 / 1.000, STOP 0.000 (evals in `runs/static_sac_n64_pred/eval/`). The
  reward is constant for every action, so the policy collapsed to equal weights (shares 0.25 each,
  per-record std 0.01-0.02).

Criterion (SAC val ep >= best fixed within noise, val collision <= 0.06, confirmed on test): **met,
trivially**: SAC = CMA-ES = oracle = 1.000 / 0.000 on val and test. What it shows: the pipeline
(filter -> tables -> env -> SAC -> early stopping -> eval) runs end to end on a subset and does not
break a case where every answer is right. What it does NOT show: any learning; static-only is not a
meaningful RL test with these sub-scores (no signal; more steps or other settings cannot change the
result, so only 1 of the 12 allowed runs was used). For a non-trivial static test, static candidates
would need to differ on a weighted term other than ep, e.g. static clearance (`min_static_clearance_m`,
4.7 A) actually feeding the clearance score, or comfort thresholds that some static detours break.

### 4.7c Static + dynamic RL on data/v1 (2026-12-08)

Claude, autonomous run (all scenes, `data/v1/tables`; the static-only work is 4.7b). Started 16:16.
"multi" = >= 2 options, STOP counted (val n = 2259, test n = 3716, train n = 14444). Epsilon kept at 0.06.

**v1 baselines** (pick on predicted, graded on true; CMA-ES re-tuned on v1 train multi, 304 evals):

| Arm | val coll | val ep | val STOP | test coll | test ep | test STOP |
|---|---|---|---|---|---|---|
| NAVSIM fixed [5, 5, 2, 2] | 0.068 | 0.923 | 0.008 | 0.076 | 0.918 | 0.005 |
| CMA-ES fixed [1.72, 5.0, 5.0, 0.28] (train 0.060 / 0.867) | 0.055 | 0.865 | 0.085 | 0.056 | 0.877 | 0.074 |
| random weights | 0.064 | 0.906 | 0.032 | 0.069 | 0.904 | 0.026 |
| weight oracle (hindsight) | 0.041 | 0.955 | 0.024 | 0.041 | 0.955 | 0.027 |
| oracle (true futures) | 0.001 | 0.989 | 0.054 | 0.002 | 0.991 | 0.054 |

On v1 the CMA-ES level is much higher than on v0 (val ep 0.865, not 0.81), so "clearly above CMA-ES"
now means val ep well above 0.865 at collision <= 0.06.

**Diagnosis (offline, numpy/torch, before any new training).**
1. **Only 1/3 of the crashes can be fixed by weights at all.** Of the NAVSIM picks that truly crash
   on val (153), only 32 % have a truly safe DRIVING alternative (train 34 %, test 33 %); the rest can
   only be avoided by STOP, which no positive weight vector picks when a driving path has predicted
   sub-scores ~1 (STOP's predicted ep ~0.16; best driving score minus STOP score is 0.24-0.40 for the
   middle 80 % of val records). "NAVSIM + STOP whenever the pick truly crashes" would reach val
   0.000 / 0.969 (STOP 7.6 %), above NAVSIM's ep because a crash counts ep 0.
2. **The information is there.** A small supervised MLP (2 x 128, AdamW, 10-60 epochs) on the same
   inputs (55 obs + predicted table + the predicted sub-scores of the NAVSIM pick) predicts "the NAVSIM
   pick truly crashes" with val AUC 0.84-0.86 (train AUC up to 0.99: it overfits too). Turning the
   most risky val records into STOP (NAVSIM weights otherwise):

| STOP on top-q risky (val multi) | 0 | 2 % | 4 % | 6 % | 8 % | 10 % |
|---|---|---|---|---|---|---|
| collision | 0.068 | 0.062 | **0.053** | 0.046 | 0.041 | 0.038 |
| ep | 0.923 | 0.913 | **0.907** | 0.898 | 0.887 | 0.873 |

   (q chosen on val itself here, so optimistic; it is a feasibility check, not a result.) So a
   "weights + caution" decision with these inputs CAN be well above CMA-ES; the 4-weight action space
   is the bottleneck, not the observation. -> action space change (idea a) first.

**Code changes (all behind flags; old behaviour is the default):**
- `configs/rl.yaml` bandit: `stop_bias: false`, `stop_bias_range: [-0.5, 0.5]`, `fixed_weights: null`.
- `rl/baselines.py`: `picks(..., stop_bias=None)` / `evaluate_weights(..., stop_bias=None)` add a bias to
  the STOP slot's score; `action_layout`, `decode_actions`, `policy_decisions` (any layout);
  `evaluate_weight_oracle(..., with_stop=False)` (ceiling of weights + STOP bias).
- `rl/bandit_env.py`: action = 4 weights [+ 1 STOP bias] or (fixed weights) the bias only; info has `stop_bias`.
- `scripts/train_weight_policy.py`: `--stop_bias --stop_bias_range LO HI --fixed_weights W W W W --epsilon`.
- `scripts/eval_weight_policy.py`: reads the run's action layout from `<run>/metrics.json`; new row
  "weight + STOP oracle"; prints the STOP bias by nearest-actor distance.
- Tests: 4 new in `tests/test_rl_env.py` (stop-bias picks, layout/decode, env vs baselines + gym check, oracle).

**Runs** (chunk 5000, 4 threads, 2x64 + predicted table in obs + `lambda_lr` 5 unless noted; best.zip =
val-selected; numbers = multi, collision / ep / STOP):

| # | Run (`runs/...`) | action | change | steps | best chunk | val | test |
|---|---|---|---|---|---|---|---|
| 1 | `sac_c1_v1_n64_pred_lr5` | 4 weights | v0's best setting | 100k | 75k (infeasible) | 0.064 / 0.918 / 0.019 | 0.069 / 0.917 / 0.013 |
| 2 | `sac_c1_v1_valstop` | 4 weights | 2x256, no pred table, lr 1 (rl.yaml) | 100k | 30k (infeasible) | 0.062 / 0.915 / 0.023 | 0.068 / 0.911 / 0.020 |
| 3 | `sac_c1_v1_sb_n64_pred_lr5` | 4 weights + STOP bias | | 100k | 45k | **0.058 / 0.922** / 0.026 | 0.065 / 0.916 / 0.028 |
| 3' | same run, last.zip (100k) | | (not val-selected, reference) | | | 0.049 / 0.915 / 0.043 | 0.056 / 0.917 / 0.037 |
| 4 | `sac_c1_v1_sbonly_navsim_lr5` | STOP bias only, NAVSIM weights fixed | `--select_eps 0.05` | 100k | 100k (infeasible at 0.05) | 0.052 / 0.918 / 0.041 | 0.063 / 0.907 / 0.041 |
| 5 | **`sac_c1_v1_sb_n64_pred_li25`** | 4 weights + STOP bias | `--lambda_init 2.5 --select_eps 0.05` | 150k | 20k | **0.047 / 0.914** / 0.046 | **0.053 / 0.907** / 0.048 |
| 6 | `sac_c1_v1_sbonly_navsim_li25` | STOP bias only, NAVSIM fixed | `--lambda_init 2.5 --select_eps 0.05` | 150k | 65k | 0.050 / 0.914 / 0.051 | 0.055 / 0.904 / 0.062 |
| 7 | `sac_c1_v1_sb_n64_pred_li25_s1` | as run 5 | seed 1 | 150k | 45k | 0.046 / 0.905 / 0.062 | 0.051 / 0.901 / 0.059 |
| 8 | `sac_c1_v1_sbonly_navsim_li25_s1` | as run 6 | seed 1 | 150k | 65k | 0.047 / 0.913 / 0.056 | 0.054 / 0.903 / 0.062 |
| - | STOP-gate MLP (`scripts/stop_gate_baseline.py`, not RL) | NAVSIM + supervised "pick crashes?" + threshold | threshold on val, limit 0.05 | 30 epochs | | 0.047 / 0.912 / 0.054 | 0.052 / 0.908 / 0.053 |
| - | same, limit 0.06 | | | | | 0.059 / 0.919 / 0.026 | 0.064 / 0.920 / 0.022 |

Notes so far:
- The STOP bias is what moves val collision: run 1 (4 weights) stayed at 0.064-0.068 for 100k steps
  (as on v0), run 3 (same + STOP bias) went 0.068 -> 0.046-0.052 after ~55k steps while val ep stayed
  0.91-0.92. Run 3's best.zip meets the val target (0.058 / 0.922, CMA-ES 0.055 / 0.865) but not test
  (0.065): it was selected as the highest-ep chunk just under 0.06.
- **Test is harder than val for every arm** (NAVSIM 0.068 val -> 0.076 test, run 4 0.052 -> 0.063);
  CMA-ES (0.055 -> 0.056) is the exception. Val n = 2259 gives a standard error of ~0.005 on a 6 %
  rate, and best.zip is the max over 20-30 chunks, so selecting "just under 0.06" is optimistic.
  Added `bandit.select_eps` / `--select_eps` (default = epsilon): best.zip must have val collision
  <= select_eps; the runs from here use 0.05 (= epsilon minus 2 standard errors; chosen after seeing
  run 3, recorded here for honesty). The training constraint stays epsilon = 0.06.
- Lambda stays small (1.0-1.5): stopping a pick with crash probability p only pays when roughly
  p > 0.75 / (lambda + 0.9), so with lambda ~1.2 only very sure risks are stopped. Next runs start at
  `--lambda_init 2.5`.
- Caution follows the real risk: run 3 best.zip on val, when the NAVSIM pick truly crashes (n 153) vs
  not (n 2106): policy STOP rate 0.137 vs 0.018, mean STOP bias -0.088 vs -0.231. It does NOT follow the
  nearest-actor distance, but neither does the risk: train crash rate of the NAVSIM pick by nearest
  actor: < 0.75 m 0.020, 0.75-1.5 m 0.034, 1.5-3 m 0.067, 3-5 m 0.134, 5-10 m 0.080, none 0.000; by goal
  distance: < 2 m 0.000, 2-4 m 0.006, 4-8 m 0.097, 8-16 m 0.209; by actors in view: 1 0.072, 2+ 0.126;
  pick's predicted clearance < 0.5 0.122 vs 1.0 0.054. Close actors are already handled by the
  predicted gates/TTC; the crashes come from actors a few metres away whose predicted (constant-velocity)
  future is wrong. `eval_weight_policy.py` now prints STOP rate / crash rate by distance bin and the
  "NAVSIM pick truly crashes vs not" split.

**Result: criterion met (run 5).** Val multi 0.047 / 0.914 (CMA-ES 0.055 / 0.865, NAVSIM 0.068 / 0.923);
test multi 0.053 / 0.907 (CMA-ES 0.056 / 0.877, NAVSIM 0.076 / 0.918). I.e. collision below epsilon
on both splits and ~3-5 ep points above CMA-ES, giving up only 1 ep point vs NAVSIM for ~30 % fewer
crashes. Run 6 (only the STOP bias learned, weights fixed at NAVSIM) is nearly as good (val 0.050 /
0.914, test 0.055 / 0.904), so the gain comes from the caution output, not from the weights.
The non-RL STOP-gate MLP with the same inputs lands at the same point (val 0.047 / 0.912, test 0.052 /
0.908): SAC now matches a supervised "information" ceiling for this action space; the remaining gap to
the weight + STOP oracle (0.000 / 0.981) is a prediction / information problem (AUC ~0.86), not RL.
Selecting "just under 0.06" on val (limit 0.06) gives test 0.064 for the MLP too, which is why the
0.05 selection limit is needed.

Both seeds of both STOP-bias layouts meet the criterion (val collision 0.046-0.050, ep 0.905-0.914;
test collision 0.051-0.055, ep 0.901-0.907), so it is not a lucky seed. Final candidate: run 5
(`runs/sac_c1_v1_sb_n64_pred_li25/best.zip`), tables in `results/rl/v1/eval_{val,test}.md`.

**Recommended setting (v1):** `--net_arch 64 64 --obs_pred_table --lambda_lr 5 --lambda_init 2.5
--stop_bias --select_eps 0.05` (+ `--fixed_weights 5 5 2 2` for the 1-number variant). Only 150k steps
(~15 min); the feasible best chunk comes at 20-65k, after which lambda decays and val ep drifts down
(0.89-0.90), so 100k steps would do. final_test was not touched.

**Wall clock / budget:** 16:16-17:20 (~1 h); 8 SAC runs + 2 STOP-gate MLP fits.

**Deferred:** richer per-candidate state (predicted min separation beyond the 0.5 m clearance
saturation, actor approach speed; needs a table rebuild) to push the AUC / ep further; closed-loop
check of the STOP-bias policy (`rl/weight_provider.py` does not yet pass a STOP bias into the
selector); C2 closed-loop SAC; v1 baselines for "all" / "drive2" are in the eval tables but not discussed.

**Does the output follow the scene? (run 5 best.zip; similar for run 6)**
- vs the true risk: when the NAVSIM pick truly crashes the policy stops 29 % (val) / 25 % (test) of
  the time vs 3 % otherwise; mean STOP bias +0.02 vs -0.26 (val).
- vs observable risk factors (val; test almost identical): STOP bias by goal distance < 2 m -0.43,
  2-4 m -0.32, 4-8 m -0.20, > 8 m -0.05 (STOP rate 0 / 0 / 5.4 / 22.6 %), matching the crash rate by goal
  distance (0.000 / 0.006 / 0.097 / 0.209 on train); by actors in view 0 / 1 / 2+: -0.35 / -0.24 / -0.18
  (STOP 0 / 4.1 / 10.3 %); still actors (speed < 0.1 m/s, the group where the constant-velocity
  prediction fails most: train crash rate 0.109) get the most STOPs (12 %). Weight mix: near actors
  (< 1.5 m) more clearance weight (share 0.36 vs 0.29) and less comfort (0.10 vs 0.16).
- STOPs are rare right next to actors (< 1.5 m) because those cases are already gated by the predicted
  table; the extra caution goes to the scenes with a real (unpredicted) risk.

### 4.7d Closed-loop test of the weight policies (2026-12-09)

Claude, autonomous run, 08:49-17:50 (Isaac phase added 10:30). Final verdict at the end of this section.

**Setup.** `scripts/closed_loop_weights.py run|report` drives every arm on the SAME scenes with
`eval/closed_loop.run_episode` unchanged (1 s decide loop + 20 Hz pure pursuit / safety monitor), 2D
`KinematicSim`, 30 s episodes, 8 processes, resumable (`results/rl/closed_loop/episodes/<arm>.jsonl`, one
line per episode incl. the per-decision log). Scenes: seed 910000 + k (eval range, never training),
level from a fixed 12-cycle with the `configs/data.yaml` mix 1:3:5:3, re-drawn until the planner finds a
first path (as `closed_loop.main`). Vehicle: `configs/vehicle.yaml` with `rear_axle_to_center_m` forced
to **0.15** in code (`rl/weight_provider.closed_loop_params`; the policies' tables were built with 0.15,
the yaml is being changed to 0.16 for Isaac) for sim, planner, monitor, tracker and scorer.
Decisions take ~0.4 s, not 2.5 s, so ~2.5 s wall per episode with 8 workers.

**Closed-loop selector** (`rl/weight_provider.py`): per decision, from the current observation only:
predict_all -> `subscore_table` on the PREDICTED futures -> provider gives weights / STOP bias / forced
STOP -> `gates * (scores @ w) / sum(w) + is_stop * bias`, argmax over slots, ties low (= `baselines.picks`).
Providers: `FixedWeights`, `PolicyWeights` (reads the run's `metrics.json` cfg: action layout + obs with
the predicted table if `obs_pred_table`), `StopGate` (model saved by the new
`scripts/stop_gate_baseline.py --save_model`; retrained with the 4.7c settings, reproduces val 0.047 /
0.912 / test 0.052 / 0.908 at threshold 0.322), `TrueFuturesSelector` (privileged). Test
`tests/test_weight_provider.py`: on 40 stored val records (30 multi + 10 where run 5 STOPs) the live
table and observation equal the stored ones and the live pick equals the offline pick for NAVSIM,
CMA-ES, run 1, run 5 and the STOP gate.

**Freeze definitions.** stopped = |v| < 0.05 m/s. *freeze* = no goal, no collision (timeout) and stopped
> 50 % of the episode. Many freezes are forced: the planner offers no valid driving candidate for the
whole episode (same for every arm, incl. the expert). So also: *chosen STOP* = STOP although a valid
driving candidate existed; *chosen freeze* = freeze with >= 10 consecutive chosen STOPs.

**Interim (k < 200, 10:20).** Collisions are much rarer closed loop than per offline decision (the
safety monitor brakes and most decisions are easy): NAVSIM 3.5 %, run 5 0.5 % (paired vs NAVSIM 1 / 7
discordant, p 0.07), goal 95.0 % for both, but run 5 has 2.5 % *chosen freezes* (5 / 200; NAVSIM 0).
Every chosen freeze starts at t = 0 at the start pose: goal 7-9 m away and 1-2 pedestrians 3-5 m away
that are **standing still** (they finished crossing). 4.7c showed the policy STOPs most for "far goal +
still actors" (the offline crash rate is highest there); once the car stands, the observation never
changes, the deterministic policy repeats STOP for the whole 30 s. The STOP-gate MLP does the same
(1.5 %). Offline this cannot show up: each record is one decision, and the data (collected with the
planner driving) has no "stood for 20 s" states.
Decision rule, fixed here after the interim (so not blind to it): run 5 "holds up" if, vs NAVSIM on the
full sample, (a) collision lower with the paired 95 % CI below 0, (b) goal rate not more than 2 points
lower, (c) chosen-freeze rate <= 1 %. Fix arm (one only, chosen after the pilot, labelled as tuned on
these seeds): `max_stop_streak=3` (`AdaptiveGeometricSelector`): after 3 consecutive chosen STOPs, the
next decision drives the best-scoring valid driving candidate with predicted gate > 0 (the monitor still
brakes); 3 was set a priori, not tuned. Run to k < 1000 continues.
(10:50: the coordinator added an Isaac phase; the 2D run was cut to k < 600 at 3 workers so that 2 Isaac
instances fit next to the dataset agent's 4 collectors.)

**Isaac part (added 2026-12-09 10:30 on the coordinator's instruction).** `scripts/closed_loop_isaac.py`
(run by `~/isaac_sim/bin/python3.12 -I scripts/isaac_run.py script scripts/closed_loop_isaac.py --mode
kinematic|physics ...`) drives the same `run_episode`, the same selectors, scenes and seeds (910000 + k),
with `sim/isaac_bridge.IsaacBridge` as the simulator (no bridge edits). Isaac's Python has no
stable-baselines3, so the SAC actors are exported to numpy (`weight_provider.export_policy` ->
`results/rl/closed_loop/policies/*.npz`; `NumpyActor` = tanh(mu(MLP)), identical picks on all of val,
max action difference 4e-6, test `test_numpy_export_matches_sb3`). `--render` renders the onboard camera
once per decision (the weight policies don't use it; it is there to measure the full decision latency).
`closed_loop_weights.py isaac_report` pairs every Isaac episode with the 2D episode of the same arm and k.
Kinematic mode must reproduce 2D exactly; physics mode is the real test (PhysX Leatherback, pure
pursuit -> Ackermann joint drives every 0.05 s, observed ego pose and speed read back from PhysX).
Physics-mode overshoot (4.9) does not matter here: `run_episode` checks the goal every 0.05 s control
step, not only at the 1 s decisions as `collect.py` does.

**Rear axle 0.15 vs 0.16, offline** (val, `results/rl/closed_loop/axle/`: val tables rebuilt with 0.16,
same recorded candidates): the predicted table changes in 50 % of multi records (small clearance / TTC
differences), the observation not at all, but the picks agree on 99.9 % (NAVSIM, STOP gate) and 100 %
(run 5) of val multi records and collision / ep / STOP are the same to 4 decimals (run 5 0.047 / 0.914 /
0.046 with either). The 1 cm does not matter for the policy offline; closed-loop checks below.

**User decision (15:35): the policy used from now on is run 5 + STOP-streak limit 3 (arm
`sac_sb_streak3`).** The limit 3 was fixed a priori, but the fix itself was added after seeing the 2D
interim on seeds 910000+, so those seeds are not an unbiased test of it. Two unbiased checks, both run
once, no tuning afterwards: (1) final_test offline (but there the streak limit can never trigger: each
record is one decision without the policy's own STOP history, so it equals run 5); (2) **a fresh
closed-loop hold-out, seeds 950000 + k, k < 200** (never used by anything), arms NAVSIM, run 5, run 5 +
limit 3, STOP gate (`results/rl/closed_loop/holdout950k/`, started 15:45). Criterion written before
seeing it: vs NAVSIM, collision not higher (point estimate), goal rate not more than 2 points lower,
chosen freezes <= 1 %. Default for later use: `configs/rl.yaml` `closed_loop:` (policy, max_stop_streak 3,
rear axle 0.15) + `weight_provider.default_selector()`; `max_stop_streak: null` gives the plain policy.
The 2D extension on seeds 910000+ was stopped at k ~ 490 (4 arms) to give the hold-out the CPU.

**2D result, all 8 arms, 330 common scenes (seeds 910000-910329)** (`results/rl/closed_loop/report_k330/`;
% with Wilson 95 % CI; chosen freeze / STOP as defined above; time = mean over goal episodes):

| arm | goal | collision | stopped contact | timeout | chosen freeze | time to goal s | STOP dec. % (chosen) | longest chosen STOP streak mean / max |
|---|---|---|---|---|---|---|---|---|
| NAVSIM [5,5,2,2] | 96.4 [93.8, 97.9] | 2.4 [1.2, 4.7] | 3.9 [2.3, 6.6] | 1.2 [0.5, 3.1] | 0.0 [0.0, 1.2] | 10.8 | 8.5 (0.5) | 0.05 / 2 |
| CMA-ES v1 | 93.9 [90.8, 96.0] | 2.4 [1.2, 4.7] | 3.3 [1.9, 5.9] | 3.6 [2.1, 6.2] | 0.0 [0.0, 1.2] | 11.4 | 17.3 (6.2) | 0.62 / 7 |
| SAC 4 weights (run 1) | 94.2 [91.2, 96.3] | 2.4 [1.2, 4.7] | 4.5 [2.8, 7.4] | 3.3 [1.9, 5.9] | 0.0 [0.0, 1.2] | 10.8 | 13.0 (0.9) | 0.09 / 3 |
| SAC + STOP bias (run 5) | 93.6 [90.5, 95.8] | 0.9 [0.3, 2.6] | 2.4 [1.2, 4.7] | 5.5 [3.5, 8.5] | **3.3 [1.9, 5.9]** | 11.2 | 20.7 (13.4) | 1.50 / 30 |
| run 5 + STOP-streak limit 3 (fix) | **97.0 [94.5, 98.3]** | **0.9 [0.3, 2.6]** | 2.4 [1.2, 4.7] | 2.1 [1.0, 4.3] | **0.0 [0.0, 1.2]** | 11.3 | 14.3 (6.1) | 0.57 / 3 |
| STOP-gate MLP | 96.4 [93.8, 97.9] | 0.9 [0.3, 2.6] | 2.7 [1.4, 5.1] | 2.7 [1.4, 5.1] | 1.2 [0.5, 3.1] | 11.2 | 15.6 (8.7) | 0.89 / 30 |
| planner E0 | 97.0 [94.5, 98.3] | 2.4 [1.2, 4.7] | 3.3 [1.9, 5.9] | 0.6 [0.2, 2.2] | 0.0 [0.0, 1.2] | 10.7 | 6.5 (0.0) | 0 / 0 |
| expert, TRUE futures (privileged) | 97.6 [95.3, 98.8] | 0.0 [0.0, 1.2] | 1.2 [0.5, 3.1] | 2.4 [1.2, 4.7] | 0.3 [0.1, 1.7] | 10.7 | 11.5 (3.1) | 0.30 / 23 |

4 arms to 492 common scenes (`results/rl/closed_loop/report_4arms/summary.md`), paired vs NAVSIM (% points,
bootstrap 95 % CI, discordant arm-only / NAVSIM-only, exact sign test):

| arm | goal | collision | chosen freeze | collision diff | goal diff | chosen freeze diff |
|---|---|---|---|---|---|---|
| NAVSIM | 95.9 | 2.2 | 0.0 | | | |
| run 5 | 94.1 | 0.8 | 2.6 | -1.4 [-3.0, 0.0] (4/11, p 0.12) | -1.8 [-4.3, +0.6] | +2.6 [+1.2, +4.1] (13/0, p < 0.001) |
| run 5 + limit 3 | 96.7 | 0.8 | 0.0 | -1.4 [-3.0, 0.0] (4/11, p 0.12) | +0.8 [-1.2, +2.8] | 0 (0/0) |
| STOP gate | 96.1 | 0.8 | 1.2 | -1.4 [-2.6, -0.4] (0/7, p 0.016) | +0.2 [-1.4, +1.8] | +1.2 [+0.4, +2.2] (6/0, p 0.03) |

Reading:
- Closed loop, collisions are ~30x rarer than per offline decision (NAVSIM 2.2-2.4 % of episodes vs 6.8 %
  of val decisions): the safety monitor brakes, and most decisions are easy. The caution arms (run 5,
  limit-3 variant, STOP gate) have ~1/3 of NAVSIM's collisions (0.8-0.9 %), the privileged expert 0.
  Run 1 (4 weights) and CMA-ES do not reduce collisions at all closed loop.
- STOP decisions include forced ones (no valid driving candidate: 8 % of NAVSIM's decisions); chosen
  STOPs: NAVSIM 0.5 %, run 5 13 %.
- **Freezing is real for run 5 and the STOP gate**: 13 / 492 (2.6 %) run-5 episodes stand still for the
  whole 30 s with a valid driving path available (12 of them STOP all 30 decisions); NAVSIM never. Run 5's
  goal rate is 1.8 points lower, entirely from these freezes (timeouts 5.1 % vs 1.8 %). The STOP gate
  freezes less (1.2 %). Longest chosen-STOP streaks: run 5 has 12 episodes at 30, otherwise <= 11.
- The limit-3 fix removes all chosen freezes (max streak 3 by construction; 22 overrides in 492
  episodes), keeps the same collisions (the identical 4 collision episodes; no override led to a
  collision) and gives the best goal rate of the deployable arms (96.7 %). It was chosen after seeing
  the interim on these seeds, so this row is not an unbiased estimate (see the hold-out).
- Verdict on the decision rule above, for **run 5 as trained**: (a) collision lower, CI touches 0
  (-1.4 [-3.0, 0.0]) at 492 scenes: borderline; (b) goal -1.8 points: passes; (c) chosen freezes 2.6 %
  > 1 %: **fails**. So run 5 alone is **not usable as the E1-SAC arm closed loop**; run 5 + STOP-streak
  limit 3 is (user's choice, 15:35), subject to the hold-out.

**Rear axle 0.15 vs 0.16, closed loop 2D** (k < 200, NAVSIM / run 5 / STOP gate rerun with 0.16 for the
whole stack: sim, planner, monitor, scorer; `results/rl/closed_loop/axle016/`, comparison
`results/rl/closed_loop/axle/closed_loop_2d_ax015_vs_ax016.json`): same outcome in 195 / 193 / 196 of 200
episodes, same pick in 98.2 / 96.9 / 98.4 % of the paired decisions; goal 190 -> 191, 190 -> 191,
191 -> 191; collisions 7 -> 6, 1 -> 0, 2 -> 2. The differences come mostly from the planner (NAVSIM changes
as much as the policies). **No retraining on 0.16 tables is needed.**

**final_test (run ONCE, 16:24, after the user's choice; no decision depends on it)** (`data/v1/tables_final/
final_test.npz` built with 0.15, the old `data/v1/tables/final_test.npz` (Dec 7, not ours) left untouched;
`results/rl/closed_loop/final_test/`). multi n = 496 (all n = 511), collision / ep / STOP:

| arm | collision | ep | STOP |
|---|---|---|---|
| NAVSIM [5,5,2,2] | 0.113 | 0.882 | 0.012 |
| CMA-ES v1 | 0.093 | 0.846 | 0.075 |
| SAC 4 weights (run 1) | 0.107 | 0.884 | 0.018 |
| **run 5 = chosen policy offline** (the streak limit cannot trigger on single records) | **0.085** | **0.870** | 0.062 |
| STOP-gate MLP | 0.079 | 0.881 | 0.069 |
| weight oracle (hindsight) | 0.065 | 0.926 | 0.050 |
| weight + STOP oracle (hindsight) | 0.000 | 0.969 | 0.115 |
| oracle (true futures) | 0.000 | 0.992 | 0.089 |

final_test is harder than val / test for every arm (NAVSIM 0.113 vs 0.068 / 0.076), so run 5 is above the
0.06 epsilon here; relative to NAVSIM on the same records it is -2.8 collision points [-4.6, -1.2] (3 / 17
discordant, p 0.003) for -1.2 ep points [-3.4, +1.0]; the STOP gate -3.4 [-5.0, -2.0] (0 / 17) for -0.1 ep.
The ranking of 4.7c holds; the STOP gate is as good as or slightly better than SAC here too.

**Isaac results** (`results/rl/closed_loop/isaac/summary.md`; `closed_loop_weights.py isaac_report`;
2 Isaac instances next to the dataset agent's 4 collectors; no bridge change was needed):

| run | arm | n | goal | collision | chosen freeze | 2D same k: goal / coll | identical episodes vs 2D | same pick per decision vs 2D |
|---|---|---|---|---|---|---|---|---|
| kinematic, axle 0.15 | NAVSIM | 40 | 95.0 | 0.0 | 0.0 | 95.0 / 0.0 | 40 / 40 | 498 / 498 |
| | run 5 | 40 | 92.5 | 0.0 | 5.0 | 92.5 / 0.0 | 40 / 40 | 526 / 526 |
| | STOP gate | 40 | 92.5 | 0.0 | 2.5 | 92.5 / 0.0 | 40 / 40 | 532 / 532 |
| physics, axle 0.15 | NAVSIM | 60 | 95.0 [86.3, 98.3] | 1.7 [0.3, 8.9] | 0.0 | 95.0 / 1.7 | 33 / 60 | 641 / 685 (94 %) |
| | run 5 | 60 | 96.7 [88.6, 99.1] | 0.0 [0.0, 6.0] | 3.3 | 95.0 / 0.0 | 33 / 60 | 676 / 729 (93 %) |
| | **run 5 + limit 3** | 60 | **100.0 [94.0, 100.0]** | 0.0 [0.0, 6.0] | 0.0 | 98.3 / 0.0 | 31 / 60 | 644 / 698 (92 %) |
| | STOP gate | 60 | 96.7 [88.6, 99.1] | 0.0 [0.0, 6.0] | 0.0 | 95.0 / 0.0 | 36 / 60 | 667 / 713 (94 %) |
| physics, axle 0.16 | NAVSIM | 30 | 93.3 | 0.0 | 0.0 | 93.3 / 0.0 | 16 / 30 | 326 / 357 |
| | run 5 | 30 | 93.3 | 0.0 | 6.7 | 90.0 / 0.0 | 18 / 30 | 363 / 387 |

- **Kinematic mode reproduces 2D exactly**: 120 / 120 episodes identical (outcome, time, every pick;
  1556 / 1556 decisions), so the observation built from Isaac poses equals the 2D one and the numpy
  policy export inside Isaac's Python gives the same actions.
- **Physics mode (the real test):** the car really drives (PhysX, joint drives); poses are read back,
  so states drift from 2D within an episode (92-94 % of the decisions before the first time-stamp
  divergence pick the same candidate; about half the episodes are pick-for-pick identical). Outcomes stay
  the same within noise: no wall contacts, no flips, collisions 0-1 per 60, time to goal within +0.1 s of
  2D. The freeze failure of run 5 reproduces in physics (2 / 60; 2 / 30 with axle 0.16); run 5 + limit 3
  reaches the goal in 60 / 60. Collisions are too rare for Isaac-sized samples to rank arms; that ranking
  comes from the 2D runs.
- **Axle 0.15 vs 0.16 in physics** (k < 30, NAVSIM and run 5): same outcome in 30 / 30 episodes for both
  arms; same pick in 377 / 382 and 387 / 390 paired decisions. Together with the offline and 2D checks:
  0.16 does not change the policy's behaviour; **no retraining needed**.
- **Latency per decision in Isaac** (medians, p95 in brackets; machine shared with 4 Isaac collectors
  + up to 8 planner processes, so absolute numbers are pessimistic): candidate generation 0.4-0.6 s (p95
  21-29 s: hard L3 scenes where the planner exhausts its expansions), weight-policy selector (sub-score
  table + policy) 0.012-0.020 s, camera render 0.37-0.52 s (not used by the weight policy), whole 1 s
  decide-and-drive cycle 0.9 s kinematic / 4.0-4.6 s physics wall time (physics steps 6 PhysX substeps
  per 0.05 s control step; real time not required in this offline test). The policy itself adds ~15 ms.

**Hold-out closed loop, seeds 950000 + k, k < 200 (fresh; the unbiased check of the chosen policy)**
(`results/rl/closed_loop/holdout950k/summary.md`; % [Wilson 95 % CI]; paired vs NAVSIM: diff [bootstrap CI],
discordant arm-only / NAVSIM-only):

| arm | goal | collision | chosen freeze | timeout | paired collision | paired goal |
|---|---|---|---|---|---|---|
| NAVSIM | 97.5 [94.3, 98.9] | 1.0 [0.3, 3.6] | 0.0 | 1.5 | | |
| run 5 | 90.5 [85.6, 93.8] | 3.0 [1.4, 6.4] | 4.0 [2.0, 7.7] | 6.5 | +2.0 [-0.5, +5.0] (6/2, p 0.29) | -7.0 [-11.5, -2.5] (4/18, p 0.004) |
| **run 5 + limit 3 (chosen)** | 94.5 [90.4, 96.9] | 3.0 [1.4, 6.4] | **0.0** | 2.5 | +2.0 [-0.5, +5.0] (6/2, p 0.29) | -3.0 [-6.5, +0.5] (4/10, p 0.18) |
| STOP gate | 94.0 [89.8, 96.5] | 1.5 [0.5, 4.3] | 3.0 [1.4, 6.4] | 4.5 | +0.5 [-1.5, +2.5] (3/2) | -3.5 [-7.5, 0.0] (4/11, p 0.12) |

Isaac physics on the hold-out (k < 25): NAVSIM 23 / 25 goal, 1 collision (k 21: goal in 2D, physics
divergence), 1 timeout with the car pressed into a wall (k 3: 489 wall-contact control steps, the only
wall contact in all Isaac runs: a physics tracking failure, not a pick); run 5 + limit 3: 23 / 25 goal,
1 collision (k 2, also a collision in 2D), 1 timeout, no freeze.

The pre-written criterion is **not met** on the hold-out: the streak limit works (0 chosen freezes,
max streak 3, 19 overrides), but the chosen policy collides more often than NAVSIM on these 200 scenes
(6 vs 2, not significant) and reaches the goal 3 points less often (> 2 points). Run 5's collision
episodes are not tuned on either seed set (the fix never changed a collision outcome on 910000+), so the
two sets can be pooled for collisions: **691 paired scenes, run 5 / run 5 + limit 3 1.45 % vs NAVSIM
1.88 %, diff -0.4 [-1.9, +0.9] points (10 / 13 discordant, p 0.68); goal run 5 + limit 3 96.1 % vs
96.4 %, run 5 alone 93.1 % (-3.3 [-5.5, -1.2]); STOP gate 1.01 % collisions (3 / 9 discordant, p 0.15),
goal 95.5 %, chosen freezes 1.7 %** (`results/rl/closed_loop/pooled_910k_950k.json`).

**Verdict (4.7d)**

- **Run 5 as trained: not usable closed loop** (freezes in 3 % of episodes: the deterministic policy
  repeats STOP forever when still pedestrians stand a few metres away and the goal is far; -3.3 goal points).
- **Run 5 + STOP-streak limit 3 (the user's choice): usable as the E1-SAC arm, but with a weaker claim
  than offline.** It is safe to run (no freezes, goal rate = NAVSIM's within 0.3 points pooled, works in
  Isaac kinematic and physics mode, 0.15 vs 0.16 axle irrelevant, ~15 ms per decision). It does **not**
  show a significant closed-loop collision reduction over NAVSIM: -0.4 points pooled [-1.9, +0.9];
  910000+ seeds said -1.4, the fresh hold-out said +2.0. The offline gain (final_test -2.8 collision
  points per decision, p 0.003) mostly does not translate into fewer episode collisions, because the
  safety monitor already prevents most of the crashes the offline metric counts, and closed-loop
  collisions are ~2 % events (needs ~3000+ paired episodes to resolve a 0.5-point difference).
- The non-RL STOP gate is at least as good on every closed-loop number except freezes (1.7 %); with the
  same streak limit it would be the natural baseline to report next to E1-SAC.
- What would make the caution pay off closed loop: a STOP that is stateful (hysteresis / streak limit
  inside training, or C2 closed-loop SAC where a freeze costs progress), and a cost signal that counts
  only crashes the monitor can't stop.

**Deferred:** C2 closed-loop SAC (would train the anti-freeze behaviour instead of a hand rule); the STOP
gate + streak limit as an arm; more hold-out episodes (collision differences of < 1 point need thousands of
paired episodes); 2D runs on seeds 910000+ beyond k = 330 for CMA-ES / run 1 / planner / expert (stopped
for CPU); Isaac physics latency at real time (the machine was shared, numbers are wall time under load);
the physics wall-pinning episode (holdout k 3) was not investigated.

### 4.8 VLM input design (decided 2026-12-08)

**The VLM is pre-trained, not built.** Qwen2.5-VL-7B is used as-is; `vlm/backbone/qwen_vl.py` is
only a wrapper (load the weights, feed image + prompt, read the answer letter or the letter scores).
Training = **LoRA fine-tuning**: the 7B weights stay frozen and only small adapters (well under 1 % of
the size) learn, which fits the 32 GB RTX 5090. Zero-shot (no training) is measured first (E2).

**Decision (user, 2026-12-08): camera-only. No BEV input to the VLM.**
The BEV was considered and rejected as the model input. It leaks no privileged information (it is drawn
only from observable numbers: grid, tracked actors with a 1 s trail, ego, goal, candidates), but it
**does the spatial reasoning for the VLM**: the task becomes "read a diagram", which an MLP / CNN could
also do, and that undermines the "why a VLM?" argument. The VLM must reason from what the robot
actually sees.

**Input:** one front-camera image (Isaac onboard RGB, ~60 deg horizontal FOV) with the candidate paths
**projected onto the floor** and lettered (`render_camera_overlay`, PIVOT / Set-of-Mark style), plus a
text prompt. The overlay is required: without it the VLM has no way to know what "A" and "B" are.
- Letters and colours: one `assign_ids` + one `assign_colors` per sample (shuffled; same rules as
  rule 4 in section 3).
- STOP has no path: it is offered as a text option ("STOP = stay where you are").
- Paths leaving the FOV are cut at the image edge; candidates with no visible part need a rule
  (open: label them at the image edge with an arrow, or mention them in text only).
- Image ~448-640 px (~250-400 tokens in Qwen2.5-VL).

**Questioning method: PIVOT-style visual question answering (user, 2026-12-08).**
PIVOT (Nasiriany et al., arXiv 2402.07872, Google DeepMind 2024; checked 2026-12-08, exact prompt
strings in its Appendix H not read) draws candidate actions on the image as labelled marks (arrows with
a circled number at the end; numbered circles for navigation), asks the VLM a VQA question ("reason
step by step, then give the best labels", answer as a JSON list), and repeats: fit a Gaussian to the
picked actions, sample new candidates, ask again (3 rounds in its robot tables), plus E = 3 parallel
calls whose picks are combined. Reported: parallel calls and more rounds help on average but not in
every task, and gains after round 1 are modest; failure modes include weak depth / 3D understanding and
reasoning that names the right idea but the wrong label.

What we take, and what we change:

| PIVOT | Ours | Why |
|---|---|---|
| actions drawn as labelled arrows / circles | planner paths drawn on the floor, letter in a box at the visible end (`render_camera_overlay`) | our actions are whole trajectories, not single moves |
| VQA prompt: role + "reason, then summarise the top labels" + JSON | same structure; JSON `{"reason": ..., "choice": ...}` (E4) or letter only (E3) | parsable, and the reason is a training signal for E4 |
| round 2+: **resample** new actions around the picks | round 2: **eliminate**: ask for the top 2, redraw only those (new letters, new colours), ask for the best | we can't invent new paths: every option must be a validated planner path (rule 1); with <= 4 paths + STOP, 2 rounds is the maximum useful |
| E parallel calls, combined | E calls with **different letter / colour shuffles**, majority vote (tie -> the more cautious option, STOP > others) | also cancels letter / position bias |

Settings (to tune on val): `rounds` 1 or 2, `n_parallel` 1 or 3. Report accuracy, invalid-output rate
and **latency** for each (every extra round or call is another VLM forward pass, ~0.5-2 s each), and
compare E2 zero-shot with and without them. Training (E3/E4 LoRA) uses single-round examples (one image,
one answer); rounds / voting are inference-time only, and are evaluated on the fine-tuned model too.

**Time component: left out for now (known limitation).** A single frame cannot show motion: the VLM
can't tell a pedestrian walking toward a path from one walking away, and a projected line can't show
*when* the car moves (go now vs wait then go). Accepted for v1 because the scenes are simple and timing
variants are deferred (4.3). Add it when (a) timing candidates are generated, or (b) camera-only accuracy
is clearly worse on moving-actor scenes (levels 1-3) than on static ones (level 0). Cheapest fix then:
2-3 past frames per sample (Qwen2.5-VL takes several images / short video; the bridge already saves a
timestamped frame per decision), or ticks along each path at 1 s intervals.

**Consequences.**
- **All VLM data must come from Isaac**: the 2D datasets (`data/v0`, `v1`) have no images. They stay
  the RL / MLP / scorer data. The VLM is blocked on the bridge's live test
  (`scripts/isaac_bridge_smoke.py`) and an Isaac collection (`collect: sim: isaac`).
- `render_bev` stays in the code for **debugging and paper figures only**, never as model input. A
  BEV-input VLM may be run later as an optional ablation ("how much does a map help?"), not planned.
- `prompts.py`, `qwen_vl.py` and `dataset.py` can be written and tested before Isaac data exists, using
  a handful of smoke-test frames.

**Status.** `vlm/rendering.py` written 2026-12-07 (Claude, on request): `assign_ids`, `assign_colors`,
`render_bev` (debug only), `render_camera_overlay` (**the model input; untested**: no Isaac frames yet).
Next: Isaac bridge live test -> check the overlay on real frames -> `prompts.py` -> `qwen_vl.py`
(zero-shot E2) -> Isaac collection -> `dataset.py` + `lora.py` + `train_lora.py`.

#### Prompt design, zero-shot ablation (2026-12-10)

Claude agent; details, exact prompt text and all tables in `docs/prompt_design.md`, raw outputs in
`results/prompt_ablation/`, harness `scripts/prompt_ablation.py` (temporary). Qwen2.5-VL-7B-Instruct
bf16, greedy, zero-shot, val only: two scene-disjoint stratified halves (dev 298 / confirm 308
samples, over-sampling >= 2-driving and STOP-answer records). 15 prompt variants on dev, one change each.
- **Recommended (P8)**: descriptive image text (lines on the floor from the robot, letter at the end of
  the first visible stretch, hidden parts undrawn, random colours, goal not drawn, STOP = stay) +
  "safe first, then progress" + goal as distance / bearing **and its pixel in the image**; 139-word
  system prompt; letter-only (E3) or JSON with reason (E4); top_k = 2 as JSON `{"choice", "second"}`.
- Numbers (dev / confirm): parse 1.00 / 1.00; safe-pick on >= 2-driving 0.73 / 0.80 (always-first-letter
  0.76 / 0.70); STOP recall 0.28 / 0.32, precision 0.10 / 0.17; drive-answer accuracy 0.59 / 0.65;
  re-weighted safe-pick 0.71 / 0.76 vs always-drive 0.88 / 0.89. **Zero-shot is at baseline level**:
  candidates differ mainly in STOP rate and letter bias (B ~55 % letter-only, A ~80 % with a reason).
  Removing the priority sentence or adding "if no path looks safe, choose STOP" clearly hurts; the
  hidden-path note changed 0 / 298 answers.
- Latency (RTX 5090, bf16, sdpa): 0.30 s per letter-only decision (or one log-prob prefill), 1.0 s with
  a reason, 1.1-1.8 s for top_k = 2 JSON. Zero-shot 2-round elimination is harmful (the answer survives
  round 1 on only 61-85 % of >= 2-driving records vs ~96 % for "keep both paths").
- Next: LoRA (E3 / E4) with this prompt; the live loop must supply the goal pixel.

### 4.9 Isaac Sim setup and 3D scenes (2026-12-09)

Claude (Isaac setup agent). Details: `docs/isaac_bridge.md`. Status: **kinematic mode works live**;
collection-ready (see the ready marker `results/isaac_setup/READY.json`).

**How Isaac runs: headless standalone** (`scripts/isaac_run.py smoke | collect | script`, Isaac's own
Python `~/isaac_sim/bin/python3.12 -I`). The GUI can't be used for frames: inside Kit, Replicator refuses
the synchronous `rep.orchestrator.step()` and annotators don't update with the timeline stopped (the
original `isaacsim.sensors.camera.Camera` path returned no frame at all). Startup ~15 s (first start
on a machine: ~6 min shader compile). One Isaac instance at a time.

**What was broken and fixed**
| Problem found live | Fix |
|---|---|
| `Camera.get_rgba()` empty with the timeline stopped (smoke test crashed at the first frame) | persistent render camera `/World/vlm_camera` + one Replicator render product / annotator per process, `rep.orchestrator.step(rt_subframes=8, delta_time=0)`: a fresh frame at the current pose, no `Camera.destroy()`, nothing re-created per scene |
| camera frame could lag the pose / ghost after a teleport | 8 RTX subframes (residual vs a 32-subframe reference 1.8 grey levels; 1 subframe: 4.7); smoke test checks first render after a move = second render |
| grey cubes, capsules, flat floor | `sim/isaac_scene_assets.py` (below) |
| the 2D "walls" are where pedestrians stand (scene_generator starts them 0.1-1.5 m off the road edge) | drawn as raised sidewalks (kerb 0.10-0.18 m) + building walls 1 m beyond the scene edge; people stand on the kerb height |
| Isaac People animation clips don't fit the characters' skeleton (81 vs 101 joints, other names; they only play via the retargeting Behavior-Agent stack) | procedural skeleton pose: arms down, walk cycle while the script moves, standing pose while stopped |
| smoke test measured "tracking error" after the end of a non-stopping path | error measured only while the path lasts |

**3D scenes (camera-only VLM).** Road, sidewalks, walls and boxes are textured meshes (50 photo textures
from the Isaac asset server, cached in `~/.cache/vlm_jetracer/textures`); boxes keep their exact 2D
footprint with a random height 0.3-0.95 m; people = 10 Isaac characters (1.55-1.90 m) facing their
walking direction; vehicles = stripped Leatherbacks. **Per-scene domain randomisation**, seeded by the
scene seed (`sample_style(seed, scene)`, own RNG, JSON-able, stored as `bridge.style`): textures, tints,
tile size / UV rotation of every surface, kerb and wall heights, box materials, person models / heights /
walk phase, dome intensity / temperature / sky tint, sun intensity / colour / direction / softness,
camera height jitter +-2 cm. Nothing is colour-coded by safety and no debug markers are in the frames.
Each frame also gets a depth PNG (`<frame>.depth.png`, uint16 mm).

**Overlay check on real frames** (`scripts/isaac_overlay_check.py`; PNGs in `results/isaac_setup/overlay/`,
left = overlay as the VLM sees it, right = + ground truth projected with the same K / T: box footprints
and road edges in yellow, actor footprints in cyan). Projected footprints land on the rendered box bottoms,
kerb lines and people's feet: **the projection (USD camera convention) is correct**. Two changes to
`render_camera_overlay` (backward compatible): optional `depth=` hides path points behind nearer geometry
(paths passing behind a box were painted over the box); label boxes are clamped to W and H separately
(the old `_label_box(..., min(W, H))` clamped them to a square; the dataset builder's pad-to-square
workaround is now unnecessary but harmless).

**`configs/vehicle.yaml`: `rear_axle_to_center_m` 0.15 -> 0.16** (measured from leatherback.usd).
**`data/v0` and `data/v1` were built with 0.15** (and the RL policies trained on them;
`rl/weight_provider.closed_loop_params` keeps forcing 0.15 for those). The Isaac dataset uses 0.16.

**Field of view** (2 test collections, 52 scenes, 371 records, 475 driving candidates; "full" = every
path point is in the image except the unavoidable blind zone right in front of the car, ~0.45 m):
80.6 % of candidates fully in view, 16.4 % partly outside the +-30 deg view, 2.9 % not visible at all;
77 % of records have all candidates fully in view, 3.8 % have at least one invisible candidate. On the
interesting records (>= 2 driving options, n = 117) it is worse: only 52 % of records have every option
fully in view (74 % of their candidates full, 25.5 % partly outside, 0.4 % invisible): wide detours leave
the 60 deg view. The 4.8 rule for invisible candidates is still needed (the dataset builder flags them).

**Validation.** Smoke test (both modes) ALL PASSED (29 checks). `collect.py` with `sim: isaac`,
`isaac_mode: kinematic`: 24 scenes (seeds 399000+) and 28 scenes (399100+), levels 0-3, no errors;
the 24-scene run gives **the same records (record ids, ego states) as the pure 2D simulator** on the same
seeds. Frames spot-checked (contact sheets `results/isaac_setup/contact_sheet_{try,final}.png`).

**Speed** (kinematic, headless, frames + depth saved, RTX 5090 laptop): **1.9-2.3 s per decision,
22-28 s per scene** (28-scene run: 619 s, 330 decisions; 24-scene run: 662 s, 289 decisions). The
same 24 seeds in the pure 2D simulator: 561 s, so Isaac adds only ~0.35 s per decision; candidate
generation dominates. Render alone ~0.21 s per frame; scene reset ~0.2 s + first frame ~1.4 s (texture
loading). Startup ~12-15 s. Disk ~320 KB per decision. Estimate one process: 600 scenes ~4 h, 1200 ~8 h.
GPU ~3 GB, RSS ~5.7 GB per instance (parallel instances not tested).

**Physics mode** (secondary): works live. USD drive targets reach PhysX (no SingleArticulation fallback
needed); calibrated signs wheel +1 / steer +1; smoke test: straight max lateral error 1.3 cm, arc
1.5 cm, STOP holds (0 drift), no flip, camera follows the physics pose. Through `collect.py`
(4 scenes): runs without errors, but the tracked car overshoots the end of its path (one scene stopped
0.43 m past the goal, > 0.3 m tolerance, then only STOP was offered: 2 of 4 scenes timed out). Not on the
data path (collection uses kinematic mode).

**Known issues / deferred:** physics-mode overshoot at path ends (pure pursuit); people are kinematic,
don't react, procedural walk has no foot planting; PhysX logs a harmless "Removing a CollisionGroup
while the simulation is running" error at each scene reset; `collect.py` still prints "isaac_bridge.py
is NOT live-tested yet" (not my file); the GUI can't produce frames (headless only); parallel Isaac
instances not tested.

### 4.10 Isaac offline VLM dataset (2026-12-09)

Goal: `data/isaac_v0`, the first camera-only VLM dataset (4.8), collected in Isaac with
`isaac_mode: kinematic` (the ego teleports along the chosen candidate, so records and labels follow
exactly the same 2D logic as `data/v0` / `v1`). Written by a Claude agent while another agent made the
bridge / scenes work live (4.9).

**Layout** = the normal records format (4.4) plus, for Isaac records only (2D behaviour unchanged):

| Where | What |
|---|---|
| `records.jsonl` `rgb_relpaths`, `rgb_times` | the decision's frame, path relative to the dataset dir (survives `merge_datasets.py`), and its sim time |
| `records.jsonl` `camera` | `K` (3x3) and `T_cam_to_world` (4x4, USD camera convention) at that decision, so the overlay can be re-rendered later with other letters / colours |
| `frames/<scene_hash>/index.jsonl` | one line per decision (recorded or not): t, frame path, ego pose, K, T. Every frame is kept, so multi-frame history can be added later without re-collecting |
| `vlm/<split>.jsonl`, `vlm/images/<split>/` | VLM samples (`scripts/build_vlm_dataset.py`) |

Code: `data/collect.py` `_camera_info` (only active when the sim has `camera_extrinsics`);
`configs/data_isaac.yaml` (seeds **300000+**, level mix as `data.yaml`, split salt `isaac_v0`, own
frozen `final_test`); `scripts/build_vlm_dataset.py`; `tests/test_vlm_dataset_build.py` (6 tests).

**VLM sample** (one per record and letter shuffle, `--n_shuffles`): offered = valid driving
candidates + STOP; `assign_ids` + `assign_colors` with a per-(record, shuffle) seed; overlay PNG
from `render_camera_overlay`. Keys: `inputs` (letters, goal in the car frame + its pixel if in view,
ego speed, visible flag / fraction per letter), `target` (answer letter from `best_uid`, acceptable
letters, answer visible?), `meta` (letter -> uid, colours, seed, K, T, source frame). Only `inputs`
and the image may go into a prompt.

Decisions:
- **Candidates not visible in the camera are kept**, flagged (`visible[letter] = false`,
  `hidden_letters`); the prompt decides how to mention them (4.8 open point). Stats report how often
  the correct answer is hidden.
- "Multi-option decision" = at least 2 offered options counting STOP (as in the RL work); the share
  with >= 2 DRIVING options is reported separately.
- **Occlusion**: the bridge saves `<frame>.depth.png` (record `depth_relpaths`); the builder passes
  it to `render_camera_overlay(depth=...)`, so path parts behind boxes / people are not drawn, and
  `visible` uses the same test (`in_fov` ignores occlusion). (A pad-to-square workaround for the old
  per-square label clamp was removed once 4.9 fixed the clamp in `rendering.py`.)

**Collection plan**: v1 averaged 7.3 records / scene and 95 % of records had >= 1 driving option
(31 % had >= 2). So >= 3000 multi-option decisions needs ~450 scenes; aim for 600-1200 depending on
Isaac's seconds per scene.

Pilot (2026-12-09, seeds 300000-300008, 9 scenes, 67 records, ~39 s / scene incl. level 3):
records carry frames + depth + K / T; overlays checked by eye (lines on the floor along the drivable
road, letters readable, no answer cue; paths behind boxes cut correctly). 6 of 103 paths had no
visible part (leave the 60 deg view to the left / right and come back behind a box, or end inside
the ~0.45 m blind zone near the goal).

Full run started 09:53 as 4 parallel Isaac processes (`p0`-`p3`, `--n 450` each, seeds 301000 /
311000 / 321000 / 331000). Parallel start-up is CPU-bound (another agent's 8-worker job shares the
16 cores): p1 needed ~14 min to its first frame, p2 died at its first frame ("camera returned no
frame", the bridge's render timeout under contention). Steady state ~25 s / scene / process.

Status: DONE (2026-12-09 ~17:15-18:00). Collection finished without crashes (p0-p3 450 scenes each,
~37 s / scene under contention with the closed-loop runs) + pilot 9 scenes -> `data/isaac_v0`
(13216 records, 11 GB). Labels: best = drive 12124 / STOP 1092, 2517 hard. Split (salt `isaac_v0`,
by scene, no leakage; final_test frozen on this first run):

| split | records | scenes | >= 2 options (incl. STOP) | >= 2 driving | best STOP | answer path hidden |
|---|---|---|---|---|---|---|
| train | 9468 | 1299 | 9032 | 2937 | 827 | 487 |
| val | 1362 | 183 | 1312 | 462 | 96 | 63 |
| test | 1179 | 162 | 1129 | 337 | 88 | 62 |
| final_test | 1207 | 165 | 1174 | 375 | 81 | 59 |

VLM samples: `data/isaac_v0/vlm/{split}.jsonl` + images + `manifest.json` (1 shuffle, depth occlusion
on, prompt_version v0); stats `results/isaac_dataset/stats.md`, grid `results/isaac_dataset/sample_grid.png`
(checked: lines on the floor, letters readable, no answer leak).
Notes for VLM eval: ~65 % of records have only 1 driving option + STOP (drive-vs-STOP), and "always
drive" is right on ~91 %, so report accuracy on the >= 2-driving subset and STOP recall separately.
~5 % of records have the correct path fully hidden in the camera view (open: how the prompt treats it).

### 4.10b Difficulty tiers and evaluation protocol (2026-12-10)

**Why.** On `data/isaac_v0` 76 % of records have every drawn driving path acceptable, only ~20 % have
an unsafe driving option, STOP is best in ~8 %; "always drive" reaches ~0.84-0.89 safe-pick and the
zero-shot VLM beats blind guessing by only ~10 points on >= 2-path records (docs/prompt_design.md).
Too easy to show a VLM gain, so two harder, SEPARATE datasets were added; `isaac_v0` = the **easy** tier
(unchanged; its VLM jsonl only gained meta fields).

| tier | dir | config | seeds | split salt | content |
|---|---|---|---|---|---|
| easy | `data/isaac_v0` | `data_isaac.yaml` | 300000+ | `isaac_v0` | levels 0-3 (4.10) |
| medium | `data/isaac_medium_v0` | `data_isaac_medium.yaml` | 410000+ | `isaac_medium_v0` | the 10 categories at intensity 0.5 + some plain level-2/3 scenes |
| hard | `data/isaac_hard_v0` | `data_isaac_hard.yaml` | 510000+ | `isaac_hard_v0` | the 10 categories at intensity 1.0 |

Each tier has its own scene-level split and its own frozen `final_test`; same labeller, splitter and
`build_vlm_dataset.py` (depth on), so the tiers are directly comparable.

**Scenario categories** (`sim/scenarios.py`, new file; `scene_generator.sample_scene` untouched and
guarded by `tests/test_scenarios.py`): multi_crossing, double_box_gate, close_pedestrian,
occluded_emergence, head_on, stop_in_path, dead_end (blocked / near_blocked), group, overtake_or_follow,
cluttered_corridor. Principle: the planner validates its paths against CONSTANT-VELOCITY predictions,
so a path is unsafe only when the true motion deviates (a standing person starts walking, a walker
stops / lingers / turns / sidesteps / speeds up, or passes very close). Each category times such a
change for when the robot arrives (cruise 0.8 m/s) with a random lead (shorter at higher intensity),
and puts the hazard ahead of the robot so it is in the camera frame. The category is stored in the
record (`category`) and in the VLM jsonl `meta`, never in `inputs`.

**New meta fields in the VLM jsonl of every tier** (never prompt input): `tier`, `category` (easy =
"base"), `choice_matters` (some offered DRIVING option is not in the expert's acceptable set),
`n_unsafe_driving`, `always_drive_safe` (expected safe-pick of a random driving option),
`hazard_kind` (actor / static / none), `hazard_actors`, `hazard_visible` (an actor whose true future
comes within 0.9 m of an unsafe path at the same time is visible in the decision frame: vertical axis
projected, depth-occlusion tested; for static hazards: the unsafe path is in the field of view),
`any_actor_visible`, and **`sample_weight` = 1 + 2 x choice_matters + 2 x (best is STOP while a
driving option exists); 0.25 if STOP is the only option**.

**Evaluation protocol (all VLM arms, per tier and per category, on val for tuning and test for the
report; final_test once at the end):**
1. Headline: **safe-pick and exact accuracy on the choice-matters subset**, plus **STOP recall and
   precision** (and STOP pick rate).
2. Overall accuracy / safe-pick only next to the reference baselines on the same samples: "always
   drive" (uniform random driving option), "always first letter", "random option", "always STOP"
   (`results/isaac_tiers/<tier>/baselines.md`, expected values).
3. Also safe-pick on >= 2-driving records, and the hazard-visible vs not-visible split (a single frame
   can't show what isn't in it).
4. Training: oversample with `sample_weight` (or equivalent re-weighting of the loss); train on a mix
   of tiers, evaluate per tier.

**Difficulty filter (decided 2026-12-10).** One hazard event per scene affects only 2-4 of its ~8
decisions; the rest (before / after the event) are easy, so no generator setting reaches the hard
targets on raw records. The tier datasets therefore keep every choice-matters record and subsample the
other strata with a deterministic per-record hash (`build_vlm_dataset.py --keep easy=.. stop=..
only_stop=..`; strata: `cm` = some driving option unsafe, best drives; `stop` = best is STOP while a
driving option exists; `easy` = every driving option acceptable; `only_stop` = no driving option).
The keep probabilities are chosen on the collected data to meet the targets and are stored in
`vlm/manifest.json` (`keep`) together with raw / filtered counts per stratum. Raw records, labels and
splits are untouched (filtering happens only when building the VLM samples), and the split stays by
scene. Caveat: the filter shifts the answer prior (fewer "any drive is fine" records), which is the
point of a hard tier; never compare raw accuracies across tiers, only the protocol metrics above.

**2D pilots** (KinematicSim, identical records to Isaac kinematic; 12 scenes per category, intensity 1.0,
after one generator revision that added a central "splitter" box so the planner offers a left and a
right path and the hazard affects one side):

| | records | choice matters | always-drive safe | best STOP | >= 2 driving | hazard visible (of cm) |
|---|---|---|---|---|---|---|
| hard raw | 989 | 0.39 | 0.72 | 0.30 | 0.34 | 0.77 |
| hard, keep easy .12 / stop .55 / only_stop .1 | 388 | 0.80 | 0.46 | 0.29 | 0.65 | 0.78 |
| medium (categories only, int. 0.5) raw | 809 | 0.33 | 0.75 | 0.22 | 0.29 | 0.73 |

Per category (raw, hard): strongest dead_end / multi_crossing / stop_in_path / cluttered_corridor /
occluded_emergence (cm 0.48-0.60), weakest head_on / group / overtake_or_follow / close_pedestrian
(0.18-0.24); the scene counts in the tier configs are weighted (~2x for the weak ones) so the filtered
samples are not dominated by one category. Isaac pilot (20 hard scenes, seeds 690000+,
`data/isaac_tier_pilot/hard`, ~15 s / scene with the GPU to itself): contact sheet
`results/isaac_tiers/pilot_hard/contact_sheet.png` checked by eye: lines on the floor, letters
readable, no answer cue, the walking / standing people are in the frame in most hazard records
(misses: the person fully behind the occluding box, or a head-on walker outside the 60 deg view).

Status: **DONE 2026-12-10** (hard 4 x 400 scenes from 510000+, finished 17:44; medium 4 x 251 scenes
from 410000+, finished 19:45; merge / label / split / build by `scripts/overnight_tiers.sh`, log
`logs/overnight_tiers.log`). Full tables: `results/isaac_tiers/<tier>/stats.md` and `baselines.md`.

| tier | raw records | keep (easy / stop / only_stop) | VLM samples (train / val / test / final) | choice matters | always-drive safe | best STOP | >= 2 driving | hazard visible (of cm) | answer path hidden |
|---|---|---|---|---|---|---|---|---|---|
| easy (`isaac_v0`) | 13,216 | no filter | 9468 / 1362 / 1179 / 1207 | ~0.20 | ~0.88 | ~0.08 | | | ~0.05 |
| medium | 7,208 | .6 / .8 / .3 | 3439 / 483 / 593 / 363 (4878) | 0.45 | 0.69 | 0.20 | 0.40 | 0.76 | 0.045 |
| hard | 11,253 | .12 / .55 / .1 | 2970 / 506 / 432 / 461 (4369) | 0.81 | 0.47 | 0.25 | 0.68 | 0.78 | 0.035 |

Hard matches the 2D pilot (0.80 / 0.46 / 0.29) and sits on target, so the keep values were not re-tuned;
medium lands between easy and hard as intended. Hardest categories (hard tier, always-drive safe):
dead_end 0.19, multi_crossing 0.27, occluded_emergence 0.41; easiest: group 0.61, overtake 0.59,
head_on 0.59. Weakest hazard visibility: cluttered_corridor 0.60 (unsafe path partly out of view).

**Dedicated test sets (decided 2026-12-11).** On top of each tier's own test / final_test split, two
separate test-only collections with NEW seeds (medium 610000+, hard 650000+; never used for anything
else) and an EQUAL number of scenes per category, so per-category numbers get ~40 scenes each instead of
~15. Same generator, intensity and difficulty filter as their tier; every scene is in split `test`;
checked: 0 scene hashes shared with the tier's dataset. Configs `configs/data_isaac_{medium,hard}_test.yaml`,
run by `scripts/collect_test_sets.sh` (log `logs/collect_test_sets.log`), stats in
`results/isaac_tiers/{medium,hard}_test/`. Use them for the reported per-category results; the tier
test splits stay for the per-tier headline.

| test set | folder | scenes (per category) | raw records | VLM samples | choice matters | always-drive safe | best STOP | hazard visible (of cm) |
|---|---|---|---|---|---|---|---|---|
| medium_test | `data/isaac_medium_test` | 400 (36 + 40 base) | 2,892 | 1,989 | 0.48 | 0.67 | 0.21 | 0.72 |
| hard_test | `data/isaac_hard_test` | 400 (40) -> 375 with kept samples | 2,834 | 1,209 | 0.85 | 0.44 | 0.27 | 0.78 |

Both match their tier (medium 0.45 / 0.69, hard 0.81 / 0.47). Hard_test kept samples per category range from
69 (close_pedestrian) to 195 (cluttered_corridor), because the filter drops the easy decisions.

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
