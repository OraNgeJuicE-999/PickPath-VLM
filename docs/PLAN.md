# VLM Trajectory Selection with Hybrid Space-Time A* — Build Plan

Legend: **[YOU]** = you implement it yourself (template only) · **[REUSE]** = port or wrap from `jetracer_nav`.

---

## 1. System at a glance

```
                 ┌──────────────────────── Isaac Sim (sim/) ───────────────────────┐
                 │  RGB camera   lidar/depth   ego pose+speed   actor poses (GT)    │
                 └──────┬────────────┬──────────────┬────────────────┬─────────────┘
                        │            │              │                │ (GT: labels only,
                        │            ▼              │                │  never model input)
                        │   ┌─────────────────┐     │                ▼
                        │   │ local occupancy │     │      ┌──────────────────┐
                        │   │ grid (from lidar)│    │      │ expert scorer    │
                        │   └────────┬────────┘     │      │ (true future)    │
                        │            │              │      └────────┬─────────┘
                        │            ▼              ▼               │
                        │   ┌──────────────────────────────┐        │
                        │   │ dynamic-obstacle predictor   │        │
                        │   │ (observable history only)    │        │
                        │   └────────┬─────────────────────┘        │
                        │            ▼                              │
                        │   ┌──────────────────────────────┐        │
                        │   │ [YOU] Hybrid Space-Time A*   │        │
                        │   │  + candidate diversifier     │──► K candidates + STOP
                        │   └────────┬─────────────────────┘        │
                        │            ▼                              ▼
                        │   ┌──────────────────────────────┐   expert label
                        │   │ validator (footprint, κ, t)  │   (dataset only)
                        │   └────────┬─────────────────────┘
                        ▼            ▼
                ┌───────────────────────────────────────────┐
                │ [YOU] VLM pipeline                        │
                │  render BEV(candidates) → prompt →        │
                │  [YOU] backbone (Qwen-VL + LoRA) → parse  │──► chosen ID
                └───────────────────────┬───────────────────┘
                                        ▼
                    validator re-check ──► pure pursuit + speed profile ──► car
                                        ▲
                     safety monitor (20–50 Hz, independent of VLM) ─ stop override
```

Key rule: the planner and the VLM see only **observable** information.
Ground-truth future actor motion is used only by `planning/scorer.py`
to make labels and score evaluations.

---

## 2. What makes this "space-time"

A plain Hybrid A* state is `(x, y, θ)`. Here it is `(x, y, θ, t)` and, optionally, `v`.

```
 t ▲            actor's predicted swept volume
   │          ░░░░
   │        ░░░░        ● = expanded states
   │      ░░░░   ●───●──●  (go after it passes)
   │    ░░░░   ●
   │  ░░░░  ●─●             WAIT primitive = same (x,y,θ), t+Δt
   │░░░░ ●                  lets the planner yield instead of swerve
   │   ●─●──●──●──● (go before it arrives)
   └──────────────────────────────► x
```

The same scene yields candidates that differ by **side** (pass left / right)
and by **timing** (go before / yield / stop). That is the kind of choice
a VLM should be judged on.

---

## 3. Modules and ownership

| Module | Path | Owner | Notes |
|---|---|---|---|
| Shared types | `vlm_jetracer/common/types.py` | YOU | The contracts every module uses. Write these first. |
| Vehicle model | `vlm_jetracer/common/vehicle.py` | YOU | Kinematic bicycle (Ackermann) model; constants in `configs/vehicle.yaml` |
| ST state + keys | `planning/hybrid_st_astar/state.py` | YOU | discretization for closed set |
| Motion primitives | `planning/hybrid_st_astar/motion_primitives.py` | YOU | steer × {fwd, rev, wait} |
| Heuristics | `planning/hybrid_st_astar/heuristics.py` | YOU | max(holonomic-with-obstacles, nonholonomic) |
| Space-time collision | `planning/hybrid_st_astar/collision.py` | YOU | footprint vs grid and vs actors at time t |
| Actor prediction | `planning/hybrid_st_astar/prediction.py` | YOU | constant velocity first |
| Search loop | `planning/hybrid_st_astar/search.py` | YOU | core A* |
| Analytic expansion | `planning/hybrid_st_astar/analytic_expansion.py` | YOU (optional) | Reeds-Shepp shot to goal |
| Smoothing | `planning/hybrid_st_astar/smoothing.py` | YOU (optional) | |
| Candidate diversifier | `planning/candidate_generator.py` | YOU | homotopy and timing variants + STOP |
| Validator | `planning/validator.py` | YOU | shared by planner, VLM and executor |
| Expert scorer | `planning/scorer.py` | YOU | labels + E1 geometric baseline |
| BEV renderer | `vlm/rendering.py` | YOU | randomized colors and ordering |
| Prompts | `vlm/prompts.py` | YOU | |
| Backbone interface | `vlm/backbone/base.py` | YOU | swap Qwen2.5/Qwen3/student behind one API |
| Qwen backbone | `vlm/backbone/qwen_vl.py` | YOU | load, processor, generate |
| LoRA | `vlm/backbone/lora.py` | YOU | attach, save, load, merge |
| Output parser | `vlm/parse_output.py` | YOU | deterministic, never crashes |
| Selector | `vlm/selector.py` | YOU | the inference pipeline end to end |
| Train dataset/collator | `vlm/dataset.py` | YOU | loss masked to answer tokens |
| LoRA training | `vlm/train_lora.py` | YOU | |
| Isaac bridge | `sim/isaac_bridge.py` | REUSE | `jetracer_nav` camera capture, scene loading |
| Scene generation | `sim/scene_generator.py` | REUSE | `scene_randomizer` (leatherback/pedestrian planners) |
| Local grid from lidar | `planning/local_grid.py` | REUSE | `build_local_grid_from_pointcloud` |
| Path tracker | `control/path_tracker.py` | REUSE | `vlm_motor_controller.py` pure pursuit |
| Safety monitor | `control/safety_monitor.py` | YOU or REUSE | |
| Data collection | `data/collect.py`, `label.py`, `split.py` | YOU | port lessons from `vehicle_dataset_builder.py` |
| Evaluation | `eval/offline_eval.py`, `closed_loop.py`, `metrics.py` | YOU | |

---

## 4. Build order and done criteria

```
M0 types+vehicle ─► M1 Hybrid A* (static) ─► M2 + time dimension ─► M3 candidates+validator
                                                                          │
         M7 ablations ◄─ M6 closed loop ◄─ M5 LoRA SFT ◄─ M4 zero-shot ◄─ M3b dataset+labels
```

| M | Build | Done when |
|---|---|---|
| M0 | `types.py`, `vehicle.py` | the bicycle model rolls a constant-steer arc that matches the turning radius L/tan(δmax) ≈ 0.96 m |
| M1 | Hybrid A* without `t` | `tests/test_hybrid_st_astar.py::static_*` pass: reaches goal, never leaves the free space, respects κmax |
| M2 | add `t`, WAIT, actor collision | `dynamic_*` tests pass: yields to a crossing actor, and passes an oncoming one on the free side |
| M3 | diversifier + validator | in a block-in-centre scene: returns distinct left, right and STOP; never returns a colliding candidate |
| M3b | collect/label/split | 0 leakage across splits (scene-config hash check); label histogram printed; near-tie margin applied |
| M4 | backbone + selector, zero-shot | reproducible numbers on a frozen test split: accuracy, invalid-output rate, latency |
| M5 | dataset/collator + LoRA | beats zero-shot on the **hard** subset, not just overall |
| M6 | closed loop | success / collision / path ratio over fixed seeds per difficulty level |
| M7 | E1–E4 + MLP baseline | same candidates and validator for every arm |

---

## 5. Lessons carried over from jetracer_nav (v1–v23)

1. Compute loss only on answer tokens. The default collator also breaks multi-image packing, so write your own.
2. Mode collapse toward the majority class: sample decisions densely near conflicts, and report hard and easy subsets separately.
3. Near-ties: when score gaps are below a margin, treat the candidates as **multiple acceptable answers** rather than forcing a single label.
4. Leakage: split by scene configuration, and also check that randomized parameters (timings, offsets) aren't reused across splits.
5. Freeze a final test split now. Don't tune on it.
6. Never feed oracle/future-derived numbers into the prompt.
7. On a 24 GB GPU, a 7B model with 2 images needs gradient checkpointing, plus QLoRA or a small micro-batch.

---

## 6. Experiments (M7)

| ID | Candidates | Selector |
|---|---|---|
| E0 | Hybrid ST-A* | best-cost candidate (planner's own choice) |
| E1 | Hybrid ST-A* | geometric scorer (observable info only) |
| E2 | Hybrid ST-A* | pretrained VLM (zero-shot) |
| E3 | Hybrid ST-A* | LoRA-SFT VLM (ID only) |
| E4 | Hybrid ST-A* | LoRA-SFT VLM (grounded reason + ID) |
| E5 | Hybrid ST-A* | MLP on candidate features |

The labeler uses the **true future**, while E1 uses only predictions. That gap
is what a learned selector can close. Without it, E1 is the upper bound by
construction.
