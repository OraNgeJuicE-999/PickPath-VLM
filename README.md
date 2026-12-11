# PickPath-VLM

A vision-language model picks the path. A **Hybrid Space-Time A\*** planner proposes a few feasible
candidate trajectories (plus STOP) for a small Ackermann car (the Leatherback) among walking pedestrians
and boxes; **Qwen2.5-VL-7B** (LoRA fine-tuned) looks at the front camera image with the candidates drawn
on it and answers with one letter; a validator checks it and pure pursuit drives it. Data comes from
**Isaac Sim**, labels come from hindsight with the true future.

```
Isaac Sim camera + poses
        │
        ▼
Hybrid ST-A* (x, y, yaw, t + WAIT) ──► K candidates + STOP ──► drawn on the camera image
                                                                  │
                                         Qwen2.5-VL + LoRA  ◄─────┘   "B"
                                                │
                                   validator ──► pure pursuit ──► car
```

Baselines on the same candidates: the planner's own best, a geometric scorer, NAVSIM/PDM-style scoring,
and an RL (SAC) policy that adapts the scorer weights.

## Status (2026-12-11)

| Part | State |
|---|---|
| Planner, candidate generator, validator, scorer | done, tested |
| Data pipeline (collect, label, split) in 2D and Isaac Sim | done |
| RL weight policy (SAC + 3-STOP limit), closed-loop tests | done, results in `docs/planC.md` 4.7 |
| Isaac datasets: easy / medium / hard tiers | done (see below) |
| Prompt design (zero-shot ablation on Qwen) | done, `docs/prompt_design.md` |
| VLM backbone, LoRA, dataset, training | in progress |
| Experiments E0-E5 | not started |

### Datasets (not in git: `data/` is ignored)

| Tier | Folder | VLM samples (train / val / test / final_test) | Choice matters | "Always drive" safe |
|---|---|---|---|---|
| easy | `data/isaac_v0` | 9468 / 1362 / 1179 / 1207 | ~20 % | ~88 % |
| medium | `data/isaac_medium_v0` | 3439 / 483 / 593 / 363 | 45 % | 69 % |
| hard | `data/isaac_hard_v0` | 2970 / 506 / 432 / 461 | 81 % | 47 % |

"Choice matters" = at least one offered driving path is unsafe. Headline VLM metrics are accuracy on that
subset plus STOP recall, always reported next to the blind baselines. Hard and medium are built from 10
scenario categories (multi_crossing, double_box_gate, close_pedestrian, occluded_emergence, head_on,
stop_in_path, dead_end, group, overtake_or_follow, cluttered_corridor). Stats per tier and category:
`results/isaac_tiers/<tier>/stats.md`.

## Layout

```
vlm_jetracer/
  common/       types.py (data contracts), vehicle.py (bicycle model)
  planning/     hybrid_st_astar/ (search, primitives, heuristics, collision, prediction, ...),
                candidate_generator.py, validator.py, scorer.py, subscores.py, local_grid.py
  vlm/          backbone/ (base.py, qwen_vl.py, lora.py), prompts.py, rendering.py,
                parse_output.py, selector.py, dataset.py, train_lora.py
  rl/           tables, features, reward, bandit_env, baselines, weight_provider (SAC weight policy)
  sim/          kinematic_sim.py, scene_generator.py, scenarios.py, isaac_bridge.py, isaac_scene_assets.py
  data/         collect.py, label.py, split.py, records.py
  control/      path_tracker.py (pure pursuit), safety_monitor.py
  eval/         metrics.py, offline_eval.py, closed_loop.py
configs/        vehicle, planner, data (2D + Isaac tiers), rl, vlm, train (YAML)
scripts/        Isaac launcher, dataset building, RL training/eval, closed-loop tests, plots
tests/          pytest suite
docs/           PLAN.md (design), planC.md (living plan + results), prompt_design.md, isaac_bridge.md
results/        figures and tables referenced from planC.md
runs/           RL checkpoints (only the chosen policy is in git)
```

## Setup

```
conda create -n pickpath python=3.12 && conda activate pickpath
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e .[dev,vlm] gymnasium stable-baselines3 cma scipy
```
Then copy the datasets into `data/` (kept on external storage). Qwen weights download on first use
(~16 GB, bf16 needs ~16 GB of GPU memory).

Tests: `PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests`

## Isaac Sim (headless)

Rendering only works in a headless standalone app, using Isaac Sim 6.0's own Python:
```
python3 scripts/isaac_fetch_assets.py                                     # once: textures
~/isaac_sim/bin/python3.12 -I scripts/isaac_run.py smoke                  # bridge self-test
~/isaac_sim/bin/python3.12 -I scripts/isaac_run.py collect -- --config configs/data_isaac.yaml --n 100 --out data/try
bash scripts/launch_isaac_parts.sh configs/data_isaac_hard.yaml hard 400 510000 10000 0 1 2 3   # 4 parallel parts
```
Full walkthrough in `MEMORY.md` and `docs/isaac_bridge.md`.

## Docs

- `docs/PLAN.md`: original design, diagrams, milestones
- `docs/planC.md`: the living plan, decisions and all results
- `docs/prompt_design.md`: prompt ablation and the chosen prompt (P8)
- `docs/isaac_bridge.md`: Isaac Sim bridge modes, camera, timing
- `MEMORY.md`: handoff notes for Claude Code (status, decisions, working style, headless method)
