# vlm_jetracer

A VLM selects among Hybrid Space-Time A* candidate trajectories for a JetRacer in Isaac Sim.

- Plan, diagrams, ownership and milestones: [`docs/PLAN.md`](docs/PLAN.md)
- Status: **templates only**. Every function raises `NotImplementedError`.
- Lives inside `jetracer_nav/`. Modules marked [REUSE] port from the parent repo (`../training`, `../vlm_motor_controller.py`, `../jetracer_dynamic_nav_ws`).

```
vlm_jetracer/
  common/        types.py (contracts), vehicle.py (bicycle model)
  planning/
    hybrid_st_astar/  state, motion_primitives, heuristics, prediction, collision, search, analytic_expansion, smoothing
    candidate_generator.py  validator.py  scorer.py  local_grid.py
  vlm/
    backbone/    base.py (interface), qwen_vl.py, lora.py
    rendering.py prompts.py parse_output.py selector.py dataset.py train_lora.py
  control/       path_tracker.py, safety_monitor.py
  sim/           isaac_bridge.py, scene_generator.py
  data/          collect.py, label.py, split.py
  eval/          metrics.py, offline_eval.py, closed_loop.py
configs/         vehicle, planner, vlm, train (YAML)
tests/           behavior specs (skipped until implemented)
```

Install: `pip install -e .[dev]` (add `[vlm]` for training).
