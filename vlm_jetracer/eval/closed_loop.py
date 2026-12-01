"""Milestone M6: observe -> candidates -> select -> validate -> track a short prefix -> repeat.

    PYTHONPATH=. python3 -m vlm_jetracer.eval.closed_loop --selector planner --n-per-level 10
    PYTHONPATH=. python3 -m vlm_jetracer.eval.closed_loop --selector vlm --name lora_v1

Fixed seeds per difficulty level and identical candidate settings across arms (rule 1). The
default seed range (900000+) is far from the data-collection seeds, so evaluation scenes are never
training scenes.

Two loops, like the real car:
  slow (every decision_period_s): observe, predict, generate_candidates, selector.select
          invalid output -> STOP; timeout -> keep the last validated trajectory
  fast (every control_dt_s):      SafetyMonitor on the latest actors -> if unsafe, switch to STOP;
                                  PathTracker -> (steer, speed) -> sim.apply_control
Backend: sim/kinematic_sim.KinematicSim (the Isaac bridge will plug into the same calls).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Optional

import numpy as np
import yaml

from ..common.types import CandidateKind
from ..common.vehicle import VehicleParams
from ..planning.candidate_generator import generate_candidates, make_stop_candidate
from ..planning.hybrid_st_astar.collision import DynamicChecker, StaticChecker
from ..planning.hybrid_st_astar.prediction import predict_all
from ..planning.hybrid_st_astar.search import HybridSTAStar, PlannerConfig
from ..sim.kinematic_sim import KinematicSim
from ..sim.scene_generator import sample_scene, scene_hash
from ..control.path_tracker import PathTracker
from ..control.safety_monitor import SafetyMonitor
from .metrics import closed_loop_metrics


def run_episode(sim: KinematicSim, planner: HybridSTAStar, selector, tracker: PathTracker,
                monitor: SafetyMonitor, scene_cfg: dict, seed: int, pred_cfg: dict,
                decision_period_s: float = 1.0, control_dt_s: float = 0.05) -> dict:
    """One closed-loop run. Returns the episode dict expected by metrics.closed_loop_metrics."""
    params = planner.params
    sim.reset(scene_cfg, seed)
    tracker.reset(0.0)
    obs, _ = sim.observe()
    first = planner.plan(obs.ego, obs.goal, obs.grid, [])
    ref_len = sum(math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(first.points, first.points[1:])) if first.success else None
    gt_exact = DynamicChecker(sim._gt_as_predictions(), params, 0.0, 0.0)
    static_exact = StaticChecker(obs.grid, params, 0.0)

    active = None
    n_dec = n_invalid = n_timeouts = n_monitor = 0
    min_clear = math.inf
    picks = {"normal": 0, "alternative": 0, "stop": 0}
    while not sim.done():
        # ---- slow loop: decide
        obs, _ = sim.observe()
        preds = predict_all(obs.actors, pred_cfg["horizon_s"], pred_cfg["dt_s"], pred_cfg["uncertainty_growth_mps"])
        cands = generate_candidates(obs.ego, obs.goal, obs.grid, preds, planner)
        d = selector.select(obs, cands)
        n_dec += 1
        chosen = next((c for c in cands if c.uid == d.chosen_uid), None)
        if chosen is None:
            if d.reason == "timeout" and active is not None:
                n_timeouts += 1                      # keep driving the last validated plan
            else:
                n_invalid += int(d.chosen_uid is None)
                chosen = next(c for c in cands if c.kind == CandidateKind.STOP)
        if chosen is not None:
            active = chosen
            picks["stop" if chosen.kind == CandidateKind.STOP else "normal" if chosen.uid == "normal" else "alternative"] += 1

        # ---- fast loop: track + safety monitor
        t_end = sim.t + decision_period_s
        while sim.t < t_end - 1e-9 and not sim.done():
            o, _ = sim.observe()
            live = predict_all(o.actors, 2.0, pred_cfg["dt_s"], 0.0)
            if active.kind != CandidateKind.STOP and not monitor.check(sim.ego, active.points, o.grid, live):
                n_monitor += 1
                active = make_stop_candidate(sim.ego, params.max_decel_mps2, control_dt_s)
            steer, v = tracker.command(sim.ego, active.points)
            sim.apply_control(steer, v, control_dt_s)
            e = sim.ego
            min_clear = min(min_clear, static_exact.clearance(e.x, e.y, e.yaw),
                            gt_exact.min_separation(e.x, e.y, e.yaw, e.t))

    hist = sim.ego_history
    driven = sum(math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(hist, hist[1:]))
    outcome = "collision" if sim.collided else "goal" if sim.at_goal() else "timeout"
    return {"scene_hash": scene_hash(scene_cfg), "seed": seed, "level": scene_cfg["level"],
            "outcome": outcome, "path_length_m": driven, "ref_length_m": ref_len,
            "min_clearance_m": None if math.isinf(min_clear) else float(min_clear),
            "validator_rejections": n_monitor, "selector_timeouts": n_timeouts,
            "invalid_outputs": n_invalid, "decisions": n_dec, "picks": picks, "time_s": sim.t,
            "contacts_while_stopped": sim.contacts_while_stopped}


def main(argv: Optional[list] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selector", required=True, choices=["planner", "stop", "random", "geometric", "vlm"])
    ap.add_argument("--levels", default="0,1,2,3")
    ap.add_argument("--n-per-level", type=int, default=20)
    ap.add_argument("--base-seed", type=int, default=900000)
    ap.add_argument("--name")
    ap.add_argument("--results", default="results/closed_loop")
    args = ap.parse_args(argv)

    from .offline_eval import make_selector
    params = VehicleParams.from_yaml("configs/vehicle.yaml")
    planner = HybridSTAStar(params, PlannerConfig.from_yaml("configs/planner.yaml"))
    with open("configs/planner.yaml") as f:
        pred_cfg = yaml.safe_load(f)["prediction"]
    with open("configs/data.yaml") as f:
        episode_s = yaml.safe_load(f)["collect"]["episode_s"]
    selector = make_selector(args.selector)
    sim = KinematicSim(params, episode_s=episode_s, future_s=pred_cfg["horizon_s"])
    tracker, monitor = PathTracker(params), SafetyMonitor(params)
    from ..data.collect import _solvable

    episodes, t0 = [], time.perf_counter()
    for level in [int(x) for x in args.levels.split(",")]:
        for k in range(args.n_per_level):
            seed = args.base_seed + 1000 * level + k
            rng = np.random.default_rng(seed)
            for _ in range(20):
                scene = sample_scene(level, rng)
                if _solvable(scene, planner, params):
                    break
            ep = run_episode(sim, planner, selector, tracker, monitor, scene, seed, pred_cfg)
            episodes.append(ep)
            print(f"level {level} seed {seed}: {ep['outcome']:9s} {ep['time_s']:5.1f} s  picks {ep['picks']}"
                  f"  monitor brakes {ep['validator_rejections']}   ({time.perf_counter() - t0:.0f} s)", flush=True)

    name = args.name or args.selector
    summary = {"all": closed_loop_metrics(episodes)}
    for level in sorted({e["level"] for e in episodes}):
        summary[f"level_{level}"] = closed_loop_metrics([e for e in episodes if e["level"] == level])
    os.makedirs(args.results, exist_ok=True)
    with open(os.path.join(args.results, f"{name}.json"), "w") as f:
        json.dump({"selector": args.selector, "summary": summary, "episodes": episodes}, f, indent=1)
    for part, m in summary.items():
        print(f"{part:8s} n={m['n']:3d}  goal {m['goal_rate']:.2f}  collision {m['collision_rate']:.2f}  "
              f"timeout {m['timeout_rate']:.2f}  path ratio {m['path_ratio_mean'] or float('nan'):.2f}")
    print(f"-> {args.results}/{name}.json")


if __name__ == "__main__":
    main()
