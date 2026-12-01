"""Specs for control (pure pursuit, safety monitor) and the closed loop (M6).

Run from the repo root:  PYTHONPATH=. python3 -m pytest tests/test_control.py -v
"""
import math

import numpy as np
import pytest
import yaml

from tests.test_candidates import box_scene
from tests.test_hybrid_st_astar import PARAMS, empty_grid, make_planner
from vlm_jetracer.common.types import (Candidate, Decision, EgoState, Footprint, PredictedActor,
                                       TrajectoryPoint)
from vlm_jetracer.control.path_tracker import PathTracker
from vlm_jetracer.control.safety_monitor import SafetyMonitor
from vlm_jetracer.common.vehicle import step
from vlm_jetracer.eval.closed_loop import run_episode
from vlm_jetracer.eval.offline_eval import PlannerSelector
from vlm_jetracer.sim.kinematic_sim import KinematicSim
from vlm_jetracer.sim.scene_generator import sample_scene

with open("configs/planner.yaml") as _f:
    PRED = yaml.safe_load(_f)["prediction"]


def drive(tracker, ego, traj, seconds, dt=0.05):
    """Run the tracker on the bicycle model; returns the list of states."""
    states = [ego]
    for _ in range(int(round(seconds / dt))):
        s, v = tracker.command(ego, traj)
        ego = step(ego, s, v, dt, PARAMS)
        states.append(ego)
    return states


# --------------------------------------------------------------------------- path tracker

def test_tracks_a_planned_path_closely():
    """Follow the planner's path round the box: never more than ~15 cm off while the path lasts.
    (Planner paths end AT speed, so braking after the end overshoots ~0.3 m: physics, checked loosely.)"""
    grid, s, g, a = box_scene()
    path = make_planner().plan(s, g, grid, a).points
    states = drive(PathTracker(PARAMS), s, path, path[-1].t + 2.0)
    pxy = np.array([[p.x, p.y] for p in path])
    worst = max(np.min(np.hypot(pxy[:, 0] - e.x, pxy[:, 1] - e.y)) for e in states if e.t <= path[-1].t)
    assert worst < 0.15, f"tracking error {worst:.2f} m"
    assert math.hypot(states[-1].x - g.x, states[-1].y - g.y) < 0.6
    assert abs(states[-1].v) < 0.05, "must stop at the end of the path"


def test_respects_waits_and_accel_limit():
    """WAIT points (v = 0) hold the car still; speed never jumps faster than max_accel allows."""
    pts = [TrajectoryPoint(1.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0)]
    pts += [TrajectoryPoint(1.0, 3.0, 0.0, 0.0, 0.1 * i, 0.0, 0) for i in range(1, 21)]          # 2 s WAIT
    pts += [TrajectoryPoint(1.0 + 0.08 * i, 3.0, 0.0, 0.8, 2.0 + 0.1 * i, 0.0, 1) for i in range(1, 30)]
    tr = PathTracker(PARAMS)
    states = drive(tr, EgoState(1.0, 3.0, 0.0), pts, 5.0)
    assert all(abs(e.x - 1.0) < 1e-6 for e in states if e.t < 1.95), "moved during the WAIT"
    assert states[-1].x > 2.0
    dv = [abs(b.v - a.v) for a, b in zip(states, states[1:])]
    assert max(dv) <= PARAMS.max_accel_mps2 * 0.05 + 1e-9


def test_empty_trajectory_is_a_stop():
    assert PathTracker(PARAMS).command(EgoState(0, 0, 0, v=0.5), []) == (0.0, 0.0)


# --------------------------------------------------------------------------- safety monitor

def _straight(t0=0.0):
    return [TrajectoryPoint(1.0 + 0.08 * i, 3.0, 0.0, 0.8, t0 + 0.1 * i) for i in range(40)]


def test_monitor_brakes_for_an_actor_ahead_but_not_far_away():
    grid, _ = empty_grid()
    mon = SafetyMonitor(PARAMS)
    ego = EgoState(1.0, 3.0, 0.0, v=0.8)
    near = PredictedActor("p", Footprint(radius=0.25), [(0.0, 2.2, 3.0, 0.0), (5.0, 2.2, 3.0, 0.0)])
    far = PredictedActor("p", Footprint(radius=0.25), [(0.0, 6.0, 3.0, 0.0), (5.0, 6.0, 3.0, 0.0)])
    assert not mon.check(ego, _straight(), grid, [near]) and mon.last_reason == "actor_ahead"
    assert mon.check(ego, _straight(), grid, [far])                   # beyond the 1 s window


def test_monitor_brakes_for_a_wall_ahead():
    grid, data = empty_grid()
    data[:, 34:40] = True                                              # wall at x = 1.7-2.0
    assert not SafetyMonitor(PARAMS).check(EgoState(1.0, 3.0, 0.0, v=0.8), _straight(), grid, [])


# --------------------------------------------------------------------------- closed loop

def _episode(selector, level=0, seed=900000):
    planner = make_planner()
    scene = sample_scene(level, np.random.default_rng(seed))
    sim = KinematicSim(PARAMS, episode_s=20.0, future_s=PRED["horizon_s"])
    return run_episode(sim, planner, selector, PathTracker(PARAMS), SafetyMonitor(PARAMS), scene, seed, PRED)


def test_closed_loop_planner_reaches_the_goal():
    ep = _episode(PlannerSelector())
    assert ep["outcome"] == "goal" and ep["invalid_outputs"] == 0
    assert 0.9 < ep["path_length_m"] / ep["ref_length_m"] < 1.3


def test_closed_loop_invalid_output_falls_back_to_stop():
    class Garbage:
        def select(self, obs, cands):
            return Decision(None, parsed_ok=False, raw_text="???")

    ep = _episode(Garbage())
    assert ep["outcome"] == "timeout"                                 # never moves -> never arrives
    assert ep["invalid_outputs"] == ep["decisions"] and ep["path_length_m"] < 0.05


# --------------------------------------------------------------------------- local grid (lidar)

def test_local_grid_from_pointcloud():
    from vlm_jetracer.planning.local_grid import from_pointcloud
    ego = EgoState(2.0, 3.0, math.pi / 2)                       # facing +y
    pts = np.array([[1.0, 0.0, 0.3],                            # 1 m ahead -> world (2, 4)
                    [0.5, 0.0, 0.0],                            # floor (z below band) -> ignored
                    [9.0, 0.0, 0.3]])                           # beyond max range -> ignored
    g = from_pointcloud(pts, ego, size_m=6.0)
    assert g.origin_x == pytest.approx(-1.0) and g.origin_y == pytest.approx(0.0)
    hit = lambda x, y: g.data[int((y - g.origin_y) / g.resolution), int((x - g.origin_x) / g.resolution)]
    assert hit(2.0, 4.0) and hit(2.08, 4.0)                     # hit + its 0.1 m stamp
    assert not hit(2.0, 3.5) and not hit(2.3, 4.0)
    assert from_pointcloud(np.zeros((0, 3)), ego).data.sum() == 0
