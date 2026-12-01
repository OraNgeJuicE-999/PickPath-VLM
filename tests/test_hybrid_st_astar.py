"""Behavior specs for the planner. Replace each skip with a real test while you build.

Run from the repo root:  PYTHONPATH=. python3 -m pytest tests/test_hybrid_st_astar.py -v
"""
import math

import numpy as np
import pytest

from vlm_jetracer.common.types import ActorObservation, EgoState, Footprint, Goal, OccupancyGrid
from vlm_jetracer.common.vehicle import VehicleParams, min_turning_radius, wrap_angle
from vlm_jetracer.planning.hybrid_st_astar.search import HybridSTAStar, PlannerConfig
from vlm_jetracer.planning.hybrid_st_astar.collision import DynamicChecker, StaticChecker
from vlm_jetracer.planning.hybrid_st_astar.prediction import predict_all
from vlm_jetracer.planning.hybrid_st_astar.motion_primitives import apply, build_primitives
from vlm_jetracer.planning.hybrid_st_astar.state import Node

PARAMS = VehicleParams.from_yaml("configs/vehicle.yaml")
CFG = PlannerConfig.from_yaml("configs/planner.yaml")


def make_planner():
    return HybridSTAStar(PARAMS, CFG)


def empty_grid(w_m=8.0, h_m=6.0, res=0.05):
    """All-free map, w_m x h_m metres. Returns (grid, data) so tests can add walls to data[iy, ix]."""
    data = np.zeros((round(h_m / res), round(w_m / res)), bool)   # shape is (rows=y, cols=x)
    return OccupancyGrid(data=data, resolution=res, origin_x=0.0, origin_y=0.0), data


# --------------------------------------------------------------------------- static (M1)

def test_static_empty_arena_reaches_goal():
    """Straight-line goal, no obstacles -> success, near-straight path."""
    # 1. Scene: empty 8 x 6 m map, car at (1, 1) facing +x, goal 4 m straight ahead.
    grid, _ = empty_grid()
    start = EgoState(1, 1, 0)
    goal = Goal(5, 1, tol_xy=0.3)

    # 2. Plan.
    r = make_planner().plan(start, goal, grid, [])

    # 3. What must be true.
    assert r.success, f"planner failed: {r.failure_reason}"

    first, last = r.points[0], r.points[-1]
    assert (first.x, first.y) == (start.x, start.y), "path must begin at the start pose"
    assert math.hypot(last.x - goal.x, last.y - goal.y) <= goal.tol_xy, "path must end inside the goal circle"

    # Nothing in the way -> no reason to swerve. A swerve means costs or heuristic are off.
    worst = max(abs(p.y - start.y) for p in r.points)
    assert worst < 0.05, f"path drifted {worst:.3f} m sideways on an empty map"

    # Nothing in the way -> no reason to reverse either.
    assert all(p.direction >= 0 for p in r.points), "reversed on an empty map"


def test_static_respects_turning_radius():
    """Max curvature along the path <= tan(max_steer)/wheelbase."""
    # A goal right beside the start forces a U-turn: the tightest turning the car can do.
    grid, _ = empty_grid()
    r = make_planner().plan(EgoState(1, 1, 0), Goal(1, 3, tol_xy=0.3), grid, [])
    assert r.success, f"planner failed: {r.failure_reason}"

    k_max = 1.0 / min_turning_radius(PARAMS)          # 1/R ~ 1.04 per metre
    k_seen = 0.0
    for a, b in zip(r.points, r.points[1:]):          # every neighbouring pair of points
        ds = math.hypot(b.x - a.x, b.y - a.y)
        if ds < 1e-6:                                 # WAIT: no distance, no curvature
            continue
        k = abs(wrap_angle(b.yaw - a.yaw)) / ds       # how much it turned per metre driven
        k_seen = max(k_seen, k)
        assert k <= k_max * 1.05, f"curvature {k:.3f} > limit {k_max:.3f} near ({a.x:.2f}, {a.y:.2f})"

    # The U-turn must actually use hard steering, otherwise this test isn't testing the limit.
    assert k_seen > 0.8 * k_max, f"max curvature only {k_seen:.3f}; scene doesn't stress the limit"


def test_static_single_block_avoids():
    """Block in the center -> path never intersects the inflated block."""
    grid, data = empty_grid()
    data[50:70, 70:90] = True                          # 1 x 1 m block: y 2.5..3.5, x 3.5..4.5
    start, goal = EgoState(1, 3, 0), Goal(7, 3, tol_xy=0.3)   # block sits right on the straight line

    r = make_planner().plan(start, goal, grid, [])
    assert r.success, f"planner failed: {r.failure_reason}"

    # Margin 0: does the real car body ever touch the block? (The planner itself used a margin.)
    body = StaticChecker(grid, PARAMS, 0.0)
    for p in r.points:
        assert body.is_free(p.x, p.y, p.yaw), f"body hits the block at ({p.x:.2f}, {p.y:.2f})"

    # It must have gone around (above or below), not somehow through.
    assert max(abs(p.y - 3.0) for p in r.points) > 0.5, "path never left the straight line"


def test_static_unreachable_fails_cleanly():
    """Goal walled off -> success False with a failure_reason, no hang."""
    grid, data = empty_grid()
    # Closed box around the goal (6, 3): x 5..7, y 2.2..3.85, walls 0.1 m thick.
    data[75:77, 100:140] = True      # top     y 3.75..3.85
    data[44:46, 100:140] = True      # bottom  y 2.20..2.30
    data[44:77, 100:102] = True      # left    x 5.00..5.10
    data[44:77, 138:140] = True      # right   x 6.90..7.00

    r = make_planner().plan(EgoState(1, 1, 0), Goal(6, 3, tol_xy=0.3), grid, [])

    assert not r.success, "found a path into a closed box"
    assert r.failure_reason in ("no_path", "max_expansions"), f"unexpected reason {r.failure_reason!r}"
    assert r.points == [], "a failed plan must not return points"
    assert r.time_s < 5.0, f"took {r.time_s:.1f} s to give up"


def test_static_start_in_collision():
    """Start inside a wall -> fails immediately with 'start_in_collision'."""
    grid, data = empty_grid()
    data[:, 80:84] = True                              # wall at x 4.0..4.2, full height
    r = make_planner().plan(EgoState(4.05, 1, 0), Goal(7, 1, tol_xy=0.3), grid, [])
    assert not r.success
    assert r.failure_reason == "start_in_collision"
    assert r.expansions == 0


def test_time_monotonic():
    """t strictly increases along every returned path."""
    grid, data = empty_grid()
    data[0:80, 80:84] = True                           # wall forces a long path with many turns
    r = make_planner().plan(EgoState(1, 1, 0), Goal(7, 1, tol_xy=0.3), grid, [])
    assert r.success, f"planner failed: {r.failure_reason}"
    for a, b in zip(r.points, r.points[1:]):
        assert b.t > a.t, f"time went {a.t:.3f} -> {b.t:.3f}"


def test_wait_primitive_keeps_pose():
    """WAIT changes t only."""
    prims = build_primitives(PARAMS, CFG.n_steer, CFG.speeds, CFG.dt,
                             CFG.allow_reverse, True, CFG.reverse_speed)
    waits = [p for p in prims if p.v == 0]
    assert len(waits) == 1, f"expected exactly one WAIT primitive, got {len(waits)}"

    node = Node(f=0.0, seq=0, x=1.0, y=2.0, yaw=0.7, t=3.0)
    end, arc = apply(node, waits[0], PARAMS, CFG.sub_steps)
    pose = (node.x, node.y, node.yaw)
    # approx: apply() wraps yaw, which can change the last digit (0.7 -> 0.7000000000000002)
    assert (end.x, end.y, end.yaw) == pytest.approx(pose), "WAIT moved the car"
    assert end.t == pytest.approx(node.t + CFG.dt), "WAIT must advance time by dt"
    assert all((s.x, s.y, s.yaw) == pytest.approx(pose) for s in arc), "WAIT moved the car mid-step"


# --------------------------------------------------------------------------- dynamic (M2)
# Scenes are functions so scripts/run_tests_report.py can draw exactly what the tests check.

def crossing_scene():
    """Narrow corridor (y 2.4..3.6, the car can't swerve). A pedestrian walks across it at x=3
    at 1 m/s, reaching the car's lane about when the car would. Returns (grid, start, goal, actors)."""
    grid, data = empty_grid()
    data[:48, :] = True                                # wall below y = 2.4
    data[72:, :] = True                                # wall above y = 3.6
    ped = ActorObservation("ped", Footprint(radius=0.25),
                           history=[(0.0, 3.0, 0.0, math.pi / 2), (0.5, 3.0, 0.5, math.pi / 2)])
    actors = predict_all([ped], CFG.horizon_s, 0.1, growth_m_per_s=0.0)
    return grid, EgoState(0.5, 3, 0, t=0.5), Goal(5, 3, tol_xy=0.3), actors


def oncoming_scene(actor_side="left"):
    """Road y 1.5..4.5. Another car drives toward the ego (-x at 0.8 m/s), offset 0.5 m to the
    ego's left (y = 3.5) or right (y = 2.5). Returns (grid, start, goal, actors)."""
    grid, data = empty_grid()
    data[:30, :] = True                                # road edge y = 1.5
    data[90:, :] = True                                # road edge y = 4.5
    ay = 3.5 if actor_side == "left" else 2.5
    car = ActorObservation("car", Footprint(length=0.45, width=0.3),
                           history=[(0.0, 7.5, ay, math.pi), (0.5, 7.1, ay, math.pi)])
    actors = predict_all([car], CFG.horizon_s, 0.1, growth_m_per_s=0.05)
    return grid, EgoState(0.5, 3, 0), Goal(7.5, 3, tol_xy=0.3), actors


def actor_xy_at(actor, t):
    """Where a predicted actor is at time t (same interpolation DynamicChecker uses)."""
    ts = [p[0] for p in actor.future]
    return (float(np.interp(t, ts, [p[1] for p in actor.future])),
            float(np.interp(t, ts, [p[2] for p in actor.future])))


def body_gap(actors, r):
    """Smallest real body-to-body gap over the whole path, with NO safety margin and NO time
    window: the question is 'do the bodies ever overlap at the same moment?'."""
    exact = DynamicChecker(actors, PARAMS, margin_m=0.0, time_margin_s=0.0)
    return min(exact.min_separation(p.x, p.y, p.yaw, p.t) for p in r.points)


def test_dynamic_crossing_actor_yields():
    """Actor crosses ahead -> planner waits or slows, no space-time overlap."""
    grid, start, goal, actors = crossing_scene()
    planner = make_planner()

    free = planner.plan(start, goal, grid, [])                 # same scene, nobody crossing
    r = planner.plan(start, goal, grid, actors)
    assert free.success and r.success, f"planner failed: {r.failure_reason}"

    # It yielded: it used WAIT, and it arrives later than when the corridor is empty.
    n_waits = sum(p.direction == 0 for p in r.points) // CFG.sub_steps
    assert n_waits >= 1, "never waited for the crossing pedestrian"
    assert n_waits <= CFG.max_waits, f"{n_waits} waits > max_waits {CFG.max_waits}"
    assert r.points[-1].t > free.points[-1].t + 0.3, "arrived as early as with no pedestrian"

    # The bodies never overlap at the same moment.
    gap = body_gap(actors, r)
    assert gap > 0.0, f"car and pedestrian overlap in space-time (gap {gap:.3f} m)"


@pytest.mark.parametrize("actor_side", ["left", "right"])
def test_dynamic_oncoming_passes_free_side(actor_side):
    """Oncoming actor in the left lane -> passes on the right (and the mirror case)."""
    grid, start, goal, actors = oncoming_scene(actor_side)
    r = make_planner().plan(start, goal, grid, actors)
    assert r.success, f"planner failed: {r.failure_reason}"

    # The passing moment: the path point where the two cars are level in x.
    car = actors[0]
    p = min(r.points, key=lambda q: abs(q.x - actor_xy_at(car, q.t)[0]))
    _, ay = actor_xy_at(car, p.t)
    if actor_side == "left":
        assert p.y < ay, f"passed on the actor's side: ego y {p.y:.2f} vs actor y {ay:.2f}"
    else:
        assert p.y > ay, f"passed on the actor's side: ego y {p.y:.2f} vs actor y {ay:.2f}"

    gap = body_gap(actors, r)
    assert gap > 0.0, f"cars overlap in space-time (gap {gap:.3f} m)"


# --------------------------------------------------------------------------- optional: analytic shot, smoothing

def test_analytic_shot_ends_search_early_and_is_valid():
    """With analytic_shot_every on, an empty-arena plan needs far fewer expansions and is still
    a valid, collision-free path that ends at the goal."""
    import dataclasses
    from vlm_jetracer.common.types import Candidate
    from vlm_jetracer.planning.validator import validate
    grid, data = empty_grid()
    data[50:70, 70:90] = True
    start, goal = EgoState(1, 3, 0), Goal(7, 3, tol_xy=0.3)
    base = make_planner().plan(start, goal, grid, [])
    shot = HybridSTAStar(PARAMS, dataclasses.replace(CFG, analytic_shot_every=5)).plan(start, goal, grid, [])
    assert shot.success and shot.expansions < base.expansions
    end = shot.points[-1]
    assert math.hypot(end.x - goal.x, end.y - goal.y) < 0.05            # the shot lands ON the goal
    v = validate(Candidate("s", shot.points), StaticChecker(grid, PARAMS, CFG.static_margin),
                 DynamicChecker([], PARAMS, 0.15, 0.5), PARAMS, goal=goal)
    assert v.valid, v.reject_reason


def test_speed_profile_stops_at_the_end_and_respects_limits():
    from vlm_jetracer.planning.hybrid_st_astar.smoothing import assign_speed_profile
    grid, _ = empty_grid()
    path = make_planner().plan(EgoState(1, 1, 0), Goal(5, 1, tol_xy=0.3), grid, []).points
    prof = assign_speed_profile(path, v_max=0.8, a_max=1.0, d_max=1.0, v0=0.0)
    assert prof[0].v == 0.0 and prof[-1].v == 0.0 and max(p.v for p in prof) <= 0.8 + 1e-9
    for a, b in zip(prof, prof[1:]):
        assert b.t > a.t
        dv = (b.v - a.v) / (b.t - a.t)
        assert -1.0 - 1e-6 <= dv <= 1.0 + 1e-6, f"accel {dv:.2f}"


def test_smoothing_straightens_a_zigzag_but_never_hits_walls():
    from vlm_jetracer.common.types import TrajectoryPoint
    from vlm_jetracer.planning.hybrid_st_astar.smoothing import smooth
    grid, data = empty_grid()
    zig = [TrajectoryPoint(1 + 0.1 * i, 3 + (0.03 if i % 2 else -0.03) * (0 < i < 30), 0.0, 0.8, 0.125 * i)
           for i in range(31)]
    dyn = DynamicChecker([], PARAMS, 0.15, 0.5)
    sm = smooth(zig, StaticChecker(grid, PARAMS, 0.05), dyn, kappa_max=1 / min_turning_radius(PARAMS))
    wiggle = lambda pts: sum(abs(b.y - a.y) for a, b in zip(pts, pts[1:]))
    assert sm is not zig and wiggle(sm) < 0.3 * wiggle(zig)
    assert [p.t for p in sm] == [p.t for p in zig]                    # timing kept
    data[:62, :] = True                                               # wall right under the path
    assert smooth(zig, StaticChecker(grid, PARAMS, 0.05), dyn, 10.0) is zig   # can't verify -> original
