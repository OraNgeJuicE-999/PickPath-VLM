"""Behavior specs for the candidate generator (M3).

No dataset needed: every test builds a small hand-made scene, like tests/test_hybrid_st_astar.py.
Run from the repo root:  PYTHONPATH=. python3 -m pytest tests/test_candidates.py -v
"""
import numpy as np
import pytest

from tests.test_hybrid_st_astar import (CFG, PARAMS, crossing_scene, empty_grid, make_planner,
                                        oncoming_scene)
from vlm_jetracer.common.types import Candidate, CandidateKind, EgoState, Goal, TrajectoryPoint
from vlm_jetracer.planning.candidate_generator import (deduplicate, find_obstacles,
                                                       generate_candidates, make_stop_candidate,
                                                       near_static_obstacles, path_gap, side_label,
                                                       side_of)
from vlm_jetracer.planning.hybrid_st_astar.collision import DynamicChecker, StaticChecker
from vlm_jetracer.planning.validator import validate


# --------------------------------------------------------------------------- scenes

def box_scene():
    """8 x 6 m, box in the middle (x 3.5-4.5, y 2.5-3.5), car (1,3) -> goal (7,3)."""
    grid, data = empty_grid()
    data[50:70, 70:90] = True
    return grid, EgoState(1, 3, 0), Goal(7, 3, tol_xy=0.3), []


def two_box_scene():
    """Two staggered boxes: one above the centre line, one below."""
    grid, data = empty_grid()
    data[50:70, 50:62] = True
    data[30:50, 100:112] = True
    return grid, EgoState(0.5, 3, 0), Goal(7.5, 3, tol_xy=0.3), []


def empty_scene():
    grid, _ = empty_grid()
    return grid, EgoState(1, 1, 0), Goal(5, 1, tol_xy=0.3), []


def driving(cands):
    """Candidates without STOP."""
    return [c for c in cands if c.kind != CandidateKind.STOP]


def line(uid, y, n=51):
    """Straight 5 m path along x at height y (for the dedup / gap tests)."""
    return Candidate(uid, [TrajectoryPoint(i * 0.1, y, 0.0, 0.8, i * 0.125) for i in range(n)])


# --------------------------------------------------------------------------- the M3 goal

def test_block_center_gives_left_right_stop():
    """Box in the middle -> exactly one path above, one below, and STOP (last)."""
    grid, s, g, a = box_scene()
    out = generate_candidates(s, g, grid, a, make_planner())

    assert out[-1].kind == CandidateKind.STOP, "STOP must always be the last option"
    drive = driving(out)
    assert len(drive) == 2, f"expected 2 driving paths, got {[c.uid for c in drive]}"

    # Opposite sides of the box: one passes above y=3.5, the other below y=2.5, at the box's x.
    mid_y = [np.mean([p.y for p in c.points if 3.9 <= p.x <= 4.1]) for c in drive]
    assert max(mid_y) > 3.5 and min(mid_y) < 2.5, f"paths don't go round both sides: {mid_y}"

    # And their side labels disagree (that's what makes them different decisions).
    obs = near_static_obstacles(drive[0].points, find_obstacles(grid))
    assert side_label(drive[0].points, obs) != side_label(drive[1].points, obs)


@pytest.mark.parametrize("scene", [box_scene, two_box_scene, lambda: oncoming_scene("left"),
                                   lambda: oncoming_scene("right"), crossing_scene],
                         ids=["box", "two_boxes", "oncoming_left", "oncoming_right", "crossing"])
def test_never_returns_colliding_candidate(scene):
    """Every returned candidate passes the validator on the REAL map and current predictions
    (so fake walls never leak), and is collision-free by the planner's own checkers too."""
    grid, s, g, actors = scene()
    out = generate_candidates(s, g, grid, actors, make_planner())
    static = StaticChecker(grid, PARAMS, CFG.static_margin)
    dynamic = DynamicChecker(actors, PARAMS, CFG.dynamic_margin, CFG.time_margin)
    for c in out:
        v = validate(c, static, dynamic, PARAMS, goal=g)
        assert v.valid, f"{c.uid} rejected: {v.reject_reason}"
        assert static.arc_is_free(c.points) and dynamic.arc_is_free(c.points), c.uid


# --------------------------------------------------------------------------- behaviour rules

def test_always_includes_stop_even_if_planning_fails():
    """Goal inside the box -> nothing drivable -> the list is just [STOP]."""
    grid, s, _, a = box_scene()
    out = generate_candidates(s, Goal(4, 3, tol_xy=0.3), grid, a, make_planner())
    assert [c.kind for c in out] == [CandidateKind.STOP]


def test_no_padding_on_an_empty_road():
    """Nothing to decide -> one driving path + STOP, never filler copies."""
    grid, s, g, a = empty_scene()
    out = generate_candidates(s, g, grid, a, make_planner())
    assert len(driving(out)) == 1 and out[-1].kind == CandidateKind.STOP


def test_respects_max_candidates():
    """The two-box scene has 3 routes; max_candidates=1 keeps 1 (+ STOP)."""
    grid, s, g, a = two_box_scene()
    P = make_planner()
    assert len(driving(generate_candidates(s, g, grid, a, P))) >= 2
    out = generate_candidates(s, g, grid, a, P, max_candidates=1)
    assert len(driving(out)) == 1 and out[-1].kind == CandidateKind.STOP


def test_fake_walls_do_not_change_the_real_map():
    """generate_candidates paints walls on copies only."""
    grid, s, g, a = box_scene()
    before = grid.data.copy()
    generate_candidates(s, g, grid, a, make_planner())
    assert np.array_equal(grid.data, before)


def test_oncoming_actor_gives_both_sides():
    """Oncoming car -> one path on each side of it (decision actor, not a box)."""
    grid, s, g, actors = oncoming_scene("left")
    out = generate_candidates(s, g, grid, actors, make_planner())
    assert len(driving(out)) == 2, [c.uid for c in out]
    assert any(c.uid.startswith("avoid_actor") for c in out)


def test_actor_straight_ahead_is_a_timing_decision_not_a_side():
    """Crossing pedestrian is straight ahead -> no fake wall -> normal + STOP only.
    (Documents current behaviour: timing variants are deferred. Update this test when they exist.)"""
    grid, s, g, actors = crossing_scene()
    out = generate_candidates(s, g, grid, actors, make_planner())
    assert [c.uid for c in out] == ["normal", "stop"]


# --------------------------------------------------------------------------- building blocks

def test_stop_candidate_brakes_to_zero():
    """0.8 m/s at 1 m/s^2 -> 0.8 s, 0.32 m by physics (0.28 with our step order), ends at v = 0."""
    c = make_stop_candidate(EgoState(1, 2, 0, v=0.8, t=5.0), decel=1.0, dt=0.1)
    assert c.kind == CandidateKind.STOP and c.uid == "stop"
    assert len(c.points) == 9
    last = c.points[-1]
    assert last.v == 0.0 and last.direction == 0 and last.t == pytest.approx(5.8)
    assert last.x == pytest.approx(1.28) and last.y == 2.0
    assert c.points[0].direction == 1
    assert len(make_stop_candidate(EgoState(1, 2, 0, v=0.0), 1.0, 0.1).points) == 1


def test_dedup_removes_near_duplicates():
    """Paths within dedup_min_diff_m collapse to one (the first wins); far ones and STOP stay."""
    a, b, c = line("a", 3.0), line("b", 3.1), line("c", 4.0)
    stop = make_stop_candidate(EgoState(0, 3, 0, v=0.8), 1.0, 0.1)
    assert path_gap(a, b) == pytest.approx(0.1)
    assert path_gap(a, c) == pytest.approx(1.0)
    assert path_gap(a, stop) == path_gap(stop, a)            # symmetric
    assert [k.uid for k in deduplicate([a, b, c, stop], 0.30)] == ["a", "c", "stop"]
    assert [k.uid for k in deduplicate([b, a], 0.30)] == ["b"]
    assert deduplicate([], 0.30) == []


def test_find_obstacles_skips_edge_walls():
    """Free-standing boxes are obstacles; walls touching the map edge (any edge) are not."""
    grid, data = empty_grid()
    data[50:70, 70:90] = True        # box (kept)
    data[:10, 20:30] = True          # bottom edge (skipped)
    data[50:60, 150:160] = True      # right edge (skipped)
    obs = find_obstacles(grid)
    assert len(obs) == 1
    assert obs[0].mean(axis=0) == pytest.approx([4.0, 3.0])


@pytest.mark.parametrize("pt, expected", [((2.0, 1.0), "left"), ((2.0, -1.0), "right"),
                                          ((3.0, 0.05), None)])
def test_side_of(pt, expected):
    """Car at the origin facing +x: +y is its left, -y its right, straight ahead is None."""
    path = [TrajectoryPoint(0.0, 0.0, 0.0, 0.8, 0.0)]
    assert side_of(path, 0, pt) == expected


# --------------------------------------------------------------------------- validator

def _checkers(grid, actors=()):
    return (StaticChecker(grid, PARAMS, CFG.static_margin),
            DynamicChecker(list(actors), PARAMS, CFG.dynamic_margin, CFG.time_margin))


def _straight(x0, x1, y=3.0, v=0.8, dt=0.1):
    """Straight path along x at speed v, one point every dt."""
    n = int(round((x1 - x0) / (v * dt)))
    return Candidate("test", [TrajectoryPoint(x0 + i * v * dt, y, 0.0, v, i * dt) for i in range(n + 1)])


def test_validator_accepts_a_planned_path_and_fills_metrics():
    grid, s, g, a = box_scene()
    r = make_planner().plan(s, g, grid, a)
    v = validate(Candidate("p", r.points), *_checkers(grid), PARAMS, goal=g)
    assert v.valid and v.reject_reason is None
    for key in ("length_m", "duration_s", "max_curvature", "min_static_clearance_m", "goal_progress_m"):
        assert key in v.metrics
    assert v.metrics["goal_progress_m"] > 5.0


def test_validator_does_not_modify_its_input():
    grid, _ = empty_grid()
    c = _straight(1, 3)
    validate(c, *_checkers(grid), PARAMS)
    assert c.valid is True and c.reject_reason is None and c.metrics == {}


def test_validator_rejects_wall_hit():
    grid, data = empty_grid()
    data[50:70, 70:90] = True                       # box across y=3 at x 3.5-4.5
    v = validate(_straight(1, 6), *_checkers(grid), PARAMS)
    assert not v.valid and v.reject_reason == "static_collision"


def test_validator_rejects_actor_hit():
    """A pedestrian standing on the straight path -> actor_collision."""
    from vlm_jetracer.common.types import Footprint, PredictedActor
    grid, _ = empty_grid()
    ped = PredictedActor("ped", Footprint(radius=0.25), future=[(0.0, 3.0, 3.0, 0.0), (20.0, 3.0, 3.0, 0.0)])
    v = validate(_straight(1, 5), *_checkers(grid, [ped]), PARAMS)
    assert not v.valid and v.reject_reason == "actor_collision"


def test_validator_rejects_too_sharp_turn():
    """Heading changes 0.3 rad over 0.08 m (curvature 3.75 /m, the car can do ~1.04)."""
    grid, _ = empty_grid()
    pts = [TrajectoryPoint(1 + i * 0.08, 3.0, 0.3 * i, 0.8, i * 0.1) for i in range(5)]
    v = validate(Candidate("sharp", pts), *_checkers(grid), PARAMS)
    assert not v.valid and v.reject_reason == "curvature"


def test_validator_rejects_teleport_and_time_going_back():
    grid, _ = empty_grid()
    c = _straight(1, 3)
    c.points[5] = TrajectoryPoint(c.points[5].x + 1.0, 3.0, 0.0, 0.8, c.points[5].t)   # 1 m jump in 0.1 s
    assert validate(c, *_checkers(grid), PARAMS).reject_reason == "discontinuity"
    c2 = _straight(1, 3)
    c2.points[3] = TrajectoryPoint(c2.points[3].x, 3.0, 0.0, 0.8, 0.0)                  # time goes back
    assert validate(c2, *_checkers(grid), PARAMS).reject_reason == "discontinuity"


def test_validator_rejects_overspeed():
    grid, _ = empty_grid()
    v = validate(_straight(1, 5, v=2.0), *_checkers(grid), PARAMS)
    assert v.reject_reason in ("dynamics", "discontinuity")   # 2 m/s > 1 m/s limit
    assert not v.valid


def test_validator_progress_rule_skips_stop():
    """Driving away from the goal -> no_progress; STOP never needs progress."""
    grid, _ = empty_grid()
    away = validate(_straight(3, 5), *_checkers(grid), PARAMS, goal=Goal(1, 3, tol_xy=0.3))
    assert away.reject_reason == "no_progress"
    stop = make_stop_candidate(EgoState(3, 3, 0, v=0.8), 1.0, 0.1)
    assert validate(stop, *_checkers(grid), PARAMS, goal=Goal(1, 3, tol_xy=0.3)).valid


# --------------------------------------------------------------------------- ablation options

def test_fixed_width_wall_can_be_sneaked_around():
    """Two boxes: the full-gap wall forces 2 alternatives, a 1 m wall lets the planner sneak past
    one of them (that difference is what the ablation measures)."""
    grid, s, g, a = two_box_scene()
    P = make_planner()
    full = driving(generate_candidates(s, g, grid, a, P))
    fixed = driving(generate_candidates(s, g, grid, a, P, method="fixed_width", fixed_wall_len_m=1.0))
    assert len(fixed) < len(full)
    with pytest.raises(ValueError):
        generate_candidates(s, g, grid, a, P, method="nope")


def test_wide_berth_adds_a_same_side_path_with_more_room():
    grid, s, g, a = box_scene()
    out = generate_candidates(s, g, grid, a, make_planner(), wide_berth=True, min_path_gap=0.3)
    wide = next(c for c in out if c.uid.startswith("wide_"))
    normal = next(c for c in out if c.uid == "normal")
    obs = near_static_obstacles(normal.points, find_obstacles(grid))
    assert side_label(wide.points, obs) == side_label(normal.points, obs)      # same side ...
    static = StaticChecker(grid, PARAMS, 0.0)
    gap = lambda c: min(static.clearance(p.x, p.y, p.yaw) for p in c.points)
    assert gap(wide) > gap(normal) + 0.3                                       # ... more room
    # with the default same-side rule (1 m) it is dropped as "too similar"
    assert not any(c.uid.startswith("wide_") for c in generate_candidates(s, g, grid, a, make_planner(), wide_berth=True))


# --------------------------------------------------------------------------- later milestones

@pytest.mark.skip(reason="M3b: vlm/rendering.py assigns display IDs")
def test_ids_randomized_per_render():
    """Same candidates and different seeds -> different ID mapping."""
