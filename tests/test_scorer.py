"""planning/scorer.py: stretching, moving-only collisions, cost, expert_label, geometric_score."""
import json
import math

from tests.test_candidates import box_scene, driving
from tests.test_hybrid_st_astar import PARAMS, make_planner
from vlm_jetracer.common.types import (Candidate, CandidateKind, EgoState, Footprint, Goal,
                                       PredictedActor, TrajectoryPoint)
from vlm_jetracer.data.records import label_from_dict, label_to_dict
from vlm_jetracer.planning.candidate_generator import generate_candidates, make_stop_candidate
from vlm_jetracer.planning.hybrid_st_astar.collision import DynamicChecker
from vlm_jetracer.planning.scorer import (_check_actors, _cost, _extend_to, expert_label,
                                          geometric_score)

CFG = {"params": PARAMS}                     # all weights from the cfg.get defaults
GOAL = Goal(6.0, 2.0, 0.0)


def straight(uid, y=2.0, x0=1.0, v=0.5, n=81, t0=5.0):
    return Candidate(uid, [TrajectoryPoint(x0 + v * 0.1 * k, y, 0.0, v, t0 + 0.1 * k) for k in range(n)])


def stop():
    return make_stop_candidate(EgoState(1, 2, 0, v=0.8, t=5.0), 1.0, 0.1)


def ped_track(xs, ys, t0=5.0):
    """Pedestrian (r 0.25) at the given positions every 0.1 s from t0."""
    return PredictedActor("p", Footprint(radius=0.25), [(t0 + 0.1 * k, x, y, 0.0) for k, (x, y) in enumerate(zip(xs, ys))])


def standing_ped(x=3.0, y=2.0):
    return ped_track([x] * 101, [y] * 101)


# --------------------------------------------------------------------------- pieces

def test_extend_to_parks_until_T_and_leaves_input_alone():
    pts = stop().points
    ext = _extend_to(pts, 7.0)
    assert len(pts) == 9 and len(ext) == 21
    assert abs(ext[-1].t - 7.0) < 1e-6 and ext[-1].v == 0.0 and ext[-1].direction == 0
    assert (ext[-1].x, ext[-1].y) == (pts[-1].x, pts[-1].y)
    assert len(_extend_to(pts, 5.5)) == len(pts)


def test_overlap_counts_as_collision_only_while_moving():
    walker = ped_track([3.0 - 0.05 * k for k in range(101)], [2.0] * 101)   # walks into the parked car
    dc = DynamicChecker([walker], PARAMS, 0.0, 0.0)
    c_stop, sep_stop = _check_actors(_extend_to(stop().points, 13.0), dc)
    c_drive, _ = _check_actors(_extend_to(straight("normal").points, 13.0), dc)
    assert not c_stop and sep_stop < 0          # overlap seen, but the ego was standing
    assert c_drive


def test_cost_terms():
    s, d = stop().points, straight("normal").points
    assert math.isclose(_cost(s, False, 1.02, GOAL, {}), 14.96, abs_tol=0.01)   # 0.8 s + 3 * 4.72 m
    assert math.isclose(_cost(d, False, 2.0, GOAL, {}), 11.0, abs_tol=0.01)     # 8 s + 3 * 1 m
    assert _cost(d, True, -0.41, GOAL, {}) > 1000
    assert math.isclose(_cost(d, False, 2.0, GOAL, {"w_progress": 0.0}), 8.0, abs_tol=0.01)


# --------------------------------------------------------------------------- expert_label

def test_clear_road_best_is_driving_and_easy():
    lab = expert_label([straight("normal"), stop()], [], None, GOAL, CFG)
    assert lab.best_uid == "normal" and not lab.is_hard
    assert lab.acceptable_uids == ["normal"]                 # STOP is ~4 worse, outside the margin
    assert lab.min_gt_separation["normal"] == float("inf")


def test_pedestrian_on_every_path_makes_stop_best_and_hard():
    cands = [straight("normal"), straight("avoid_static_0", y=2.2), stop()]
    lab = expert_label(cands, [standing_ped()], None, GOAL, CFG)
    assert lab.best_uid == "stop" and lab.is_hard
    assert lab.collides["normal"] and lab.collides["avoid_static_0"] and not lab.collides["stop"]
    assert "normal" not in lab.acceptable_uids


def test_mirror_paths_are_a_near_tie():
    cands = [straight("normal", y=2.6), straight("avoid_static_0", y=1.4), stop()]
    lab = expert_label(cands, [], None, GOAL, CFG)
    assert set(lab.acceptable_uids) == {"normal", "avoid_static_0"}
    assert lab.acceptable_uids[0] == lab.best_uid


def test_colliding_candidate_is_never_acceptable_even_within_margin():
    cfg = dict(CFG, margin=5000.0)
    lab = expert_label([straight("normal"), stop()], [standing_ped()], None, GOAL, cfg)
    assert lab.best_uid == "stop" and lab.acceptable_uids == ["stop"]


def test_late_collision_is_caught_by_the_common_horizon():
    """A short drive ends at x = 2 (t = 7); a pedestrian arrives next to that spot at t = 9.
    Judged only over its own 2 s, the short drive would look clear; stretched to the longest
    candidate (t = 15) the parked car is seen to be too close."""
    short = straight("normal", n=21)                       # ends at x = 2.0, t = 7.0
    longer = straight("avoid_static_0", y=3.5, n=101)      # ends at t = 15
    arrive = ped_track([2.3] * 141, [6.0] * 40 + [2.0] * 101)   # far away, then at the end point from t = 9
    lab = expert_label([short, longer, stop()], [arrive], None, GOAL, CFG)
    assert lab.min_gt_separation["normal"] < 0.5           # seen only because of the stretch to t = 15


def test_expert_and_geometric_differ_when_the_pedestrian_stops_midway():
    """Prediction: the pedestrian keeps crossing into the lane. Truth: it stops on the kerb."""
    ys_pred = [4.0 - 0.04 * k for k in range(151)]             # 0.4 m/s, reaches the lane (y = 2) at t = 10
    ys_true = [max(3.0, y) for y in ys_pred]                   # truth: stops on the kerb at y = 3
    pred, truth = ped_track([3.0] * 151, ys_pred), ped_track([3.0] * 151, ys_true)
    cands = [straight("normal", v=0.5), stop()]                # drive passes x = 3 around t = 9-10
    geo = geometric_score(cands, [pred], None, GOAL, CFG)
    lab = expert_label(cands, [truth], None, GOAL, CFG)
    assert lab.best_uid == "normal" and not lab.collides["normal"]
    assert max(geo, key=geo.get) == "stop"                     # E1 is fooled by its prediction


def test_geometric_score_is_minus_the_expert_cost_with_the_same_actors():
    cands = [straight("normal"), stop()]
    lab = expert_label(cands, [standing_ped()], None, GOAL, CFG)
    geo = geometric_score(cands, [standing_ped()], None, GOAL, CFG)
    assert geo == lab.scores


def test_label_json_roundtrip_with_no_actors():
    lab = expert_label([straight("normal"), stop()], [], None, GOAL, CFG)
    text = json.dumps(label_to_dict(lab), allow_nan=False)    # inf must not reach the file
    assert label_from_dict(json.loads(text)) == lab


def test_real_candidates_in_the_box_scene():
    grid, ego, goal, actors = box_scene()
    cands = generate_candidates(ego, goal, grid, actors, make_planner())
    lab = expert_label(cands, [], grid, goal, CFG)
    uids = {c.uid for c in cands}
    assert lab.best_uid in uids and set(lab.acceptable_uids) <= uids
    assert lab.best_uid in {c.uid for c in driving(cands)}    # nobody around: drive, don't stop
    assert next(c for c in cands if c.uid == lab.best_uid).kind != CandidateKind.STOP
