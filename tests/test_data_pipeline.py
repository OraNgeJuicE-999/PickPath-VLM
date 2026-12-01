"""Specs for M3b data plumbing: scene generator, kinematic sim, collect, label (with a dummy
scorer), split. The real expert scorer has its own tests once written.

Run from the repo root:  PYTHONPATH=. python3 -m pytest tests/test_data_pipeline.py -v
"""
import json
import os
import random

import numpy as np
import pytest
import yaml

from tests.test_hybrid_st_astar import PARAMS, make_planner
from vlm_jetracer.common.types import Candidate, CandidateKind, ExpertLabel, TrajectoryPoint
from vlm_jetracer.data import collect, label, split
from vlm_jetracer.data.records import (candidate_from_dict, candidate_to_dict, load_grid,
                                       read_jsonl)
from vlm_jetracer.sim.kinematic_sim import KinematicSim
from vlm_jetracer.sim.scene_generator import (actor_gt_trajectory, build_grid, sample_scene,
                                              scene_fingerprints, scene_hash)

with open("configs/planner.yaml") as _f:
    PRED_CFG = yaml.safe_load(_f)["prediction"]
with open("configs/data.yaml") as _f:
    COLLECT_CFG = dict(yaml.safe_load(_f)["collect"], policy="planner")


def scene(level, seed):
    return sample_scene(level, np.random.default_rng(seed))


def ped_scene(behaviour="constant"):
    """Hand-made scene: empty road, one pedestrian crossing at x=3 (walking up, 1 m/s, no delay)."""
    s = scene(0, 0)
    s["boxes"] = []
    s.update(level=1, W=8.0, road_lo=1.5, road_hi=4.5, start={"x": 0.6, "y": 3.0, "yaw": 0.0},
             goal={"x": 7.3, "y": 3.0, "tol_xy": 0.3})
    segs = [{"until": 0.0, "vx": 0.0, "vy": 0.0}, {"until": 3.2, "vx": 0.0, "vy": 1.0},
            {"until": None, "vx": 0.0, "vy": 0.0}]
    s["actors"] = [{"id": "a0", "kind": "pedestrian", "x0": 3.0, "y0": 1.4, "behaviour": behaviour,
                    "segments": segs}]
    return s


# --------------------------------------------------------------------------- scene generator

def test_scenes_are_reproducible_and_hash_stable():
    assert scene(2, 7) == scene(2, 7)
    assert scene_hash(scene(2, 7)) == scene_hash(scene(2, 7))
    assert scene_hash(scene(2, 7)) != scene_hash(scene(2, 8))
    json.dumps(scene(3, 1))                                    # plain JSON, storable


def test_levels_add_one_factor_at_a_time():
    for seed in range(20):
        assert scene(0, seed)["actors"] == [] and len(scene(0, seed)["boxes"]) >= 1
        assert len(scene(1, seed)["actors"]) == 1
        assert all(a["behaviour"] == "constant" for a in scene(1, seed)["actors"])
        assert 1 <= len(scene(3, seed)["actors"]) <= 2
    assert any(a["behaviour"] != "constant" for seed in range(30) for a in scene(2, seed)["actors"])


def test_actor_trajectory_follows_its_script():
    s = ped_scene()
    tr = actor_gt_trajectory(s["actors"][0], 5.0)
    assert tr[0][:3] == (0.0, 3.0, 1.4)
    t, x, y, yaw = tr[20]                                      # 2 s at 1 m/s up
    assert (t, x) == (2.0, 3.0) and y == pytest.approx(3.4) and yaw == pytest.approx(np.pi / 2)
    assert tr[-1][2] == pytest.approx(1.4 + 3.2)              # stops after 3.2 s


def test_grid_has_road_walls_and_boxes():
    s = scene(0, 3)
    g = build_grid(s)
    assert g.data[0, :].all() and g.data[-1, :].all()          # road edges
    b = s["boxes"][0]
    assert g.data[int((b["y"] + b["h"] / 2) / 0.05), int((b["x"] + b["w"] / 2) / 0.05)]


# --------------------------------------------------------------------------- kinematic sim

def test_observation_has_no_future_and_privileged_has_it():
    sim = KinematicSim(PARAMS)
    sim.reset(ped_scene())
    sim.t = 2.0
    obs, priv = sim.observe()
    assert all(p[0] <= 2.0 + 1e-9 for p in obs.actors[0].history)
    assert obs.actors[0].history[-1][0] == pytest.approx(2.0)
    fut = priv["gt_actor_futures"][0].future
    assert fut[0][0] == pytest.approx(2.0) and fut[-1][0] > 2.0


def _straight(x0=0.6, y=3.0, v=0.8, n=40):
    return Candidate("s", [TrajectoryPoint(x0 + i * v * 0.1, y, 0.0, v, i * 0.1) for i in range(n + 1)])


def test_execute_moves_the_ego_along_the_candidate():
    sim = KinematicSim(PARAMS)
    s = ped_scene()
    s["actors"] = []
    sim.reset(s)
    sim.execute(_straight(), 1.0)
    assert sim.t == pytest.approx(1.0)
    assert sim.ego.x == pytest.approx(1.4) and sim.ego.y == 3.0 and not sim.collided


def test_collision_counts_only_when_the_ego_moves():
    sim = KinematicSim(PARAMS)
    sim.reset(ped_scene())                                     # ped is on the line y=3 at t~1.2-2.0 s
    sim.execute(_straight(x0=1.6), 4.0)                        # car front reaches x=3 at t~1.3 s
    assert sim.collided
    sim.reset(ped_scene())
    stopped = Candidate("stop", [TrajectoryPoint(2.8, 3.0, 0.0, 0.0, 0.0, 0.0, 0)], CandidateKind.STOP)
    sim.ego = sim.ego.__class__(2.8, 3.0, 0.0)
    sim.execute(stopped, 4.0)                                  # ped walks INTO the stopped car
    assert not sim.collided and sim.contacts_while_stopped > 0


# --------------------------------------------------------------------------- records / collect

def test_candidate_roundtrip():
    c = Candidate("x", [TrajectoryPoint(1.0, 2.0, 0.5, 0.8, 3.0, 0.1, 1)], CandidateKind.STOP,
                  {"min_actor_separation_m": float("inf"), "length_m": 1.5}, False, "curvature")
    d = json.loads(json.dumps(candidate_to_dict(c)))
    back = candidate_from_dict(d)
    assert back.uid == "x" and back.kind == CandidateKind.STOP and not back.valid
    assert back.reject_reason == "curvature" and back.metrics["min_actor_separation_m"] == float("inf")
    assert back.points[0] == c.points[0]


@pytest.fixture(scope="module")
def collected(tmp_path_factory):
    """Two scenes collected into a temp dir (level 0 and the hand-made pedestrian scene)."""
    out = str(tmp_path_factory.mktemp("data"))
    planner = make_planner()
    cfg = dict(COLLECT_CFG, record_prob_easy=1.0)              # record everything: deterministic counts
    stats = [collect.collect_scene(s, seed, planner, PARAMS, PRED_CFG, cfg, out, random.Random(seed))
             for seed, s in [(1, scene(0, 4)), (2, ped_scene())]]
    return out, stats


def test_collect_writes_matching_records_and_privileged(collected):
    out, stats = collected
    recs = list(read_jsonl(os.path.join(out, "records.jsonl")))
    priv = list(read_jsonl(os.path.join(out, "privileged.jsonl")))
    assert len(recs) == len(priv) == sum(s["records"] for s in stats) > 0
    assert [r["record_id"] for r in recs] == [p["record_id"] for p in priv]
    for s in stats:
        assert os.path.exists(os.path.join(out, "scenes", f"{s['hash']}.json"))
        assert load_grid(out, s["hash"]).data.any()


def test_records_hold_no_privileged_data(collected):
    out, _ = collected
    for r in read_jsonl(os.path.join(out, "records.jsonl")):
        assert "gt_actor_futures" not in r and "label" not in r
        for a in r["actors"]:
            assert all(p[0] <= r["t"] + 1e-6 for p in a["history"]), "actor history reaches into the future"
        assert r["candidates"][-1]["kind"] == "stop"


def test_should_record_prefers_hard_decisions():
    cfg = {"record_prob_easy": 0.0, "record_prob_hard": 1.0, "near_actor_m": 1.0}
    one = [Candidate("normal", []), Candidate("stop", [], CandidateKind.STOP)]
    two = [Candidate("normal", []), Candidate("alt", []), Candidate("stop", [], CandidateKind.STOP)]
    near = [Candidate("normal", [], metrics={"min_actor_separation_m": 0.5}),
            Candidate("stop", [], CandidateKind.STOP)]
    r = random.Random(0)
    assert not collect.should_record(one, r, cfg)
    assert collect.should_record(two, r, cfg) and collect.should_record(near, r, cfg)


# --------------------------------------------------------------------------- label

def _dummy_scorer(cands, futures, grid, goal, cfg):
    assert "params" in cfg and grid.data.any() and isinstance(futures, list)
    return ExpertLabel(best_uid=cands[-1].uid, acceptable_uids=[cands[-1].uid], is_hard=len(cands) > 2)


def test_label_writes_one_label_per_record(collected):
    out, _ = collected
    s = label.label_all(out, _dummy_scorer)
    labs = list(read_jsonl(os.path.join(out, "labels.jsonl")))
    assert s["labelled"] == len(labs) == len(list(read_jsonl(os.path.join(out, "records.jsonl"))))
    assert all(lab["label"]["best_uid"] == "stop" for lab in labs)


def test_label_rejects_unknown_uids_and_keeps_old_labels(collected):
    out, _ = collected
    label.label_all(out, _dummy_scorer)
    before = open(os.path.join(out, "labels.jsonl")).read()
    with pytest.raises(ValueError):
        label.label_all(out, lambda c, f, g, goal, cfg: ExpertLabel(best_uid="nope"))
    assert open(os.path.join(out, "labels.jsonl")).read() == before


# --------------------------------------------------------------------------- split

FRACTIONS = {"train": 0.5, "val": 0.0, "test": 0.25, "final_test": 0.25}


def test_split_by_scene_and_deterministic(collected):
    out, _ = collected
    ids1 = split.make_splits(out, FRACTIONS, "s1")
    ids2 = split.make_splits(out, FRACTIONS, "s1")
    assert ids1 == ids2
    scene_of = {}
    for s, rids in ids1.items():
        for rid in rids:
            h = rid.split("_")[0]
            assert scene_of.setdefault(h, s) == s, "one scene's records ended up in two splits"
    assert sum(len(v) for v in ids1.values()) == len(list(read_jsonl(os.path.join(out, "records.jsonl"))))


def test_final_test_stays_frozen(collected):
    out, _ = collected
    frozen = json.load(open(os.path.join(out, "splits", "scenes.json")))["final_test"]
    split.make_splits(out, FRACTIONS, "a-different-salt")
    assert json.load(open(os.path.join(out, "splits", "scenes.json")))["final_test"] == frozen


def test_leakage_check_catches_copied_parameters():
    a, b = scene(2, 1), scene(2, 2)
    b["actors"] = [dict(a["actors"][0])] if a["actors"] else b["actors"]   # copy a's actor script
    if not a["actors"]:
        pytest.skip("seed has no actor")
    cfgs = {scene_hash(a): a, scene_hash(b): b}
    with pytest.raises(split.LeakageError):
        split.check_leakage({"train": [scene_hash(a)], "test": [scene_hash(b)]}, cfgs)
    split.check_leakage({"train": [scene_hash(a), scene_hash(b)], "test": []}, cfgs)   # same split: fine
    assert scene_fingerprints(a) & scene_fingerprints(b)
