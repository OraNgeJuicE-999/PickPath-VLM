"""Tests for scripts/build_vlm_dataset.py and the Isaac camera fields in data/collect.py,
with a synthetic frame and a fake camera (no Isaac needed).

Run from the repo root:  PYTHONPATH=. python3 -m pytest tests/test_vlm_dataset_build.py -v
"""
import importlib.util
import json
import os
import types

import numpy as np
import pytest
from PIL import Image

from vlm_jetracer.common.types import Candidate, CandidateKind, EgoState, Goal, Observation, TrajectoryPoint
from vlm_jetracer.data import collect
from vlm_jetracer.data.records import append_jsonl, candidate_to_dict

_spec = importlib.util.spec_from_file_location(
    "build_vlm_dataset", os.path.join(os.path.dirname(__file__), "..", "scripts", "build_vlm_dataset.py"))
bvd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bvd)

W, H = 640, 480
K = [[554.0, 0.0, 320.0], [0.0, 554.0, 240.0], [0.0, 0.0, 1.0]]
# camera 0.3 m above the world origin, looking along +x (USD camera: -Z forward, +Y up, +X right)
T = [[0.0, 0.0, -1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.3], [0.0, 0.0, 0.0, 1.0]]


def line(uid, pts, kind=CandidateKind.OTHER):
    return Candidate(uid, [TrajectoryPoint(x, y, 0.0, 0.5, 0.2 * i) for i, (x, y) in enumerate(pts)], kind)


def cands():
    ahead = line("normal", [(0.5 + 0.25 * i, 0.0) for i in range(12)])
    left = line("avoid_static_0", [(0.5 + 0.25 * i, 0.08 * i) for i in range(12)])
    behind = line("wide_static_0", [(-0.5 - 0.25 * i, 0.0) for i in range(8)])     # never in view
    stop = line("stop", [(0.0, 0.0)], CandidateKind.STOP)
    return [ahead, left, behind, stop]


def write_dataset(d, best_by_rid, camera=True):
    os.makedirs(os.path.join(d, "frames", "h0"), exist_ok=True)
    os.makedirs(os.path.join(d, "splits"), exist_ok=True)
    frame = np.full((H, W, 3), 90, np.uint8)
    frame[H // 2:] = 150                                      # "floor"
    Image.fromarray(frame).save(os.path.join(d, "frames", "h0", "s0_t000.00.png"))
    for i, (rid, best) in enumerate(best_by_rid.items()):
        rec = {"record_id": rid, "scene_hash": "h0", "level": 1, "t": float(i),
               "ego": {"x": 0.0, "y": 0.0, "yaw": 0.0, "v": 0.4, "steer": 0.0, "t": float(i)},
               "goal": {"x": 4.0, "y": 0.0, "yaw": None, "tol_xy": 0.3, "tol_yaw": None},
               "actors": [], "candidates": [candidate_to_dict(c) for c in cands()],
               "rgb_paths": ["/somewhere/else/s0_t000.00.png"]}
        if camera:
            rec.update(rgb_relpaths=["frames/h0/s0_t000.00.png"], rgb_times=[float(i)],
                       camera={"K": K, "T_cam_to_world": T, "convention": "usd"})
        append_jsonl(os.path.join(d, "records.jsonl"), rec)
        append_jsonl(os.path.join(d, "labels.jsonl"), {"record_id": rid, "label": {
            "best_uid": best, "acceptable_uids": [best, "normal"] if best != "normal" else ["normal"],
            "scores": {"normal": -1.0}, "collides": {"normal": False}, "min_gt_separation": {},
            "is_hard": best != "normal", "margin": 1.0}})
    with open(os.path.join(d, "splits", "train.txt"), "w") as f:
        f.write("\n".join(best_by_rid) + "\n")


def load(path):
    return [json.loads(x) for x in open(path)]


def test_projection_matches_camera_convention():
    u, v, ok = bvd.project_ground([(2.0, 0.0), (2.0, 0.5), (-1.0, 0.0)], K, T)
    assert ok.tolist() == [True, True, False]                 # behind the camera is dropped
    assert u[0] == pytest.approx(320.0) and v[0] > 240.0      # straight ahead, below the horizon
    assert u[1] < u[0]                                        # +y (left) is left in the image


def test_build_samples_letters_answers_visibility(tmp_path):
    d = str(tmp_path / "ds")
    write_dataset(d, {"r_normal": "normal", "r_stop": "stop", "r_hidden": "wide_static_0"})
    m = bvd.build(d, n_shuffles=2, seed=3, splits=["train"])
    rows = load(os.path.join(d, "vlm", "train.jsonl"))
    assert len(rows) == 6 and m["splits"]["train"]["records"] == 3
    for s in rows:
        assert s["inputs"]["options"][-1] == "STOP" and len(s["inputs"]["options"]) == 4
        assert s["meta"]["id_map"][s["target"]["answer_letter"]] == {"r_normal": "normal", "r_stop": "stop",
                                                                     "r_hidden": "wide_static_0"}[s["record_id"]]
        for x in s["target"]["acceptable_letters"]:
            assert x in s["meta"]["id_map"]
        hidden = [x for x, u in s["meta"]["id_map"].items() if u == "wide_static_0"]
        assert s["inputs"]["hidden_letters"] == hidden            # the reverse path is flagged, not dropped
        assert all(s["inputs"]["visible"][x] for x in s["inputs"]["visible"] if x not in hidden)
        assert s["inputs"]["goal"]["bearing_deg"] == 0.0 and s["inputs"]["goal"]["in_view_px"] is not None
        img = Image.open(os.path.join(d, "vlm", s["image"]))
        assert img.size == (W, H)
        # no privileged info in the model inputs
        assert not ({"scores", "collides", "min_gt_separation", "best_uid", "is_hard"} & set(s["inputs"]))
    by = {(s["record_id"], s["shuffle"]): s for s in rows}
    assert by[("r_stop", 0)]["target"]["answer_letter"] == "STOP"
    assert by[("r_hidden", 0)]["target"]["answer_visible"] is False
    st = m["splits"]["train"]
    assert st["answer_stop"] == 1 and st["answer_hidden"] == 1 and st["multi_option"] == 3
    # overlay actually drew something on the floor
    src = np.asarray(Image.open(os.path.join(d, "frames", "h0", "s0_t000.00.png")), int)
    out = np.asarray(Image.open(os.path.join(d, "vlm", by[("r_normal", 0)]["image"])), int)
    assert (np.abs(out - src).sum(2) > 0)[H // 2:].sum() > 500


def test_build_is_reproducible_and_shuffles_differ(tmp_path):
    d = str(tmp_path / "ds")
    write_dataset(d, {f"r{i}": "normal" for i in range(12)})
    a = load(os.path.join(d, "vlm", "train.jsonl")) if bvd.build(d, n_shuffles=2, seed=1, splits=["train"],
                                                                 write_images=False) else None
    b = load(os.path.join(d, "vlm", "train.jsonl")) if bvd.build(d, n_shuffles=2, seed=1, splits=["train"],
                                                                 write_images=False) else None
    assert [s["meta"]["id_map"] for s in a] == [s["meta"]["id_map"] for s in b]
    assert len({json.dumps(s["meta"]["id_map"], sort_keys=True) for s in a}) > 1    # letters really shuffle
    assert len({s["target"]["answer_letter"] for s in a}) > 1                        # answer not always "A"
    assert all(s["image"] is None for s in a)


def test_records_without_camera_are_counted_not_crashing(tmp_path):
    d = str(tmp_path / "ds")
    write_dataset(d, {"r0": "normal"}, camera=False)
    m = bvd.build(d, splits=["train"])
    assert m["splits"]["train"].get("skip_no_camera") == 1
    assert load(os.path.join(d, "vlm", "train.jsonl")) == []


def test_depth_hides_paths_behind_geometry(tmp_path):
    """A wall 1.5 m ahead (depth image) hides the straight path behind it: fewer points drawn, and a
    path fully behind it is flagged not visible (but still in the field of view)."""
    d = str(tmp_path / "ds")
    write_dataset(d, {"r0": "normal"})
    depth = np.full((H, W), np.inf, np.float32)
    depth[:, :] = 1.5                                         # a wall filling the view at 1.5 m
    far = line("normal", [(3.0 + 0.25 * i, 0.0) for i in range(6)])
    vis, frac, fov = bvd.visibility(far, K, T, W, H, depth)
    assert fov and not vis and frac == 0.0
    vis0, frac0, _ = bvd.visibility(far, K, T, W, H, None)
    assert vis0 and frac0 > 0.9
    # build picks up the depth PNG next to the frame (uint16 mm)
    Image.fromarray((depth * 1000).astype(np.uint16)).save(os.path.join(d, "frames", "h0", "s0_t000.00.depth.png"))
    bvd.build(d, splits=["train"])
    s = load(os.path.join(d, "vlm", "train.jsonl"))[0]
    assert s["meta"]["depth_used"] is True
    letter = next(x for x, u in s["meta"]["id_map"].items() if u == "normal")
    assert s["inputs"]["visible_frac"][letter] < 0.5 and s["inputs"]["in_fov"][letter]
    bvd.build(d, splits=["train"], use_depth=False)
    s = load(os.path.join(d, "vlm", "train.jsonl"))[0]
    assert s["meta"]["depth_used"] is False and s["inputs"]["visible_frac"][letter] > 0.9


def test_collect_camera_info_writes_index(tmp_path):
    out = str(tmp_path / "ds")
    fdir = os.path.join(out, "frames", "h0")
    os.makedirs(fdir)
    obs = Observation(t=2.0, ego=EgoState(1.0, 2.0, 0.3), goal=Goal(5.0, 2.0), grid=None, actors=[],
                      rgb_paths=[os.path.join(fdir, "s1_t002.00.png")], rgb_times=[2.0])
    sim = types.SimpleNamespace(camera_extrinsics=lambda: np.eye(4))
    info = collect._camera_info(sim, out, obs)
    assert info["rgb_relpaths"] == ["frames/h0/s1_t002.00.png"] and info["rgb_times"] == [2.0]
    assert info["depth_relpaths"] == [None]                   # no depth PNG saved next to the frame
    assert np.asarray(info["camera"]["K"]).shape == (3, 3)
    assert info["camera"]["T_cam_to_world"] == np.eye(4).tolist()
    idx = load(os.path.join(fdir, "index.jsonl"))
    assert idx[0]["t"] == 2.0 and idx[0]["ego"]["x"] == 1.0
    # kinematic sim (no camera) -> nothing added, old records unchanged
    obs.rgb_paths = []
    assert collect._camera_info(types.SimpleNamespace(), out, obs) is None


def test_report_writes_stats_and_grid(tmp_path):
    d = str(tmp_path / "ds")
    write_dataset(d, {"r0": "normal", "r1": "stop"})
    bvd.build(d, splits=["train"])
    text = bvd.write_report(os.path.join(d, "vlm"), str(tmp_path / "rep"))
    assert "| train | 2 |" in text
    assert os.path.exists(tmp_path / "rep" / "sample_grid.png")


def test_difficulty_and_sample_weight():
    lab = {"best_uid": "a", "acceptable_uids": ["a", "stop"]}
    cm, unsafe, ad = bvd.difficulty(["a", "b"], lab)
    assert cm and unsafe == ["b"] and ad == 0.5
    assert bvd.difficulty(["a"], lab)[0] is False
    assert bvd.difficulty([], lab) == (False, [], 1.0)
    assert bvd.sample_weight(False, False, 1) == 1.0
    assert bvd.sample_weight(True, True, 2) == 5.0
    assert bvd.sample_weight(False, True, 0) == 0.25


def test_camera_from_ego_matches_isaac_convention():
    T = bvd.camera_from_ego({"x": 1.0, "y": 2.0, "yaw": 0.0})
    assert np.allclose(T[:3, :3], [[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
    assert np.allclose(T[:3, 3], [1.2914, 2.04, 0.21])
    assert bvd.actor_visible(4.0, 2.0, "pedestrian", K, bvd.camera_from_ego({"x": 0, "y": 2.0, "yaw": 0}), W, H)
    assert not bvd.actor_visible(-3.0, 2.0, "pedestrian", K, bvd.camera_from_ego({"x": 0, "y": 2.0, "yaw": 0}), W, H)


def test_difficulty_meta_finds_the_visible_hazard(tmp_path):
    """Path 'normal' (straight ahead) is unsafe because a person walks onto it; the person stands
    3 m ahead now -> hazard_kind actor, visible. Path 'avoid_static_0' is acceptable."""
    rec = {"record_id": "r", "ego": {"x": 0.0, "y": 0.0, "yaw": 0.0, "v": 0.0},
           "candidates": [candidate_to_dict(c) for c in cands()[:2] + cands()[3:]],
           "actors": [{"actor_id": "p", "kind": "pedestrian", "footprint": {"length": 0, "width": 0, "radius": 0.25},
                       "history": [[0.0, 2.0, 1.0, 0.0]]}],
           "camera": {"K": K, "T_cam_to_world": T}, "category": "close_pedestrian"}
    priv = {"gt_actor_futures": [{"actor_id": "p", "future": [[0.1 * i, 2.0, 1.0 - 0.1 * i, 0.0] for i in range(40)]}]}
    lab = {"best_uid": "avoid_static_0", "acceptable_uids": ["avoid_static_0"]}
    m = bvd.difficulty_meta(rec, lab, priv, "hard")
    assert m["category"] == "close_pedestrian" and m["tier"] == "hard" and m["choice_matters"]
    assert m["hazard_kind"] == "actor" and m["hazard_actors"] == ["p"] and m["hazard_visible"]
    assert m["sample_weight"] == 3.0
    # same, but the person is behind the robot now -> not visible
    rec["actors"][0]["history"] = [[0.0, -2.0, 1.0, 0.0]]
    assert bvd.difficulty_meta(rec, lab, priv, "hard")["hazard_visible"] is False
    # nothing unsafe
    lab2 = {"best_uid": "normal", "acceptable_uids": ["normal", "avoid_static_0"]}
    m2 = bvd.difficulty_meta(rec, lab2, priv, "easy")
    assert m2["hazard_kind"] == "none" and not m2["choice_matters"] and m2["category"] == "close_pedestrian"


def test_augment_only_adds_fields(tmp_path):
    d = str(tmp_path / "ds")
    write_dataset(d, {"r0": "normal", "r1": "stop"})
    for rid in ("r0", "r1"):
        append_jsonl(os.path.join(d, "privileged.jsonl"), {"record_id": rid, "gt_actor_futures": []})
    bvd.build(d, splits=["train"])
    before = load(os.path.join(d, "vlm", "train.jsonl"))
    img = open(os.path.join(d, "vlm", before[0]["image"]), "rb").read()
    bvd.augment(d, tier="easy", splits=["train"])
    after = load(os.path.join(d, "vlm", "train.jsonl"))
    added = {"tier", "category", "choice_matters", "n_unsafe_driving", "always_drive_safe", "hazard_kind",
             "hazard_actors", "hazard_visible", "any_actor_visible", "sample_weight"}
    for b, a in zip(before, after):
        assert set(a["meta"]) - set(b["meta"]) == added
        a = json.loads(json.dumps(a))
        for k in added:
            del a["meta"][k]
        assert a == b
    assert after[0]["meta"]["category"] == "base" and after[0]["meta"]["tier"] == "easy"
    assert open(os.path.join(d, "vlm", before[0]["image"]), "rb").read() == img


def test_keep_filter_is_deterministic_and_counts(tmp_path):
    assert bvd.keep_record("x", 1.0) and not bvd.keep_record("x", 0.0)
    ks = [bvd.keep_record(f"r{i}", 0.3) for i in range(2000)]
    assert ks == [bvd.keep_record(f"r{i}", 0.3) for i in range(2000)] and 0.25 < sum(ks) / 2000 < 0.35
    d = str(tmp_path / "ds")
    write_dataset(d, {f"r{i}": "normal" for i in range(10)} | {"rs": "stop"})
    for rid in [f"r{i}" for i in range(10)] + ["rs"]:
        append_jsonl(os.path.join(d, "privileged.jsonl"), {"record_id": rid, "gt_actor_futures": []})
    m = bvd.build(d, splits=["train"], tier="hard", keep={"cm": 1.0, "easy": 0.0, "stop": 1.0})
    st = m["splits"]["train"]                     # every "normal" record here has unsafe paths -> cm
    assert st["raw_cm"] == 10 and st["raw_stop"] == 1 and st["records"] == 11 and m["keep"]["easy"] == 0.0
    m = bvd.build(d, splits=["train"], tier="hard", keep={"cm": 0.0})
    rows = load(os.path.join(d, "vlm", "train.jsonl"))
    assert m["splits"]["train"]["filtered_cm"] == 10 and [r["record_id"] for r in rows] == ["rs"]
