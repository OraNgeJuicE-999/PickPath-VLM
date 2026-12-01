"""Scene randomization: static boxes + moving actors (crossing pedestrians, oncoming cars).

Pure Python, no Isaac. A scene config is a plain dict (JSON-serialisable), fully determined by
(level, seed), so it can be stored, hashed and replayed. Isaac scenes can later be described by
the same dict and loaded by sim/isaac_bridge.py.

Levels (one new randomization factor at a time):
  0  static boxes only
  1  + one actor moving at constant velocity (the predictor is right)
  2  + the actor may CHANGE its motion (pedestrian: stop midway / turn back; car: brake / swerve),
       so the constant-velocity predictor is wrong,
       the expert (true future) is right. This is where a learned selector can beat the planner.
  3  + up to two actors

Actor ground-truth motion is a list of "segments" [{"until": t, "vx": .., "vy": ..}], integrated
by actor_gt_trajectory(); the last segment lasts forever.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import List

import numpy as np

from ..common.types import Footprint, OccupancyGrid

RES = 0.05            # m per grid cell
PED_RADIUS = 0.25
CAR_FOOTPRINT = (0.45, 0.30)   # length, width


def _r(x: float) -> float:
    """Round stored floats so configs (and their hashes) are stable."""
    return round(float(x), 3)


def sample_scene(level: int, rng: np.random.Generator) -> dict:
    """Random scene of the given level. Placement is not guaranteed solvable: the collector
    re-samples if the planner can't find a first path."""
    W = _r(rng.uniform(8.0, 10.0))
    H = 6.0
    road_lo = _r(rng.uniform(1.0, 1.6))           # walls below road_lo and above road_hi
    road_hi = _r(H - rng.uniform(1.0, 1.6))
    mid = (road_lo + road_hi) / 2
    start = {"x": 0.6, "y": _r(mid + rng.uniform(-0.4, 0.4)), "yaw": 0.0}
    goal = {"x": _r(W - 0.7), "y": _r(mid + rng.uniform(-0.6, 0.6)), "tol_xy": 0.3}

    boxes = []
    for _ in range(int(rng.integers(0 if level >= 1 else 1, 3))):     # level 0 has at least one box
        w, h = _r(rng.uniform(0.4, 1.0)), _r(rng.uniform(0.4, 1.0))
        x = _r(rng.uniform(2.0, W - 2.5))
        y = _r(rng.uniform(road_lo + 0.2, road_hi - 0.2 - h))
        boxes.append({"x": x, "y": y, "w": w, "h": h})               # (x, y) = lower-left corner

    actors = []
    n_actors = 0 if level == 0 else (1 if level < 3 else int(rng.integers(1, 3)))
    for k in range(n_actors):
        actors.append(_sample_actor(f"a{k}", level, W, road_lo, road_hi, rng))

    return {"level": int(level), "W": W, "H": H, "road_lo": road_lo, "road_hi": road_hi,
            "start": start, "goal": goal, "boxes": boxes, "actors": actors}


def _sample_actor(actor_id: str, level: int, W: float, lo: float, hi: float, rng) -> dict:
    behaviours = ["constant"] if level < 2 else ["constant", "constant", "stop_midway", "turn_back"]
    if rng.random() < 0.5:                                           # crossing pedestrian
        x = _r(rng.uniform(2.5, W - 2.5))
        up = bool(rng.random() < 0.5)
        # Starts on the sidewalk, 0.1-1.5 m off the road edge. Far starts are already walking when
        # the car first sees them (fair for the predictor); kerb starts may wait, then step out
        # ("darting", the hard case). The sidewalk is a wall cell in the grid: actors may walk there.
        approach = _r(rng.uniform(0.1, 1.5))
        y0 = lo - approach if up else hi + approach
        y_far = hi + 0.1 if up else lo - 0.1
        speed = _r(rng.uniform(0.5, 1.2)) * (1 if up else -1)
        delay = _r(rng.uniform(0.0, 3.0)) if approach < 0.5 else 0.0
        behaviour = str(rng.choice(behaviours))
        segs = [{"until": delay, "vx": 0.0, "vy": 0.0}]
        cross_t = delay + abs(y_far - y0) / abs(speed)
        t_mid = delay + abs((lo + hi) / 2 - y0) / abs(speed)
        if behaviour == "stop_midway":
            pause = _r(rng.uniform(1.0, 3.0))
            segs += [{"until": _r(t_mid), "vx": 0.0, "vy": speed},
                     {"until": _r(t_mid + pause), "vx": 0.0, "vy": 0.0},
                     {"until": _r(cross_t + pause), "vx": 0.0, "vy": speed}]
        elif behaviour == "turn_back":
            segs += [{"until": _r(t_mid), "vx": 0.0, "vy": speed},
                     {"until": _r(2 * t_mid - delay), "vx": 0.0, "vy": -speed}]
        else:
            segs += [{"until": _r(cross_t), "vx": 0.0, "vy": speed}]
        segs.append({"until": None, "vx": 0.0, "vy": 0.0})          # then stands off the road
        return {"id": actor_id, "kind": "pedestrian", "x0": x, "y0": _r(y0), "behaviour": behaviour,
                "segments": segs}

    # oncoming car, driving -x in a lane
    y = _r(rng.uniform(lo + 0.4, hi - 0.4))
    speed = _r(rng.uniform(0.4, 0.9))
    car_behaviours = ["constant"] if level < 2 else ["constant", "constant", "brake", "swerve"]
    behaviour = str(rng.choice(car_behaviours))
    if behaviour == "brake":
        t_brake = _r(rng.uniform(1.0, 4.0))
        pause = _r(rng.uniform(1.0, 4.0))
        segs = [{"until": t_brake, "vx": -speed, "vy": 0.0},
                {"until": _r(t_brake + pause), "vx": 0.0, "vy": 0.0},
                {"until": None, "vx": -speed, "vy": 0.0}]
    elif behaviour == "swerve":                                      # car drifts ~0.5 m sideways
        t_sw = _r(rng.uniform(1.0, 4.0))
        side = 1.0 if y < (lo + hi) / 2 else -1.0
        segs = [{"until": t_sw, "vx": -speed, "vy": 0.0},
                {"until": _r(t_sw + 1.0), "vx": -speed, "vy": 0.5 * side},
                {"until": None, "vx": -speed, "vy": 0.0}]
    else:
        segs = [{"until": None, "vx": -speed, "vy": 0.0}]
    return {"id": actor_id, "kind": "vehicle", "x0": _r(W - 0.5), "y0": y, "behaviour": behaviour,
            "segments": segs}


def actor_footprint(actor_cfg: dict) -> Footprint:
    if actor_cfg["kind"] == "pedestrian":
        return Footprint(radius=PED_RADIUS)
    return Footprint(length=CAR_FOOTPRINT[0], width=CAR_FOOTPRINT[1])


def actor_gt_trajectory(actor_cfg: dict, t_end: float, dt: float = 0.1) -> List[tuple]:
    """Ground-truth (t, x, y, yaw) every dt from t = 0 to t_end. Yaw follows the motion direction
    (kept from the last moving segment while standing still)."""
    out = []
    x, y = actor_cfg["x0"], actor_cfg["y0"]
    segs = actor_cfg["segments"]
    first_moving = next((s for s in segs if abs(s["vx"]) + abs(s["vy"]) > 1e-9), None)
    yaw = math.atan2(first_moving["vy"], first_moving["vx"]) if first_moving else 0.0
    n = int(round(t_end / dt))
    for i in range(n + 1):
        t = i * dt
        out.append((round(t, 6), x, y, yaw))
        seg = next(s for s in segs if s["until"] is None or t < s["until"])
        if abs(seg["vx"]) + abs(seg["vy"]) > 1e-9:
            yaw = math.atan2(seg["vy"], seg["vx"])
        x += seg["vx"] * dt
        y += seg["vy"] * dt
    return out


def build_grid(scene: dict) -> OccupancyGrid:
    """Static occupancy grid: road-edge walls + boxes. (In Isaac this comes from lidar instead.)"""
    W, H = scene["W"], scene["H"]
    data = np.zeros((int(round(H / RES)), int(round(W / RES))), bool)
    data[: int(round(scene["road_lo"] / RES)), :] = True
    data[int(round(scene["road_hi"] / RES)):, :] = True
    for b in scene["boxes"]:
        ix0, iy0 = int(b["x"] / RES), int(b["y"] / RES)
        data[iy0: iy0 + int(round(b["h"] / RES)), ix0: ix0 + int(round(b["w"] / RES))] = True
    return OccupancyGrid(data=data, resolution=RES, origin_x=0.0, origin_y=0.0)


def scene_hash(scene_cfg: dict) -> str:
    """Stable 12-hex-digit id of a scene config. Identical configs -> identical hash."""
    blob = json.dumps(scene_cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def scene_fingerprints(scene_cfg: dict) -> set:
    """Every randomized parameter as a (name, value) pair. split.py fails if a test scene shares
    one of these EXACTLY with a train scene (catches re-used seeds / copied timings, lesson v1-v23).
    Fixed constants (start x, H) are left out on purpose."""
    # Only multi-value tuples: a single float like W=8.123 can repeat by chance across thousands of
    # scenes, a whole layout or a whole actor script cannot.
    fp = {("layout", scene_cfg["W"], scene_cfg["road_lo"], scene_cfg["road_hi"],
           scene_cfg["start"]["y"], scene_cfg["goal"]["x"], scene_cfg["goal"]["y"])}
    for b in scene_cfg["boxes"]:
        fp.add(("box", b["x"], b["y"], b["w"], b["h"]))
    for a in scene_cfg["actors"]:
        fp.add(("actor", a["kind"], a["x0"], a["y0"], json.dumps(a["segments"], sort_keys=True)))
    return fp
