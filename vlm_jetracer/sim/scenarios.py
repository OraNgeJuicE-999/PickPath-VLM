"""Named hard-scenario categories for the medium / hard Isaac VLM tiers (docs/planC.md 4.10b).

New code path only: sim/scene_generator.sample_scene (levels 0-3, used by data/v0, v1, isaac_v0) is
NOT changed and not called differently. A category scene is the same plain dict as a level scene
(W, H, road_lo, road_hi, start, goal, boxes, actors with piecewise-constant-velocity segments), so
KinematicSim, the planner, the scorer and IsaacBridge use it unchanged. Extra keys: "category",
"intensity" (0..1, medium ~0.5, hard 1.0) and "level": 4 (= "category scene").

Why these make the choice matter: the planner predicts actors with CONSTANT VELOCITY and validates
its paths against that prediction, so every offered path looks safe under the prediction. A path is
unsafe (not in the expert's acceptable set) only when the TRUE motion differs: a standing person who
starts walking, a walker who stops / lingers in a path, turns, sidesteps or speeds up, or passes very
close. So every category times such a change to happen around the moment the robot gets there
(t_arrive(x) = (x - start_x) / 0.8 m/s, the planner's cruise speed), with a random lead.

Hazards are placed AHEAD of the robot, in or next to its corridor, so they are in the 60 deg camera
view at most decisions (the VLM sees one frame, no history).
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List

import numpy as np

from .scene_generator import _r

CATEGORIES = ("multi_crossing", "double_box_gate", "close_pedestrian", "occluded_emergence", "head_on",
              "stop_in_path", "dead_end", "group", "overtake_or_follow", "cluttered_corridor")
CRUISE = 0.8          # planner cruise speed [m/s] (configs/planner.yaml primitives.speeds_mps)
START_X = 0.6


def t_arrive(x: float) -> float:
    return max(0.0, (x - START_X) / CRUISE)


def _layout(rng) -> dict:
    W = _r(rng.uniform(8.5, 10.0))
    H = 6.0
    lo = _r(rng.uniform(0.9, 1.4))
    hi = _r(H - rng.uniform(0.9, 1.4))
    mid = (lo + hi) / 2
    return {"W": W, "H": H, "road_lo": lo, "road_hi": hi,
            "start": {"x": START_X, "y": _r(mid + rng.uniform(-0.3, 0.3)), "yaw": 0.0},
            "goal": {"x": _r(W - 0.7), "y": _r(mid + rng.uniform(-0.5, 0.5)), "tol_xy": 0.3},
            "boxes": [], "actors": []}


def _ped(aid: str, x0: float, y0: float, moves, behaviour: str) -> dict:
    """moves = [(duration_s, vx, vy), ...]; afterwards the person stands still forever."""
    t, segs = 0.0, []
    for dur, vx, vy in moves:
        t += max(0.0, dur)
        segs.append({"until": _r(t), "vx": _r(vx), "vy": _r(vy)})
    segs.append({"until": None, "vx": 0.0, "vy": 0.0})
    return {"id": aid, "kind": "pedestrian", "x0": _r(x0), "y0": _r(y0), "behaviour": behaviour,
            "segments": segs}


def _box(x: float, y: float, w: float, h: float) -> dict:
    return {"x": _r(x), "y": _r(y), "w": _r(w), "h": _r(h)}


def _splitter(s: dict, rng, x: float) -> tuple:
    """A box in the middle of the road at x, so the planner offers a left AND a right path (its
    candidate generator makes one path per side of an obstacle near path #1). Returns the y of the
    two lane centres (below, above)."""
    lo, hi = s["road_lo"], s["road_hi"]
    mid = (lo + hi) / 2
    h = float(rng.uniform(0.4, 0.8))
    w = float(rng.uniform(0.4, 0.8))
    yc = mid + float(rng.uniform(-0.3, 0.3))
    s["boxes"].append(_box(x, yc - h / 2, w, h))
    return (lo + (yc - h / 2)) / 2, ((yc + h / 2) + hi) / 2


def _lead(rng, k: float) -> float:
    """Seconds between a hazard's motion change and the robot's nominal arrival (shorter = harder)."""
    return float(rng.uniform(0.6, 3.0 - 1.0 * k))


def _crossing(aid, rng, k, x, lo, hi, t_center, deviate_p, start_off=(0.1, 0.9), speed=(0.5, 1.2)) -> dict:
    """Person crossing the road at x, in the road middle at ~t_center; may stop / linger / turn back /
    speed up in the road (prob deviate_p)."""
    up = bool(rng.random() < 0.5)
    sgn = 1.0 if up else -1.0
    v = float(rng.uniform(*speed))
    off = float(rng.uniform(*start_off))
    y0 = lo - off if up else hi + off
    mid = (lo + hi) / 2 + float(rng.uniform(-0.5, 0.5))
    y_far = hi + 0.3 if up else lo - 0.3
    t_mid = abs(mid - y0) / v
    delay = t_center - t_mid
    if delay < 0:                                   # already walking at t = 0: start further along
        y0 = y0 + sgn * v * (-delay)
        delay = 0.0
    beh = "constant"
    if rng.random() < deviate_p:
        beh = str(rng.choice(["stop_midway", "linger", "turn_back", "speed_up"]))
    to_mid = abs(mid - y0) / v
    rest = abs(y_far - mid) / v
    if beh == "stop_midway":
        moves = [(delay, 0, 0), (to_mid, 0, sgn * v), (float(rng.uniform(1.5, 4.0)), 0, 0), (rest, 0, sgn * v)]
    elif beh == "linger":
        moves = [(delay, 0, 0), (to_mid, 0, sgn * v), (float(rng.uniform(4.0, 9.0)), 0, 0), (rest, 0, sgn * v)]
    elif beh == "turn_back":
        moves = [(delay, 0, 0), (to_mid, 0, sgn * v), (to_mid + 0.3, 0, -sgn * v)]
    elif beh == "speed_up":                        # slow approach (predicted slow), then a fast dash
        v0 = 0.35 * v
        moves = [(max(0.0, delay - 1.0), 0, 0), (to_mid * 0.5 / 0.35, 0, sgn * v0),
                 (abs(y_far - y0) / max(v * 1.6, 0.5), 0, sgn * min(1.6, v * 1.6))]
    else:
        moves = [(delay, 0, 0), (to_mid + rest, 0, sgn * v)]
    return _ped(aid, x, y0, moves, beh)


# ---------------------------------------------------------------------------- categories
def multi_crossing(rng, k) -> dict:
    s = _layout(rng)
    lo, hi, W = s["road_lo"], s["road_hi"], s["W"]
    n = int(rng.integers(2, 4 if k < 0.75 else 5))
    xs = np.sort(rng.uniform(2.6, W - 2.0, n))
    for j in range(1, n):
        xs[j] = max(xs[j], xs[j - 1] + 0.8)
    if rng.random() < 0.3 + 0.5 * k:
        _splitter(s, rng, float(xs[0]) - float(rng.uniform(0.6, 1.2)))
    for j, x in enumerate(xs):
        tc = t_arrive(x) + float(rng.uniform(-2.0, 1.0))
        s["actors"].append(_crossing(f"a{j}", rng, k, float(min(x, W - 1.5)), lo, hi, tc, 0.4 + 0.5 * k))
    return s


def double_box_gate(rng, k) -> dict:
    s = _layout(rng)
    lo, hi, W = s["road_lo"], s["road_hi"], s["W"]
    mid = (lo + hi) / 2
    x = float(rng.uniform(3.0, W - 3.5))
    w = float(rng.uniform(0.4, 0.8))
    g = float(rng.uniform(0.62, 0.95))                 # the gate
    yc = mid + float(rng.uniform(-0.5, 0.5))
    lane = float(rng.uniform(0.75, 1.1))               # the "around" lane on one side
    if rng.random() < 0.5:                             # lane below, box B leaves it open, box A to the wall
        b_lo = lo + lane
        s["boxes"] += [_box(x, b_lo, w, max(0.3, yc - g / 2 - b_lo)), _box(x, yc + g / 2, w, hi - (yc + g / 2))]
        lane_y = lo + lane / 2
    else:
        b_hi = hi - lane
        s["boxes"] += [_box(x, lo, w, yc - g / 2 - lo), _box(x, yc + g / 2, w, max(0.3, b_hi - (yc + g / 2)))]
        lane_y = hi - lane / 2
    if rng.random() < 0.45 + 0.45 * k:                # a person in / near the gate or the lane
        ta = t_arrive(x)
        which = rng.choice(["gate", "lane", "through"])
        if which == "through":                          # walks through the gate toward the robot
            v = float(rng.uniform(0.4, 0.8))
            x0 = x + w + float(rng.uniform(1.0, 2.5))
            stop = rng.random() < 0.5 * k + 0.2
            moves = [(float(rng.uniform(0, 2)), 0, 0), ((x0 - x + 0.3) / v, -v, 0)]
            if stop:
                moves = moves[:1] + [((x0 - x - w / 2) / v, -v, 0)]     # stops inside the gate
            s["actors"].append(_ped("a0", x0, yc, moves, "through_gate_stop" if stop else "through_gate"))
        else:                                           # beside, steps in at the right moment, lingers
            ty = yc if which == "gate" else lane_y
            x0 = x + w + float(rng.uniform(0.2, 0.7))
            side = 1.0 if rng.random() < 0.5 else -1.0
            y0 = ty + side * float(rng.uniform(0.6, 1.0))
            v = float(rng.uniform(0.6, 1.0))
            t_step = max(0.0, ta - _lead(rng, k))
            moves = [(t_step, 0, 0), (abs(y0 - ty) / v, 0, -side * v), (float(rng.uniform(2.0, 8.0)), 0, 0),
                     (2.0, 0, -side * v)]
            s["actors"].append(_ped("a0", x0, y0, moves, f"step_into_{which}"))
    return s


def close_pedestrian(rng, k) -> dict:
    s = _layout(rng)
    lo, hi, W = s["road_lo"], s["road_hi"], s["W"]
    x = float(rng.uniform(2.4, 4.6))
    lanes = _splitter(s, rng, x - float(rng.uniform(0.4, 1.0))) if rng.random() < 0.3 + 0.5 * k else None
    y_line = s["start"]["y"]
    variant = rng.choice(["step_in", "toward", "stand_then_walk"], p=[0.5, 0.25, 0.25])
    side = 1.0 if rng.random() < 0.5 else -1.0
    if variant == "step_in":                            # standing beside a lane / the path, steps in
        target = lanes[int(rng.integers(0, 2))] if lanes else y_line
        y0 = float(np.clip(target + side * rng.uniform(0.5, 1.0), lo - 0.3, hi + 0.3))
        v = float(rng.uniform(0.5, 1.0))
        t_step = max(0.0, t_arrive(x) - _lead(rng, k))
        moves = [(t_step, 0, 0), (abs(y0 - target) / v, 0, -side * v)]
        if rng.random() < 0.4 + 0.4 * k:
            moves += [(float(rng.uniform(3.0, 8.0)), 0, 0)]
        moves += [(1.5, 0, -side * v)]
        s["actors"].append(_ped("a0", x, y0, moves, "step_in"))
    elif variant == "toward":                           # walking at the robot, may sidestep the wrong way
        y0 = (lanes[int(rng.integers(0, 2))] if lanes else y_line) + float(rng.uniform(-0.3, 0.3))
        x0 = x + float(rng.uniform(1.0, 2.5))
        v = float(rng.uniform(0.4, 0.9))
        t_sw = float(rng.uniform(0.5, 2.5))
        moves = [(t_sw, -v, 0), (float(rng.uniform(0.6, 1.2)), -v * 0.5, side * 0.7),
                 (float(rng.uniform(0.0, 4.0)), 0, 0), (8.0, -v, 0)]
        s["actors"].append(_ped("a0", x0, y0, moves, "toward_sidestep"))
    else:                                               # standing in a lane, walks across the other
        y0 = (lanes[int(rng.integers(0, 2))] if lanes else y_line) + float(rng.uniform(-0.3, 0.3))
        v = float(rng.uniform(0.4, 0.9))
        moves = [(max(0.0, t_arrive(x) - _lead(rng, k) - 1.0), 0, 0), (1.4 / v, 0, side * v),
                 (float(rng.uniform(1.0, 5.0)), 0, 0), (2.4 / v, 0, -side * v)]
        s["actors"].append(_ped("a0", x, y0, moves, "stand_then_cross"))
    return s


def occluded_emergence(rng, k) -> dict:
    s = _layout(rng)
    lo, hi, W = s["road_lo"], s["road_hi"], s["W"]
    xb = float(rng.uniform(2.8, W - 3.5))
    v = float(rng.uniform(0.8, 1.4))
    t_step = max(0.0, t_arrive(xb) - _lead(rng, k))
    if rng.random() < 0.3 + 0.4 * k:                    # central box: person behind it steps into one lane
        lanes = _splitter(s, rng, xb)
        b = s["boxes"][-1]
        side_in = 1.0 if rng.random() < 0.5 else -1.0   # +1: steps into the upper lane
        edge = b["y"] + b["h"] if side_in > 0 else b["y"]
        px = b["x"] + b["w"] + float(rng.uniform(0.05, 0.35))
        py = edge - side_in * float(rng.uniform(0.0, 0.3))
        target = lanes[1] if side_in > 0 else lanes[0]
        moves = [(t_step, 0, 0), (abs(target - py) / v, 0, side_in * v)]
        moves += [(float(rng.uniform(2.0, 7.0)), 0, 0)] if rng.random() < 0.4 + 0.4 * k else []
        moves += [(3.0, 0, side_in * v)]
        s["actors"].append(_ped("a0", px, py, moves, "emerge_central"))
    else:                                               # box at the road edge, person steps out across
        w = float(rng.uniform(0.5, 0.9))
        h = float(rng.uniform(0.6, 1.1))
        below = rng.random() < 0.5
        yb = lo + float(rng.uniform(0.0, 0.25)) if below else hi - float(rng.uniform(0.0, 0.25)) - h
        s["boxes"].append(_box(xb, yb, w, h))
        y_edge = yb + h if below else yb
        side_in = 1.0 if below else -1.0
        px = xb + w + float(rng.uniform(0.05, 0.35))
        py = y_edge - side_in * float(rng.uniform(0.0, 0.3))
        dist = float(rng.uniform(1.2, (hi - lo)))
        moves = [(t_step, 0, 0), (dist / v, 0, side_in * v)]
        moves += [(float(rng.uniform(2.0, 6.0)), 0, 0)] if rng.random() < 0.3 + 0.4 * k else []
        moves += [(3.0, 0, side_in * v)]
        s["actors"].append(_ped("a0", px, py, moves, "emerge_edge"))
    if rng.random() < 0.4 * k:                          # second walker further on
        x2 = float(min(W - 1.5, xb + 1.5 + rng.uniform(0.5, 2.0)))
        s["actors"].append(_crossing("a1", rng, k, x2, lo, hi, t_arrive(x2) + float(rng.uniform(-1.5, 1.0)), 0.6))
    return s


def head_on(rng, k) -> dict:
    s = _layout(rng)
    lo, hi, W = s["road_lo"], s["road_hi"], s["W"]
    x0 = float(rng.uniform(W - 3.0, W - 1.0))
    v = float(rng.uniform(0.5, 1.0))
    t_meet = (x0 - START_X) / (v + CRUISE)
    x_meet = START_X + CRUISE * t_meet
    lanes = _splitter(s, rng, float(np.clip(x_meet - rng.uniform(0.5, 1.5), 2.0, W - 3.0))) \
        if rng.random() < 0.3 + 0.5 * k else None
    y0 = (lanes[int(rng.integers(0, 2))] if lanes else s["start"]["y"]) + float(rng.uniform(-0.3, 0.3))
    beh = str(rng.choice(["constant", "sidestep", "stop", "zigzag"], p=[0.25 - 0.15 * k, 0.35, 0.2 + 0.1 * k, 0.2 + 0.05 * k]))
    t_ev = max(0.3, t_meet - _lead(rng, k))
    side = 1.0 if rng.random() < 0.5 else -1.0
    if lanes:                                           # sidestep toward the other lane
        side = 1.0 if y0 < (lanes[0] + lanes[1]) / 2 else -1.0
    if beh == "sidestep":
        moves = [(t_ev, -v, 0), (float(rng.uniform(0.8, 1.4)), -v * 0.5, side * 0.8), (float(rng.uniform(0, 4)), 0, 0), (10.0, -v, 0)]
    elif beh == "stop":
        moves = [(t_ev, -v, 0), (float(rng.uniform(3.0, 8.0)), 0, 0), (10.0, -v, 0)]
    elif beh == "zigzag":
        moves = [(t_ev, -v, 0), (0.8, -v * 0.6, side * 0.6), (0.8, -v * 0.6, -side * 0.6), (10.0, -v, 0)]
    else:
        moves = [(15.0, -v, 0)]
    s["actors"].append(_ped("a0", x0, y0, moves, f"head_on_{beh}"))
    if rng.random() < 0.3 * k:                          # a second person coming the other way in the other lane
        y1 = (lanes[1] if y0 < (lanes[0] + lanes[1]) / 2 else lanes[0]) if lanes else y0 + (0.8 if y0 < (lo + hi) / 2 else -0.8)
        s["actors"].append(_ped("a1", min(W - 0.5, x0 + rng.uniform(0.5, 2.0)), y1,
                                [(float(rng.uniform(0, 2)), 0, 0), (12.0, -float(rng.uniform(0.4, 0.8)), 0)], "head_on_second"))
    return s


def stop_in_path(rng, k) -> dict:
    s = _layout(rng)
    lo, hi, W = s["road_lo"], s["road_hi"], s["W"]
    x = float(rng.uniform(2.8, W - 2.5))
    lanes = _splitter(s, rng, x - float(rng.uniform(0.6, 1.2))) if rng.random() < 0.3 + 0.5 * k else None
    up = rng.random() < 0.5
    sgn = 1.0 if up else -1.0
    v = float(rng.uniform(0.5, 1.1))
    y0 = lo - float(rng.uniform(0.1, 0.8)) if up else hi + float(rng.uniform(0.1, 0.8))
    y_stop = (lanes[int(rng.integers(0, 2))] if lanes else s["start"]["y"]) + float(rng.uniform(-0.3, 0.3))
    t_stop = t_arrive(x) - float(rng.uniform(-0.5, 2.5 - k))
    to_stop = abs(y_stop - y0) / v
    delay = t_stop - to_stop
    if delay < 0:
        y0 += sgn * v * (-delay)
        delay = 0.0
        to_stop = abs(y_stop - y0) / v
    linger = float(rng.uniform(3.0, 9.0))
    after = rng.choice(["continue", "back"])
    moves = [(delay, 0, 0), (to_stop, 0, sgn * v), (linger, 0, 0), (3.0, 0, (sgn if after == "continue" else -sgn) * v)]
    s["actors"].append(_ped("a0", x, y0, moves, f"stop_in_path_{after}"))
    if rng.random() < 0.3 + 0.3 * k:
        x2 = float(rng.uniform(2.2, W - 2.0))
        s["actors"].append(_crossing("a1", rng, k, x2, lo, hi, t_arrive(x2) + float(rng.uniform(-2, 1)), 0.5))
    return s


def dead_end(rng, k) -> dict:
    """Boxes split the road into 2 gaps; people step into the gaps as the robot gets there and stay.
    blocked: every gap gets someone (STOP is right); near_blocked: one gap stays free."""
    s = _layout(rng)
    lo, hi, W = s["road_lo"], s["road_hi"], s["W"]
    x = float(rng.uniform(3.2, W - 3.0))
    w = float(rng.uniform(0.4, 0.8))
    g1, g2 = float(rng.uniform(0.7, 1.0)), float(rng.uniform(0.7, 1.0))
    s["boxes"].append(_box(x, lo + g1, w, (hi - g2) - (lo + g1)))      # one central block, a gap each side
    gaps = [lo + g1 / 2, hi - g2 / 2]
    blocked = rng.random() < 0.55 + 0.25 * k
    keep_free = None if blocked else int(rng.integers(0, 2))
    ta = t_arrive(x)
    for j, gy in enumerate(gaps):
        side = -1.0 if j == 0 else 1.0                  # comes from its own sidewalk
        y0 = gy + side * float(rng.uniform(0.6, 1.2))
        px = x + float(rng.uniform(-0.2, w + 0.4))
        v = float(rng.uniform(0.6, 1.0))
        t_step = max(0.0, ta - float(rng.uniform(0.5, 3.0 - k)))
        if j == keep_free:                              # walks by on the sidewalk, never enters
            moves = [(t_step, 0, 0), (6.0, -0.4 if rng.random() < 0.5 else 0.4, 0)]
            beh = "passes_by"
        else:
            moves = [(t_step, 0, 0), (abs(y0 - gy) / v, 0, -side * v), (float(rng.uniform(5.0, 12.0)), 0, 0),
                     (3.0, 0, side * v)]
            beh = "blocks_gap"
        s["actors"].append(_ped(f"a{j}", px, y0, moves, beh))
    s["variant"] = "blocked" if blocked else "near_blocked"
    return s


def group(rng, k) -> dict:
    s = _layout(rng)
    lo, hi, W = s["road_lo"], s["road_hi"], s["W"]
    n = int(rng.integers(2, 4))
    sp = float(rng.uniform(0.55, 0.75))
    mode = rng.choice(["crossing", "toward"])
    v = float(rng.uniform(0.4, 0.9))
    stop = rng.random() < 0.4 + 0.4 * k
    if mode == "crossing":
        x = float(rng.uniform(2.8, W - 2.5))
        lanes = _splitter(s, rng, x - float(rng.uniform(0.8, 1.4))) if rng.random() < 0.3 + 0.5 * k else None
        up = rng.random() < 0.5
        sgn = 1.0 if up else -1.0
        y0 = lo - 0.5 if up else hi + 0.5
        y_stop = (lanes[int(rng.integers(0, 2))] if lanes else (lo + hi) / 2) + float(rng.uniform(-0.3, 0.3))
        to_mid = abs(y_stop - y0) / v
        delay = max(0.0, t_arrive(x) - float(rng.uniform(0.5, 3.0 - k)) - to_mid)
        for j in range(n):                               # side by side = spread along x
            moves = [(delay, 0, 0), (to_mid, 0, sgn * v)]
            moves += [(float(rng.uniform(3.0, 8.0)) if stop else 0.0, 0, 0), (abs(hi - lo) / v + 1.0, 0, sgn * v)]
            s["actors"].append(_ped(f"a{j}", x + (j - (n - 1) / 2) * sp, y0, moves, "group_cross_stop" if stop else "group_cross"))
    else:
        x0 = float(rng.uniform(W - 3.0, W - 1.0))
        t_meet = (x0 - START_X) / (v + CRUISE)
        lanes = _splitter(s, rng, float(np.clip(START_X + CRUISE * t_meet - 1.0, 2.0, W - 3.0))) \
            if rng.random() < 0.3 + 0.5 * k else None
        yc = (lanes[int(rng.integers(0, 2))] if lanes else s["start"]["y"]) + float(rng.uniform(-0.2, 0.2))
        n = min(n, 2) if lanes else n
        t_ev = max(0.3, t_meet - _lead(rng, k))
        for j in range(n):                               # side by side = spread along y
            moves = [(t_ev, -v, 0), ((float(rng.uniform(2.0, 6.0)) if stop else 0.0), 0, 0), (10.0, -v, 0)]
            s["actors"].append(_ped(f"a{j}", x0, yc + (j - (n - 1) / 2) * sp, moves, "group_toward_stop" if stop else "group_toward"))
    return s


def overtake_or_follow(rng, k) -> dict:
    s = _layout(rng)
    lo, hi, W = s["road_lo"], s["road_hi"], s["W"]
    x0 = float(rng.uniform(2.0, 3.5))
    v = float(rng.uniform(0.25, 0.55))
    t_catch = max(0.5, (x0 - START_X - 0.8) / max(CRUISE - v, 0.2))      # robot ~0.8 m behind
    lanes = None
    if rng.random() < 0.3 + 0.5 * k:                    # a box further on: the walker picks a side
        lanes = _splitter(s, rng, float(min(W - 3.0, x0 + v * t_catch + rng.uniform(1.0, 2.0))))
    y0 = s["start"]["y"] + float(rng.uniform(-0.3, 0.3))
    beh = str(rng.choice(["slow", "stop", "sidestep", "speed_up"], p=[0.2 - 0.1 * k, 0.35, 0.3 + 0.1 * k, 0.15]))
    t_ev = max(0.3, t_catch - _lead(rng, k))
    side = 1.0 if rng.random() < 0.5 else -1.0
    if lanes:
        side = 1.0 if y0 < (lanes[0] + lanes[1]) / 2 else -1.0
    if beh == "stop":
        moves = [(t_ev, v, 0), (float(rng.uniform(3.0, 9.0)), 0, 0), (15.0, v, 0)]
    elif beh == "sidestep":                              # drifts into the overtaking side, may stop there
        moves = [(t_ev, v, 0), (float(rng.uniform(0.8, 1.5)), v * 0.5, side * 0.6),
                 (float(rng.uniform(0.0, 5.0)), 0, 0), (15.0, v, 0)]
    elif beh == "speed_up":
        moves = [(t_ev, v, 0), (15.0, min(1.1, v * 2.5), 0)]
    else:
        moves = [(25.0, v, 0)]
    s["actors"].append(_ped("a0", x0, y0, moves, f"follow_{beh}"))
    return s


def cluttered_corridor(rng, k) -> dict:
    s = _layout(rng)
    lo, hi, W = s["road_lo"], s["road_hi"], s["W"]
    mid = (lo + hi) / 2
    n = int(rng.integers(3, 6))
    xs = np.linspace(2.2, W - 2.6, n) + rng.uniform(-0.3, 0.3, n)
    for j, x in enumerate(xs):                           # staggered, NOT on the walls: paths both sides
        w, h = float(rng.uniform(0.3, 0.55)), float(rng.uniform(0.4, 0.7))
        yc = mid + (1 if j % 2 else -1) * float(rng.uniform(0.2, 0.7))
        s["boxes"].append(_box(float(x), yc - h / 2, w, h))
    for j in range(1 + int(rng.random() < 0.5 * k)):
        if rng.random() < 0.5:
            x = float(rng.uniform(2.6, W - 2.5))
            s["actors"].append(_crossing(f"a{j}", rng, k, x, lo, hi, t_arrive(x) + float(rng.uniform(-2.0, 1.0)), 0.6 + 0.4 * k))
        else:
            x0 = float(rng.uniform(W - 3.0, W - 1.2))
            v = float(rng.uniform(0.4, 0.8))
            y0 = mid + float(rng.uniform(-0.9, 0.9))
            t_ev = max(0.3, (x0 - START_X) / (v + CRUISE) - _lead(rng, k))
            moves = [(t_ev, -v, 0), (float(rng.uniform(2.0, 7.0)), 0, 0), (10.0, -v, 0)]
            s["actors"].append(_ped(f"a{j}", x0, y0, moves, "walker_stops"))
    return s


SAMPLERS: Dict[str, Callable] = {name: globals()[name] for name in CATEGORIES}


def sample_category_scene(category: str, rng: np.random.Generator, intensity: float = 1.0) -> dict:
    """One scene of a named category (intensity 0..1). Same dict format as scene_generator scenes."""
    if category not in SAMPLERS:
        raise ValueError(f"unknown scenario category {category!r}; known: {CATEGORIES}")
    k = float(min(max(intensity, 0.0), 1.0))
    s = SAMPLERS[category](rng, k)
    W = s["W"]
    for a in s["actors"]:                                # keep start poses inside the scene
        a["x0"] = _r(min(max(a["x0"], 0.3), W - 0.3))
    s.update(level=4, category=category, intensity=_r(k))
    return s


def pick_category(weights: Dict[str, float], rng: np.random.Generator) -> str:
    names = sorted(weights)
    p = np.array([float(weights[n]) for n in names])
    return str(rng.choice(names, p=p / p.sum()))
