"""Analytic expansion: try a Dubins (forward-only) curve from a node straight to the goal.

Hybrid A* reaches the goal region slowly through small primitives; a direct curve that is
collision-free ends the search early and gives a cleaner final approach. In space-time the curve
is also TIMED (driven at `speed`) and checked against the actors with DynamicChecker.
Reuses heuristics._dubins_words (the same Dubins maths as the heuristic).
"""
from __future__ import annotations

import math
from typing import List, Optional

from ...common.types import EgoState
from .heuristics import _dubins_words, _mod2pi


def dubins_shortest(x, y, yaw, gx, gy, gyaw, R):
    """(word, total_length_m, (t, p, q) in radii) of the shortest Dubins path, or None."""
    dx, dy = gx - x, gy - y
    d = math.hypot(dx, dy) / R
    theta = math.atan2(dy, dx)
    words = _dubins_words(_mod2pi(yaw - theta), _mod2pi(gyaw - theta), d)
    if not words:
        return None
    w = min(words, key=lambda w: w[1] + w[2] + w[3])
    return w[0], (w[1] + w[2] + w[3]) * R, (w[1], w[2], w[3])


def sample_dubins(x, y, yaw, word, segs, R, step_m=0.05):
    """World-frame (x, y, yaw, curvature_sign) every ~step_m along the path (start excluded)."""
    out = []
    for kind, length in zip(word, segs):
        L = length * R                        # metres
        if L < 1e-6:                          # zero-length segment (e.g. LSL with no final turn)
            continue
        n = max(1, int(math.ceil(L / step_m)))
        ds = L / n
        for _ in range(n):
            if kind == "S":
                x += ds * math.cos(yaw)
                y += ds * math.sin(yaw)
                k = 0
            else:
                k = 1 if kind == "L" else -1
                nyaw = yaw + k * ds / R
                x += k * R * (math.sin(nyaw) - math.sin(yaw))
                y += k * R * (-math.cos(nyaw) + math.cos(yaw))
                yaw = nyaw
            out.append((x, y, math.atan2(math.sin(yaw), math.cos(yaw)), k))
    return out


def try_shot(node, goal, turning_radius, static_checker, dynamic_checker, speed, max_steer: float = 0.322,
             step_m: float = 0.05, t_limit: Optional[float] = None) -> Optional[List[EgoState]]:
    """Collision-free timed Dubins curve from `node` to the goal point, or None.

    End heading: goal.yaw if the goal has one; otherwise try "pointing at the goal from the node"
    and "the node's own heading" and keep the shortest that is free. t_limit: reject curves that
    end after this absolute time (the search horizon)."""
    if goal.yaw is not None:
        headings = [goal.yaw]
    else:
        headings = [math.atan2(goal.y - node.y, goal.x - node.x), node.yaw]
    best = None
    for gyaw in headings:
        sol = dubins_shortest(node.x, node.y, node.yaw, goal.x, goal.y, gyaw, turning_radius)
        if sol is None or (best is not None and sol[1] >= best[0]):
            continue
        word, length, segs = sol
        if t_limit is not None and node.t + length / speed > t_limit:
            continue
        states, s, ok = [], 0.0, True
        prev = (node.x, node.y)
        for (x, y, yaw, k) in sample_dubins(node.x, node.y, node.yaw, word, segs, turning_radius, step_m):
            s += math.hypot(x - prev[0], y - prev[1])
            prev = (x, y)
            t = node.t + s / speed
            if not static_checker.is_free(x, y, yaw) or not dynamic_checker.is_free(x, y, yaw, t):
                ok = False
                break
            states.append(EgoState(x, y, yaw, v=speed, steer=k * max_steer, t=t))
        if ok and states:
            best = (length, states)
    return best[1] if best else None
