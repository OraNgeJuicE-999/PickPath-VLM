"""Admissible heuristics. Combine with max()."""
from __future__ import annotations

import heapq
import math

import numpy as np
from scipy.ndimage import distance_transform_edt

from ...common.types import OccupancyGrid, Goal


def holonomic_with_obstacles(grid: OccupancyGrid, goal_xy, inflate_m: float = 0.06, dist_map=None):
    """2D Dijkstra from the goal over the inflated grid. Return a lookup function (x, y) -> cost-to-go.
    Precompute once per plan call.

    inflate_m: keep <= the distance from the rear axle to the nearest body edge (~0.062 m on the
    Leatherback), or h overestimates. dist_map: pass StaticChecker.dist to avoid recomputing it.
    """
    if dist_map is None:  # same map as StaticChecker: metres to the nearest occupied cell's edge
        occ = np.asarray(grid.data, dtype=bool)
        dist_map = distance_transform_edt(~occ) * grid.resolution - grid.resolution / 2
    blocked = dist_map <= inflate_m

    h, w = blocked.shape
    cost = np.full((h, w), np.inf)   # indexed [iy, ix], same as grid.data

    gx = math.floor((goal_xy[0] - grid.origin_x) / grid.resolution)
    gy = math.floor((goal_xy[1] - grid.origin_y) / grid.resolution)
    if not (0 <= gx < w and 0 <= gy < h):
        raise ValueError(f"[Heuristics]: goal {goal_xy} is outside the grid")

    cost[gy, gx] = 0.0
    pq = []
    heapq.heappush(pq, (0.0, gy, gx))   # (cost, iy, ix): heap sorts by the first item

    NEIGHBORS = [
        (-1, 1), (0, 1), (1, 1),
        (-1, 0), (1, 0),
        (-1, -1), (0, -1), (1, -1)
    ]

    res = grid.resolution
    neighbors = []
    for (dx, dy) in NEIGHBORS:
        step_cost = res * math.hypot(dx, dy)
        neighbors.append((dy, dx, step_cost))

    while pq:
        d, iy, ix = heapq.heappop(pq)

        if d > cost[iy, ix]:
            continue
        for dy, dx, step in neighbors:
            ny, nx = iy + dy, ix + dx
            if not (0 <= ny < h and 0 <= nx < w):   # before indexing: -1 would wrap to the far edge
                continue
            if blocked[ny, nx]:
                continue

            nd = d + step
            if nd < cost[ny, nx]:
                cost[ny, nx] = nd
                heapq.heappush(pq, (nd, ny, nx))

    def lookup(x: float, y: float) -> float:
        """Shortest obstacle-avoiding distance (m) from (x, y) to the goal. inf = unreachable/off-map."""
        ix = math.floor((x - grid.origin_x) / grid.resolution)
        iy = math.floor((y - grid.origin_y) / grid.resolution)
        if not (0 <= ix < w and 0 <= iy < h):
            return math.inf
        return float(cost[iy, ix])

    return lookup

def make_heuristic(grid: OccupancyGrid, goal: Goal, weights, speeds, goal_tol: float,
                   turning_radius: float, inflate_m: float = 0.06, dist_map=None):
    """Build h(x, y, yaw) -> cost-to-go in the same units as transition_cost. Call once per plan.

    weights = planner.yaml cost_weights, speeds = primitives.speeds_mps,
    goal_tol = goal_tolerance.xy_m, turning_radius = vehicle.min_turning_radius(params).
    """
    # Cheapest possible metre: distance + time at top speed (steer can be 0, so it's left out).
    per_m = weights["distance"] + weights["time"] * time_lower_bound(1.0, max(speeds))
    holo = holonomic_with_obstacles(grid, (goal.x, goal.y), inflate_m, dist_map)   # Dijkstra once

    def h(x: float, y: float, yaw: float = 0.0) -> float:
        d_holo = holo(x, y)
        if d_holo == math.inf:          # can't reach the goal: let the search drop it
            return math.inf
        d_eucl = math.hypot(x - goal.x, y - goal.y)
        d_dub = nonholonomic_without_obstacles(x, y, yaw, goal, turning_radius)   # 0 if goal.yaw is None
        d = max(d_holo, d_eucl, d_dub)  # all lower bounds; the largest is tightest
        d = max(0.0, d - goal_tol)      # the last goal_tol metres are never driven
        return per_m * d

    return h


def _mod2pi(a: float) -> float:
    """Angle in [0, 2*pi). Dubins turn amounts are positive angles."""
    return a % (2 * math.pi)


def _dubins_words(alpha: float, beta: float, d: float) -> list:
    """All feasible Dubins paths in the normalised frame (turn radius 1, goal on the +x axis at d).

    alpha/beta: start/goal heading relative to the start->goal line, in [0, 2*pi).
    Returns [(word, t, p, q), ...]: segment lengths in radii (turns: radians, straight: radii).
    Total length in metres = (t + p + q) * turning_radius. RLR/LRL cover the cases where the
    straight-segment words are infeasible, so the list is never empty.
    """
    sa, sb = math.sin(alpha), math.sin(beta)
    ca, cb = math.cos(alpha), math.cos(beta)
    cab = math.cos(alpha - beta)
    words = []

    # LSL
    p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    if p2 >= 0:
        tmp = math.atan2(cb - ca, d + sa - sb)
        words.append(("LSL", _mod2pi(-alpha + tmp), math.sqrt(p2), _mod2pi(beta - tmp)))

    # RSR
    p2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    if p2 >= 0:
        tmp = math.atan2(ca - cb, d - sa + sb)
        words.append(("RSR", _mod2pi(alpha - tmp), math.sqrt(p2), _mod2pi(-beta + tmp)))

    # LSR
    p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        tmp = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2, p)
        words.append(("LSR", _mod2pi(-alpha + tmp), p, _mod2pi(-beta + tmp)))

    # RSL
    p2 = -2 + d * d + 2 * cab - 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        tmp = math.atan2(ca + cb, d - sa - sb) - math.atan2(2, p)
        words.append(("RSL", _mod2pi(alpha - tmp), p, _mod2pi(beta - tmp)))

    # RLR
    c = (6 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8
    if abs(c) <= 1:
        p = _mod2pi(2 * math.pi - math.acos(c))
        t = _mod2pi(alpha - math.atan2(ca - cb, d - sa + sb) + p / 2)
        words.append(("RLR", t, p, _mod2pi(alpha - beta - t + p)))

    # LRL
    c = (6 - d * d + 2 * cab + 2 * d * (sb - sa)) / 8
    if abs(c) <= 1:
        p = _mod2pi(2 * math.pi - math.acos(c))
        t = _mod2pi(-alpha - math.atan2(ca - cb, d + sa - sb) + p / 2)
        words.append(("LRL", t, p, _mod2pi(beta - alpha - t + p)))

    return words


def nonholonomic_without_obstacles(x, y, yaw, goal, turning_radius: float) -> float:
    """Dubins (fwd-only) or Reeds-Shepp (fwd+rev) length. A precomputed lookup table is fine."""
    
    # Find the best path to drive in open space
    if goal.yaw is None:
        return 0.0  

    if turning_radius <= 0:
        raise ValueError("[Heuristic]: Invalid turning radius")

    dx, dy = goal.x - x, goal.y - y
    D = math.hypot(dx, dy)
    d = D / turning_radius

    theta = 0.0 if D == 0 else math.atan2(dy, dx)   # no start->goal line when D == 0

    alpha = _mod2pi(yaw - theta)
    beta = _mod2pi(goal.yaw - theta)

    words = _dubins_words(alpha, beta, d)

    return min(t + p + q for _, t, p, q in words) * turning_radius   # radii -> metres


def time_lower_bound(dist_to_go: float, max_speed: float) -> float:
    """Only needed if g includes a time cost."""
    if max_speed <= 0:
        raise ValueError("[Heuristics]: max_speed must be > 0")

    return dist_to_go / max_speed
