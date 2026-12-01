"""Turn one planner into K meaningfully different candidates + STOP. Milestone M3.

Diversity axes (pick what the scene supports):
  - spatial / homotopy: pass left vs right of each obstacle/actor (via-points or side constraints)
  - temporal: go-before vs yield-then-go (not_before_t constraints, WAIT-heavy solutions)
  - fallback: STOP (decelerate in lane) and optionally REVERSE
Then deduplicate: two candidates are "the same" if their swept areas or homotopy class match.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage

from typing import List, Optional, Sequence, Tuple
import math

from ..common.types import CandidateKind, TrajectoryPoint, Candidate, EgoState, OccupancyGrid, PredictedActor
from .hybrid_st_astar.collision import DynamicChecker, StaticChecker
from .validator import validate


def enumerate_constraint_sets(ego: EgoState, goal, grid: OccupancyGrid, actors: List[PredictedActor]) -> List[dict]:
    """Produce the list of `constraints` dicts to feed HybridSTAStar.plan()."""
    raise NotImplementedError


def make_stop_candidate(ego: EgoState, decel: float, dt: float) -> Candidate:
    x, y, v, t = ego.x, ego.y, ego.v, ego.t
    point = [TrajectoryPoint(x, y, ego.yaw, v, t, 0.0, 1 if v > 0 else 0)]   # 1 = moving, 0 = stopped

    while v > 1e-9:
        v = max(0, v - decel * dt)
        if v < 1e-9:      # 0.8 - 8*0.1 leaves 1e-16, not 0: snap tiny leftovers to exactly 0
            v = 0.0
        x += v * math.cos(ego.yaw) * dt
        y += v * math.sin(ego.yaw) * dt
        t += dt
        point.append(TrajectoryPoint(x, y, ego.yaw, v, t, 0.0, 1 if v > 0 else 0))

    return Candidate(uid="stop", points=point, kind=CandidateKind.STOP)


def _one_way_gap(a: List[TrajectoryPoint], b: List[TrajectoryPoint]) -> float:
    """Average, over points of a, of the distance to the CLOSEST point of b."""
    total = 0.0
    for p in a:
        closest = min(math.hypot(p.x - q.x, p.y - q.y) for q in b)   # distance p->q, smallest over all q
        total += closest
    return total / len(a)


def path_gap(a: Candidate, b: Candidate) -> float:
    """How different two candidates are, in metres (0 = identical). Checks both directions,
    so a short path (e.g. STOP) is not called 'the same' as a long one that starts like it."""
    return max(_one_way_gap(a.points, b.points), _one_way_gap(b.points, a.points))


def deduplicate(candidates: List[Candidate], min_diff_m: float) -> List[Candidate]:
    kept = []

    for c in candidates:
        if all(path_gap(c, k) >= min_diff_m for k in kept):
            kept.append(c)
    return kept

def find_obstacles(grid: OccupancyGrid) -> List[np.ndarray]:
    """Group touching wall cells into obstacles. Each obstacle = (N, 2) array of the world (x, y)
    of its cell centres. Obstacles touching the map edge are skipped: there is only one way
    around them, so there is no left/right choice to make. Assumes origin_yaw = 0."""
    labels, n = ndimage.label(grid.data, structure=np.ones((3,3)))   # 3x3: diagonal cells count as touching
    H, W = grid.data.shape
    obstacles = []

    for k in range(1, n + 1):
        rows, cols = np.nonzero(labels == k)      # row/col numbers of every cell in obstacle k
        touches_edge = (rows.min() == 0 or cols.min() == 0
                        or rows.max() == H - 1 or cols.max() == W - 1)   # last index is H-1 / W-1

        if touches_edge:
            continue

        xs = grid.origin_x + (cols + 0.5) * grid.resolution   # column -> x
        ys = grid.origin_y + (rows + 0.5) * grid.resolution   # row -> y
        obstacles.append(np.column_stack([xs, ys]))

    return obstacles

def closest_approach(path: List[TrajectoryPoint], pts: np.ndarray):
    """Smallest distance between a path and an obstacle's cells.
    Returns (dist, i, j): dist in m, i = index of the closest path point, j = index of the closest cell."""
    best_d, best_i, best_j = math.inf, -1, -1
    for i, p in enumerate(path):
        d = np.hypot(pts[:, 0] - p.x, pts[:, 1] - p.y)   # distance from p to EVERY cell at once
        j = int(np.argmin(d))
        if d[j] < best_d:
            best_d, best_i, best_j = float(d[j]), i, j

    return best_d, best_i, best_j

def near_static_obstacles(path: List[TrajectoryPoint], obstacles: List[np.ndarray], near_m: float=1.0) -> List[dict]:
    near = []
    for k, pts in enumerate(obstacles):
        dist, i, j = closest_approach(path, pts)
        if dist <= near_m:
            near.append({"kind": "static", "id": k, "dist": dist,
                         "path_idx": i, "point": pts[j], "cells": pts})
    near.sort(key=lambda o: o["dist"])
    return near


def near_actors(path: List[TrajectoryPoint], actors: List[PredictedActor],
                near_m: float = 1.0) -> List[dict]:
    """Decision actors: those path #1 passes within near_m of AT THE SAME TIME, closest first.

    Same dictionary keys as near_static_obstacles, so later pieces treat boxes and actors alike.
    "point" = where the actor is at the closest moment. Distance is centre to centre (actor size
    and uncertainty growth ignored: this is only a rough "is it near?" filter)."""
    px = np.array([p.x for p in path])          # path x at every point
    py = np.array([p.y for p in path])
    ts = np.array([p.t for p in path])          # the time the car is at each point
    near = []
    for a in actors:
        if not a.future:                        # never seen: nothing to compare
            continue
        ft = [f[0] for f in a.future]           # the actor's prediction times
        ax = np.interp(ts, ft, [f[1] for f in a.future])   # actor x AT EACH PATH TIME
        ay = np.interp(ts, ft, [f[2] for f in a.future])   # actor y AT EACH PATH TIME
        d = np.hypot(px - ax, py - ay)          # car-to-actor distance at each moment
        i = int(np.argmin(d))                   # the moment they were closest
        if d[i] <= near_m:
            near.append({"kind": "actor", "id": a.actor_id, "dist": float(d[i]),
                         "path_idx": i, "point": np.array([ax[i], ay[i]]), "actor": a})
    near.sort(key=lambda o: o["dist"])
    return near


# --------------------------------------------------------------------------- piece 3: which side?

def side_of(path: List[TrajectoryPoint], path_idx: int, point, ahead_tol_m: float = 0.15) -> Optional[str]:
    """Where `point` is, seen from the car at path[path_idx]: "left", "right", or None.

    Cross product of the car's heading h = (cos yaw, sin yaw) and the vector v from the car to the
    point:  h.x * v.y - h.y * v.x  is > 0 when the point is on the LEFT, < 0 on the RIGHT, and
    equals the point's sideways distance in metres. If that is under ahead_tol_m, the obstacle is
    (nearly) straight ahead or behind: that is a timing decision (go first / wait), not a side
    decision, so we return None and paint no wall for it."""
    p = path[path_idx]
    hx, hy = math.cos(p.yaw), math.sin(p.yaw)
    vx, vy = point[0] - p.x, point[1] - p.y
    lateral = hx * vy - hy * vx
    if abs(lateral) < ahead_tol_m:
        return None
    return "left" if lateral > 0 else "right"


def _closest_moment(path: List[TrajectoryPoint], ob: dict) -> Tuple[int, np.ndarray]:
    """(path_idx, obstacle point) where ANY path comes closest to decision obstacle `ob`.
    Static: nearest cell. Actor: the actor's position at the same time."""
    if ob["kind"] == "static":
        _, i, j = closest_approach(path, ob["cells"])
        return i, ob["cells"][j]
    a = ob["actor"]
    ts = np.array([p.t for p in path])
    ft = [f[0] for f in a.future]
    ax = np.interp(ts, ft, [f[1] for f in a.future])
    ay = np.interp(ts, ft, [f[2] for f in a.future])
    d = np.hypot(np.array([p.x for p in path]) - ax, np.array([p.y for p in path]) - ay)
    i = int(np.argmin(d))
    return i, np.array([ax[i], ay[i]])


def side_label(path: List[TrajectoryPoint], decision_obstacles: List[dict]) -> tuple:
    """Simple homotopy label of a path: for each decision obstacle, which side of the CAR it was on.
    e.g. ("right",) = the box was on the car's right, i.e. the car passed to the LEFT of it.
    Two paths with the same label made the same decisions (used to keep one path per label)."""
    label = []
    for ob in decision_obstacles:
        i, pt = _closest_moment(path, ob)
        label.append(side_of(path, i, pt))
    return tuple(label)


# --------------------------------------------------------------------------- piece 4: paint the wall

def paint_gap_wall(grid: OccupancyGrid, path: List[TrajectoryPoint], ob: dict,
                   thickness_m: float = 0.15,
                   keep_clear: Sequence[Tuple[float, float]] = (), clear_r_m: float = 0.4,
                   max_len_m: Optional[float] = None) -> Optional[np.ndarray]:
    """Fake-wall mask that closes the gap path #1 used next to decision obstacle `ob`.

    Start at the obstacle's closest point and walk SIDEWAYS (perpendicular to the car's heading at
    that moment) toward the side the car passed on, marking cells, until we hit a REAL wall (after
    having left the obstacle itself) or the map edge. So the strip spans the whole gap, whatever
    its width. The strip is thickness_m thick along the heading. Cells within clear_r_m of the
    keep_clear points (car start, goal) are left free so the planner can still start and finish.

    max_len_m: None = close the WHOLE gap (method "full_gap"); a number = stop after painting this
    many metres of free space (method "fixed_width", the ablation).

    Returns a bool mask shaped like grid.data, or None if the obstacle is straight ahead (timing
    decision) or nothing was painted. Assumes grid.origin_yaw = 0."""
    i, pt = ob["path_idx"], ob["point"]
    side = side_of(path, i, pt)
    if side is None:
        return None
    p = path[i]
    hx, hy = math.cos(p.yaw), math.sin(p.yaw)
    # Walk direction: from the obstacle toward the CAR's side. Obstacle on the car's right ->
    # the car is to the obstacle's left -> walk along the left normal (-hy, hx), and vice versa.
    nx, ny = (-hy, hx) if side == "right" else (hy, -hx)

    H, W = grid.data.shape
    res = grid.resolution
    mask = np.zeros_like(grid.data, dtype=bool)
    step = res / 2                                              # half a cell: no gaps in the strip
    offsets = np.arange(-thickness_m / 2, thickness_m / 2 + 1e-9, step)   # across the thickness
    left_obstacle = False
    painted_len = 0.0
    s = 0.0
    while max_len_m is None or painted_len < max_len_m:
        qx, qy = pt[0] + s * nx, pt[1] + s * ny
        ix = int(math.floor((qx - grid.origin_x) / res))
        iy = int(math.floor((qy - grid.origin_y) / res))
        if not (0 <= ix < W and 0 <= iy < H):
            break                                               # reached the map edge
        if grid.data[iy, ix]:
            if left_obstacle:
                break                                           # reached a real wall: gap closed
        else:
            left_obstacle = True                                # now in the free gap
            painted_len += step
            for u in offsets:                                   # paint a short line along the heading
                cx = int(math.floor((qx + u * hx - grid.origin_x) / res))
                cy = int(math.floor((qy + u * hy - grid.origin_y) / res))
                if 0 <= cx < W and 0 <= cy < H:
                    mask[cy, cx] = True
        s += step

    # Never block the car's start or the goal.
    if keep_clear:
        ys, xs = np.mgrid[0:H, 0:W]
        cxs = grid.origin_x + (xs + 0.5) * res
        cys = grid.origin_y + (ys + 0.5) * res
        for (kx, ky) in keep_clear:
            mask[np.hypot(cxs - kx, cys - ky) < clear_r_m] = False
    return mask if mask.any() else None


def paint_ring(grid: OccupancyGrid, ob: dict, extra_m: float = 0.6,
               keep_clear: Sequence[Tuple[float, float]] = (), clear_r_m: float = 0.4) -> Optional[np.ndarray]:
    """Fake 'bigger obstacle' mask for a WIDE-BERTH candidate: every free cell within extra_m of the
    obstacle (its cells, or the actor's position at the closest moment). The planner then passes
    on its preferred side but further away. Assumes grid.origin_yaw = 0."""
    H, W = grid.data.shape
    res = grid.resolution
    pts = ob["cells"] if ob["kind"] == "static" else np.array([ob["point"]])
    lo = np.floor((pts.min(axis=0) - extra_m - np.array([grid.origin_x, grid.origin_y])) / res).astype(int)
    hi = np.ceil((pts.max(axis=0) + extra_m - np.array([grid.origin_x, grid.origin_y])) / res).astype(int)
    x0, y0 = max(lo[0], 0), max(lo[1], 0)
    x1, y1 = min(hi[0] + 1, W), min(hi[1] + 1, H)
    mask = np.zeros_like(grid.data, dtype=bool)
    if x0 >= x1 or y0 >= y1:
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1]
    cx = grid.origin_x + (xs + 0.5) * res
    cy = grid.origin_y + (ys + 0.5) * res
    d = np.full(cx.shape, np.inf)
    for px, py in pts[:: max(1, len(pts) // 400)]:              # subsample big obstacles
        d = np.minimum(d, np.hypot(cx - px, cy - py))
    mask[y0:y1, x0:x1] = d <= extra_m
    mask &= ~grid.data
    for (kx, ky) in keep_clear:
        yy, xx = np.mgrid[0:H, 0:W]
        mask[np.hypot(grid.origin_x + (xx + 0.5) * res - kx, grid.origin_y + (yy + 0.5) * res - ky) < clear_r_m] = False
    return mask if mask.any() else None


def generate_candidates(ego: EgoState, goal, grid: OccupancyGrid, actors: List[PredictedActor],
                          planner, max_candidates: int = 4, near_m: float = 1.0, max_obstacles: int = 2,
                          dedup_min_diff_m: float = 0.30, stop_dt: float = 0.1, min_path_gap: float=1.0,
                          method: str = "full_gap", fixed_wall_len_m: float = 1.0,
                          wide_berth: bool = False, wide_extra_m: float = 0.6)  -> List[Candidate]:
    """Return validated, deduplicated candidates (always includes STOP).
    IDs are assigned LATER by vlm/rendering.py (randomized), not here.

    method: "full_gap" (wall closes the whole gap) | "fixed_width" (wall of fixed_wall_len_m),
            the candidate-generation ablation (planC 5.1).
    wide_berth: also try one "pass with extra room" path per decision obstacle (paint_ring).
            Note: it survives cleanup only if it is >= min_path_gap from the same-side path."""
    if method not in ("full_gap", "fixed_width"):
        raise ValueError(f"unknown candidate method {method!r}")
    candidate = []
    stop = make_stop_candidate(ego, planner.params.max_decel_mps2, stop_dt)

    first = planner.plan(ego, goal, grid, actors)
    if not first.success:
        return [stop]

    path1 = first.points
    obstacles = find_obstacles(grid)
    near_static_ob = near_static_obstacles(path1, obstacles, near_m)
    near_act = near_actors(path1, actors, near_m)
    near = near_static_ob + near_act
    near.sort(key=lambda o: o["dist"])
    
    if len(near) > max_obstacles:
        near = near[:max_obstacles]

    candidate.append(Candidate(uid="normal", points=path1))      # path #1 is always an option

    for obb in near:
        wall = paint_gap_wall(grid, path1, obb, keep_clear=([ego.x, ego.y], [goal.x, goal.y]),
                              max_len_m=None if method == "full_gap" else fixed_wall_len_m)
        if wall is None:                 # obstacle straight ahead (timing decision): no wall
            continue
        result = planner.plan(ego, goal, grid, actors, constraints={"forbidden_cells": wall})
        if result.success:
            candidate.append(Candidate(uid=f"avoid_{obb['kind']}_{obb['id']}", points=result.points))

    if wide_berth:                       # same side as path #1, but further from the obstacle
        for obb in near:
            ring = paint_ring(grid, obb, wide_extra_m, keep_clear=([ego.x, ego.y], [goal.x, goal.y]))
            if ring is None:
                continue
            result = planner.plan(ego, goal, grid, actors, constraints={"forbidden_cells": ring})
            if result.success:
                candidate.append(Candidate(uid=f"wide_{obb['kind']}_{obb['id']}", points=result.points))

    # 4b. Validator: re-check every driving path on the REAL map + current predictions; drop failures.
    static = StaticChecker(grid, planner.params, planner.cfg.static_margin)
    dynamic = DynamicChecker(actors, planner.params, planner.cfg.dynamic_margin, planner.cfg.time_margin)
    checked = [validate(c, static, dynamic, planner.params, goal=goal) for c in candidate]
    candidate = [c for c in checked if c.valid]
    stop = validate(stop, static, dynamic, planner.params, goal=goal)   # flagged, but ALWAYS offered

    # 5. Cleanup: drop a path only if it made the SAME left/right choices as a kept one AND is
    #    closer than min_path_gap to it (same side but far apart = a real "wide berth" option).
    keep, keep_labels = [], []
    for c in candidate:
        label = side_label(c.points, near)
        similar = False
        for k, k_label in zip(keep, keep_labels):
            if k_label == label and path_gap(c, k) < min_path_gap:
                similar = True
        if not similar:
            keep.append(c)
            keep_labels.append(label)

    keep = deduplicate(keep, dedup_min_diff_m)   # safety net: near-identical paths with different labels
    keep = keep[:max_candidates]

    # 6. STOP is always the last option.
    keep.append(stop)
    return keep
            