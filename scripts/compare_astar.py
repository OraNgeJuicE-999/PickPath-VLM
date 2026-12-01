"""Traditional grid A* vs our Hybrid A*, side by side on the same maps (debug/visual tool).

Traditional A*: 8-connected grid, the car is a point, obstacles inflated by the car's
circumscribed radius (the usual trick), path = chain of cell centres. It knows nothing about
heading or steering, so it can turn on the spot.

Usage (from the repo root):
    PYTHONPATH=. python3 scripts/compare_astar.py --out compare.png
"""
from __future__ import annotations

import argparse
import heapq
import math
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from scipy.ndimage import distance_transform_edt

from vlm_jetracer.common.types import EgoState, Goal, OccupancyGrid
from vlm_jetracer.common.vehicle import VehicleParams, footprint_polygon, min_turning_radius, wrap_angle
from vlm_jetracer.planning.hybrid_st_astar.collision import StaticChecker
from vlm_jetracer.planning.hybrid_st_astar.search import HybridSTAStar, PlannerConfig


# --------------------------------------------------------------------------- traditional A*

def grid_astar(grid: OccupancyGrid, start_xy, goal_xy, inflate_m: float):
    """Classic 8-connected A* on cells. Returns (list of (x, y) cell centres, expansions, time)."""
    t0 = time.perf_counter()
    res = grid.resolution
    occ = np.asarray(grid.data, bool)
    dist = distance_transform_edt(~occ) * res - res / 2
    blocked = dist <= inflate_m
    h, w = blocked.shape

    def cell(p):
        return math.floor((p[1] - grid.origin_y) / res), math.floor((p[0] - grid.origin_x) / res)

    s, g = cell(start_xy), cell(goal_xy)
    if blocked[s] or blocked[g]:
        return [], 0, time.perf_counter() - t0
    H = lambda c: res * math.hypot(c[0] - g[0], c[1] - g[1])
    nbrs = [(dy, dx, res * math.hypot(dy, dx)) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]

    open_ = [(H(s), 0.0, s)]
    best = {s: 0.0}
    parent = {s: None}
    closed = set()
    exp = 0
    while open_:
        _, gc, c = heapq.heappop(open_)
        if c in closed:
            continue
        closed.add(c)
        exp += 1
        if c == g:
            break
        for dy, dx, step in nbrs:
            n = (c[0] + dy, c[1] + dx)
            if not (0 <= n[0] < h and 0 <= n[1] < w) or blocked[n] or n in closed:
                continue
            ng = gc + step
            if ng < best.get(n, math.inf):
                best[n] = ng
                parent[n] = c
                heapq.heappush(open_, (ng + H(n), ng, n))
    if g not in parent:
        return [], exp, time.perf_counter() - t0
    path, c = [], g
    while c is not None:
        path.append((grid.origin_x + (c[1] + 0.5) * res, grid.origin_y + (c[0] + 0.5) * res))
        c = parent[c]
    return path[::-1], exp, time.perf_counter() - t0


# --------------------------------------------------------------------------- drivability metrics

def metrics(xs, ys, yaws, params, grid):
    """Length, sharpest bend, how many bends exceed the steering limit, body collisions (margin 0)."""
    k_max = 1.0 / min_turning_radius(params)
    body = StaticChecker(grid, params, 0.0)
    length, k_worst, too_sharp, hits = 0.0, 0.0, 0, 0
    for i in range(1, len(xs)):
        ds = math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1])
        length += ds
        if ds > 1e-6:
            k = abs(wrap_angle(yaws[i] - yaws[i - 1])) / ds
            k_worst = max(k_worst, k)
            too_sharp += k > k_max * 1.05
    for x, y, yaw in zip(xs, ys, yaws):
        hits += not body.is_free(x, y, yaw)
    return dict(length=length, k_worst=k_worst, k_max=k_max, too_sharp=too_sharp, hits=hits)


def grid_path_poses(path, start_yaw, params):
    """Give a grid path a heading (direction of travel) and move each point from car centre to
    rear axle, so it can be judged with the same body checker as Hybrid A*."""
    xs, ys, yaws = [], [], []
    d = params.rear_axle_to_center_m
    for i, (x, y) in enumerate(path):
        if i + 1 < len(path):
            yaw = math.atan2(path[i + 1][1] - y, path[i + 1][0] - x)
        else:
            yaw = yaws[-1] if yaws else start_yaw
        if i == 0:
            yaw = start_yaw       # the car starts facing where it faces; grid A* ignores that
        xs.append(x - d * math.cos(yaw)); ys.append(y - d * math.sin(yaw)); yaws.append(yaw)
    return xs, ys, yaws


# --------------------------------------------------------------------------- drawing

def draw_map(ax, grid):
    H, W = grid.data.shape
    ax.imshow(grid.data, origin="lower", cmap="gray_r",
              extent=[grid.origin_x, grid.origin_x + W * grid.resolution,
                      grid.origin_y, grid.origin_y + H * grid.resolution])
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])


def draw_cars(ax, xs, ys, yaws, params, color, every):
    idx = list(range(0, len(xs), every)) + [len(xs) - 1]
    for i in idx:
        ax.add_patch(Polygon(footprint_polygon(xs[i], ys[i], yaws[i], params), closed=True,
                             fill=False, color=color, alpha=0.45, lw=0.8))


def draw_start_goal(ax, start, goal):
    ax.plot(start.x, start.y, "go", ms=7)
    ax.annotate("", xy=(start.x + 0.45 * math.cos(start.yaw), start.y + 0.45 * math.sin(start.yaw)),
                xytext=(start.x, start.y), arrowprops=dict(arrowstyle="->", color="g", lw=1.5))
    ax.plot(goal.x, goal.y, "rx", ms=10, mew=2)
    ax.add_patch(plt.Circle((goal.x, goal.y), goal.tol_xy, fill=False, ls="--", color="r"))


def fmt(m, exp, t):
    sharp = "inf" if m["k_worst"] > 50 else f"{m['k_worst']:.2f}"
    ok = "drivable" if m["too_sharp"] == 0 and m["hits"] == 0 else "NOT drivable"
    return (f"length {m['length']:.2f} m   expansions {exp}   {t * 1000:.0f} ms\n"
            f"sharpest bend {sharp} /m (car limit {m['k_max']:.2f})\n"
            f"bends over limit: {m['too_sharp']}   body hits: {m['hits']}   -> {ok}")


# --------------------------------------------------------------------------- scenes

def scenes():
    res = 0.05
    out = []
    # 1. Around a wall
    g = np.zeros((120, 160), bool); g[0:80, 80:84] = True
    out.append(("Around a wall", OccupancyGrid(g, res, 0.0, 0.0), EgoState(1, 1, 0), Goal(7, 1, tol_xy=0.3)))
    # 2. Goal beside the start (car faces the wrong way)
    g = np.zeros((120, 160), bool)
    out.append(("Goal beside the car (U-turn)", OccupancyGrid(g, res, 0.0, 0.0), EgoState(1, 1, 0), Goal(1, 3, tol_xy=0.3)))
    # 3. Narrow gap with a dog-leg
    g = np.zeros((120, 160), bool)
    g[0:120, 60:64] = True;  g[78:96, 60:64] = False      # left wall, gap at y 3.9..4.8
    g[0:120, 100:104] = True; g[20:38, 100:104] = False   # right wall, gap at y 1.0..1.9
    out.append(("Two offset gaps (S-bend)", OccupancyGrid(g, res, 0.0, 0.0), EgoState(1, 1.5, 0), Goal(7, 1.5, tol_xy=0.3)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="compare.png")
    args = ap.parse_args()

    params = VehicleParams.from_yaml("configs/vehicle.yaml")
    cfg = PlannerConfig.from_yaml("configs/planner.yaml")
    hybrid = HybridSTAStar(params, cfg)
    # Point-robot inflation = half the body diagonal + margin, so the car "fits" if its centre fits.
    inflate = math.hypot(params.length_m / 2, params.width_m / 2) + cfg.static_margin

    sc = scenes()
    fig, axes = plt.subplots(len(sc), 2, figsize=(13, 4.9 * len(sc)))
    for row, (name, grid, start, goal) in enumerate(sc):
        # Traditional
        ax = axes[row, 0]; draw_map(ax, grid)
        centre = (start.x + params.rear_axle_to_center_m * math.cos(start.yaw),
                  start.y + params.rear_axle_to_center_m * math.sin(start.yaw))
        path, exp, t = grid_astar(grid, centre, (goal.x, goal.y), inflate)
        if path:
            xs, ys, yaws = grid_path_poses(path, start.yaw, params)
            ax.plot([p[0] for p in path], [p[1] for p in path], "-", color="tab:red", lw=1.8)
            draw_cars(ax, xs, ys, yaws, params, "tab:red", every=max(1, len(xs) // 12))
            m = metrics(xs, ys, yaws, params, grid)
            # length of the drawn line (cell centres); the rear-axle shift adds fake zig-zag at corners
            m["length"] = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
            ax.set_xlabel(fmt(m, exp, t), fontsize=9, loc="left")
        else:
            ax.set_xlabel("no path", fontsize=9)
        draw_start_goal(ax, start, goal)
        ax.set_title(f"{name}\nTraditional grid A* (point robot, 8 directions)", fontsize=10)

        # Hybrid
        ax = axes[row, 1]; draw_map(ax, grid)
        r = hybrid.plan(start, goal, grid, [])
        if r.success:
            xs = [p.x for p in r.points]; ys = [p.y for p in r.points]; yaws = [p.yaw for p in r.points]
            ax.plot(xs, ys, "-", color="tab:blue", lw=1.8)
            rev = [p for p in r.points if p.direction < 0]
            if rev:
                ax.plot([p.x for p in rev], [p.y for p in rev], ".", color="orange", ms=4, label="reverse")
                ax.legend(loc="upper right", fontsize=8)
            draw_cars(ax, xs, ys, yaws, params, "tab:blue", every=max(1, len(xs) // 12))
            ax.set_xlabel(fmt(metrics(xs, ys, yaws, params, grid), r.expansions, r.time_s), fontsize=9, loc="left")
        else:
            ax.set_xlabel(f"FAILED: {r.failure_reason}", fontsize=9)
        draw_start_goal(ax, start, goal)
        ax.set_title(f"{name}\nHybrid A* (exact pose, steering-limited arcs)", fontsize=10)

    fig.suptitle("Traditional A* vs Hybrid A*  (Leatherback, min turning radius "
                 f"{min_turning_radius(params):.2f} m)", fontsize=13)
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
