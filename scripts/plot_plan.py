"""Plan one route on a test map and save a picture of it (debugging tool, not part of the planner).

Usage (from the repo root):
    PYTHONPATH=. python3 scripts/plot_plan.py                 # wall map, (1,1) -> (7,1)
    PYTHONPATH=. python3 scripts/plot_plan.py --goal 1 3 --out plan_13.png
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")   # no window needed: we only save a file
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from vlm_jetracer.common.types import EgoState, Goal, OccupancyGrid
from vlm_jetracer.common.vehicle import VehicleParams, footprint_polygon
from vlm_jetracer.planning.hybrid_st_astar.search import HybridSTAStar, PlannerConfig


def wall_map() -> OccupancyGrid:
    """8 x 6 m map with a wall at x = 4.0..4.2, y = 0..4 (same as the test script)."""
    g = np.zeros((120, 160), bool)
    g[0:80, 80:84] = True
    return OccupancyGrid(data=g, resolution=0.05, origin_x=0.0, origin_y=0.0)


def _actor_pose(actor, t):
    """Interpolated (x, y, yaw) of a predicted actor at time t (same as DynamicChecker)."""
    ts = [p[0] for p in actor.future]
    x = float(np.interp(t, ts, [p[1] for p in actor.future]))
    y = float(np.interp(t, ts, [p[2] for p in actor.future]))
    yaw = float(np.interp(t, ts, np.unwrap([p[3] for p in actor.future])))
    return x, y, yaw


def _actor_patch(actor, t, color):
    """The actor's body at time t: a circle (pedestrian) or a rotated rectangle (vehicle)."""
    x, y, yaw = _actor_pose(actor, t)
    fp = actor.footprint
    if fp.radius > 0:
        return plt.Circle((x, y), fp.radius, fill=False, color=color, lw=1.5)
    c, s = np.cos(yaw), np.sin(yaw)
    hl, hw = fp.length / 2, fp.width / 2
    corners = [(x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in
               [(hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw)]]
    return Polygon(corners, closed=True, fill=False, color=color, lw=1.5)


def plot_dynamic(ax_map, ax_gap, grid, start, goal, result, actors, params, margin_m=0.15,
                 n_snapshots=6):
    """Space-time picture of a plan among moving actors.

    ax_map: map with the ego path and every actor's predicted path, both coloured by TIME, plus
            snapshots: the ego body and each actor body drawn in the same colour at the same moment.
            Same colour = same time, so overlapping same-coloured shapes would mean a collision.
    ax_gap: real body-to-body gap (no margin, no time window) vs time, WAIT periods shaded.
    """
    from matplotlib.collections import LineCollection
    from vlm_jetracer.planning.hybrid_st_astar.collision import DynamicChecker

    H, W = grid.data.shape
    ax_map.imshow(grid.data, origin="lower", cmap="gray_r",
                  extent=[grid.origin_x, grid.origin_x + W * grid.resolution,
                          grid.origin_y, grid.origin_y + H * grid.resolution])
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("x (m)")
    ax_map.set_ylabel("y (m)")
    cmap = plt.get_cmap("viridis")

    if not result.success:
        ax_map.set_title(f"FAILED: {result.failure_reason}")
        return
    pts = result.points
    t0, t1 = pts[0].t, pts[-1].t
    norm = plt.Normalize(t0, t1)

    # Ego path coloured by time.
    seg = np.array([[[a.x, a.y], [b.x, b.y]] for a, b in zip(pts, pts[1:])])
    lc = LineCollection(seg, cmap=cmap, norm=norm, lw=3)
    lc.set_array(np.array([a.t for a in pts[1:]]))
    ax_map.add_collection(lc)
    plt.colorbar(lc, ax=ax_map, fraction=0.03, pad=0.02, label="time (s)")

    # Actor predicted paths over the same time span, dashed, same colouring.
    ts = np.linspace(t0, t1, 60)
    for a in actors:
        xy = np.array([_actor_pose(a, t)[:2] for t in ts])
        aseg = np.stack([xy[:-1], xy[1:]], axis=1)
        alc = LineCollection(aseg, cmap=cmap, norm=norm, lw=2, linestyles="--")
        alc.set_array(ts[1:])
        ax_map.add_collection(alc)
        ax_map.annotate(a.actor_id, xy[0], textcoords="offset points", xytext=(5, -12), fontsize=8)

    # Real body-to-body gap at every path point (no margin, no time window).
    exact = DynamicChecker(actors, params, margin_m=0.0, time_margin_s=0.0)
    gaps = [exact.min_separation(p.x, p.y, p.yaw, p.t) for p in pts]
    k = int(np.argmin(gaps))

    # Snapshots: ego and actors at the SAME moments, in the same colour (+ the closest moment).
    snap_idx = sorted(set(np.linspace(0, len(pts) - 1, n_snapshots).round().astype(int)) | {k})
    for i in snap_idx:
        p = pts[i]
        col = cmap(norm(p.t))
        ax_map.add_patch(Polygon(footprint_polygon(p.x, p.y, p.yaw, params), closed=True,
                                 fill=True, facecolor=col, edgecolor="k", alpha=0.55, lw=0.8))
        for a in actors:
            ax_map.add_patch(_actor_patch(a, p.t, col))
        ax_map.annotate(f"{p.t:.1f}s", (p.x, p.y), textcoords="offset points", xytext=(0, 8),
                        fontsize=7, ha="center")

    # WAIT locations.
    waits = [p for p in pts[1:] if p.direction == 0]     # pts[0] is the start (direction 0 too)
    n_wait_moves = len(waits) // 4                         # 4 sub-steps per move
    wait_s = sum(q.t - p.t for p, q in zip(pts, pts[1:]) if q.direction == 0)
    if waits:
        ax_map.plot(waits[0].x, waits[0].y, marker="*", ms=14, color="red", mec="k", zorder=5,
                    label=f"WAIT x{n_wait_moves} ({wait_s:.1f} s)")
    ax_map.plot(start.x, start.y, "go", label="start")
    ax_map.plot(goal.x, goal.y, "rx", ms=10, mew=2, label="goal")
    ax_map.add_patch(plt.Circle((goal.x, goal.y), goal.tol_xy, fill=False, ls="--", color="r"))
    ax_map.legend(loc="upper left", fontsize=8)
    ax_map.set_title(f"path coloured by time   (same colour = same moment)\n"
                     f"cost={result.cost:.2f}  expansions={result.expansions}  {result.time_s:.2f}s")

    # Gap vs time.
    tt = [p.t for p in pts]
    ax_gap.plot(tt, gaps, "b-", lw=1.8, label="body-to-body gap")
    ax_gap.axhline(0.0, color="red", lw=1.2, label="contact (0 m)")
    ax_gap.axhline(margin_m, color="orange", ls="--", lw=1.2, label=f"planner margin ({margin_m} m)")
    for p, q in zip(pts, pts[1:]):
        if q.direction == 0:
            ax_gap.axvspan(p.t, q.t, color="0.85", lw=0)
    if waits:
        ax_gap.axvspan(0, 0, color="0.85", label="WAIT")   # legend entry only
    ax_gap.plot(tt[k], gaps[k], "ko")
    ax_gap.annotate(f"closest {gaps[k]:.2f} m @ {tt[k]:.1f}s", (tt[k], gaps[k]),
                    textcoords="offset points", xytext=(8, 8), fontsize=8)
    ax_gap.set_xlim(t0, t1)
    ax_gap.set_ylim(min(-0.1, min(gaps) - 0.1), min(max(gaps) + 0.2, 4.0))
    ax_gap.set_xlabel("time (s)")
    ax_gap.set_ylabel("gap (m)")
    ax_gap.set_title("distance to the nearest actor over time")
    ax_gap.legend(loc="upper right", fontsize=8)
    ax_gap.grid(alpha=0.3)


def plot_plan(ax, grid, start, goal, result, params=None, car_every=10):
    """Draw the grid, the path, start/goal and (optionally) the car body every few points."""
    H, W = grid.data.shape
    ax.imshow(grid.data, origin="lower", cmap="gray_r",          # row 0 = y=0 at the bottom
              extent=[grid.origin_x, grid.origin_x + W * grid.resolution,
                      grid.origin_y, grid.origin_y + H * grid.resolution])

    if result.points:
        xs = [p.x for p in result.points]
        ys = [p.y for p in result.points]
        ax.plot(xs, ys, "b-", lw=1.5, label="path (rear axle)")
        # Reverse segments in orange, so direction changes are visible.
        rev = [p for p in result.points if p.direction < 0]
        if rev:
            ax.plot([p.x for p in rev], [p.y for p in rev], ".", color="orange", label="reverse")
        if params is not None:   # car body outlines
            for p in result.points[::car_every] + [result.points[-1]]:
                corners = footprint_polygon(p.x, p.y, p.yaw, params)
                ax.add_patch(Polygon(corners, closed=True, fill=False, color="tab:blue", alpha=0.4, lw=0.8))

    ax.plot(start.x, start.y, "go", label="start")
    ax.plot(goal.x, goal.y, "rx", markersize=10, label="goal")
    ax.add_patch(plt.Circle((goal.x, goal.y), goal.tol_xy, fill=False, linestyle="--", color="r"))

    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    status = (f"cost={result.cost:.2f}  expansions={result.expansions}  {result.time_s:.2f}s"
              if result.success else f"FAILED: {result.failure_reason}")
    ax.set_title(f"({start.x:g},{start.y:g}) -> ({goal.x:g},{goal.y:g})   {status}")
    ax.legend(loc="upper right", fontsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", nargs=3, type=float, default=[1.0, 1.0, 0.0], metavar=("X", "Y", "YAW"))
    ap.add_argument("--goal", nargs=2, type=float, default=[7.0, 1.0], metavar=("X", "Y"))
    ap.add_argument("--tol", type=float, default=0.3)
    ap.add_argument("--out", default="plan.png")
    args = ap.parse_args()

    params = VehicleParams.from_yaml("configs/vehicle.yaml")
    cfg = PlannerConfig.from_yaml("configs/planner.yaml")
    grid = wall_map()
    start = EgoState(*args.start)
    goal = Goal(args.goal[0], args.goal[1], tol_xy=args.tol)

    result = HybridSTAStar(params, cfg).plan(start, goal, grid, [])

    fig, ax = plt.subplots(figsize=(9, 7))
    plot_plan(ax, grid, start, goal, result, params)
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f"success={result.success} points={len(result.points)} -> saved {args.out}")


if __name__ == "__main__":
    main()
