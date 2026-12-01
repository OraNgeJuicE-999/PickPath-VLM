"""Draw the candidate-generation pipeline step by step (one panel per function).

Usage (from the repo root):
    PYTHONPATH=. python3 scripts/plot_candidate_pipeline.py
Output: results/candidates/pipeline.png
"""
from __future__ import annotations

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, os.getcwd())
import tests.test_hybrid_st_astar as T                                  # noqa: E402
from vlm_jetracer.common.types import Candidate, EgoState, Goal         # noqa: E402
from vlm_jetracer.planning.candidate_generator import (                 # noqa: E402
    deduplicate, find_obstacles, make_stop_candidate, near_static_obstacles, paint_gap_wall,
    side_label, side_of)

OUT = "results/candidates"
C1, C2, CSTOP, CWALL = "tab:blue", "tab:green", "tab:red", (1.0, 0.55, 0.55)


def base(ax, grid, title, fn, mask=None, dim=None):
    """Map background: free = white, walls = dark, optional fake wall (pink), optional dimmed cells."""
    img = np.ones(grid.data.shape + (3,))
    img[grid.data] = 0.25
    if dim is not None:
        img[dim] = 0.8
    if mask is not None:
        img[mask & ~grid.data] = CWALL
    H, W = grid.data.shape
    ax.imshow(img, origin="lower", extent=[0, W * grid.resolution, 0, H * grid.resolution])
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
    ax.text(0.0, -0.04, fn, transform=ax.transAxes, fontsize=8.5, va="top", family="monospace",
            wrap=True)


def path(ax, pts, color, label=None, lw=2.2):
    ax.plot([p.x for p in pts], [p.y for p in pts], color=color, lw=lw, label=label)


def ends(ax, start, goal):
    ax.plot(start.x, start.y, "o", color="k", ms=6)
    ax.plot(goal.x, goal.y, "x", color="k", ms=8, mew=2)


def main():
    os.makedirs(OUT, exist_ok=True)
    P = T.make_planner()
    grid, d = T.empty_grid()
    d[50:70, 70:90] = True        # box in the middle (decision obstacle)
    d[96:110, 18:30] = True       # far box, top left (not near the path)
    d[0:12, 120:150] = True       # touches the bottom edge (skipped: only one way around)
    start, goal = EgoState(1, 3, 0), Goal(7, 3, tol_xy=0.3)

    fig, axs = plt.subplots(2, 4, figsize=(22, 12))
    axs = axs.ravel()

    # 1. find_obstacles
    obs = find_obstacles(grid)
    base(axs[0], grid, "1. Find the obstacles",
         "find_obstacles(grid)\nGroups touching wall cells into obstacles.\n"
         "Skips ones touching the map edge\n(only one way around = no choice).")
    for k, o in enumerate(obs):
        cx, cy = o.mean(axis=0)
        axs[0].text(cx, cy, f"#{k}", color="yellow", ha="center", va="center", fontsize=13, fontweight="bold")
    axs[0].text(6.75, 0.3, "edge wall:\nskipped", color="white", ha="center", va="center", fontsize=8)

    # 2. plan normally
    r1 = P.plan(start, goal, grid, [])
    p1 = r1.points
    base(axs[1], grid, "2. Plan normally -> path #1",
         "HybridSTAStar.plan(start, goal, grid, actors)\nA* gives ONE path: its cheapest.\n"
         "Here it goes ABOVE the box.")
    path(axs[1], p1, C1, "path #1")
    ends(axs[1], start, goal)

    # 3. near_static_obstacles (+ closest_approach)
    near = near_static_obstacles(p1, obs)
    ob = near[0]
    far_mask = np.zeros_like(grid.data)
    for o in obs:
        if not any(o is n["cells"] for n in near):
            ix = ((o[:, 0] - grid.origin_x) / grid.resolution).astype(int)
            iy = ((o[:, 1] - grid.origin_y) / grid.resolution).astype(int)
            far_mask[iy, ix] = True
    base(axs[2], grid, "3. Which obstacles are near path #1?",
         "near_static_obstacles(path, obstacles)\n  uses closest_approach(path, cells)\n"
         "Keeps obstacles within 1 m of the path\n(the dashed band). near_actors() does the\n"
         "same for moving actors, at the same time.", dim=far_mask)
    H, W = grid.data.shape
    xs = (np.arange(W) + 0.5) * grid.resolution
    ys = (np.arange(H) + 0.5) * grid.resolution
    X, Y = np.meshgrid(xs, ys)
    pxy = np.array([[p.x, p.y] for p in p1])
    dist = np.min(np.hypot(X[..., None] - pxy[:, 0], Y[..., None] - pxy[:, 1]), axis=2)
    axs[2].contour(X, Y, dist, levels=[1.0], colors=[C1], linestyles="--", linewidths=1.2)
    path(axs[2], p1, C1)
    axs[2].plot(*ob["point"], "*", color="gold", mec="k", ms=18, zorder=5)
    q = p1[ob["path_idx"]]
    axs[2].plot([q.x, ob["point"][0]], [q.y, ob["point"][1]], "k:", lw=1.5)
    axs[2].text(ob["point"][0] + 0.15, ob["point"][1] - 0.35, f"closest: {ob['dist']:.2f} m",
                fontsize=9, bbox=dict(facecolor="white", alpha=0.85, lw=0))
    axs[2].text(1.5, 5.3, "far box:\nignored", fontsize=8, ha="center")

    # 4. side_of
    side = side_of(p1, ob["path_idx"], ob["point"])
    base(axs[3], grid, "4. Which side was the obstacle on?",
         "side_of(path, path_idx, point)\nCross product of the car's heading and\n"
         f"the direction to the obstacle -> '{side}'.\nSo path #1 passed on the OTHER side (left).")
    path(axs[3], p1, C1, lw=1.2)
    hx, hy = math.cos(q.yaw), math.sin(q.yaw)
    axs[3].annotate("", (q.x + 1.0 * hx, q.y + 1.0 * hy), (q.x, q.y),
                    arrowprops=dict(arrowstyle="-|>", color=C1, lw=2.5))
    vx, vy = ob["point"][0] - q.x, ob["point"][1] - q.y
    k = 1.0 / math.hypot(vx, vy)                      # drawn 1 m long (same direction) so it is visible
    axs[3].annotate("", (q.x + k * vx, q.y + k * vy), (q.x, q.y),
                    arrowprops=dict(arrowstyle="-|>", color="darkorange", lw=2.5))
    axs[3].text(q.x + 1.05 * hx, q.y + 1.05 * hy + 0.15, "car heading", color=C1, fontsize=9)
    axs[3].text(q.x + k * vx + 0.1, q.y + k * vy - 0.1, "to closest\nobstacle cell", color="darkorange", fontsize=9)
    axs[3].text(4.0, 1.4, f"obstacle is on the car's {side.upper()}", ha="center", fontsize=11,
                fontweight="bold", bbox=dict(facecolor="white", alpha=0.9, lw=0))

    # 5. paint_gap_wall
    mask = paint_gap_wall(grid, p1, ob, keep_clear=[(start.x, start.y), (goal.x, goal.y)])
    base(axs[4], grid, "5. Paint a fake wall in that gap",
         "paint_gap_wall(grid, path, obstacle)\nFrom the obstacle, walk sideways toward the\n"
         "side the car used, until a real wall or the map\nedge: closes the WHOLE gap. Only on a mask.",
         mask=mask)
    path(axs[4], p1, C1, lw=1.2)
    axs[4].text(3.6, 5.0, "fake wall\n(planner only)", color="firebrick", fontsize=9)

    # 6. plan with the fake wall
    r2 = P.plan(start, goal, grid, [], constraints={"forbidden_cells": mask})
    p2 = r2.points
    base(axs[5], grid, "6. Plan again with the fake wall -> path #2",
         "plan(..., constraints={'forbidden_cells': mask})\nThe top gap looks closed, so the cheapest\n"
         "path now goes BELOW the box. Real map unchanged.", mask=mask)
    path(axs[5], p1, C1, "path #1", lw=1.2)
    path(axs[5], p2, C2, "path #2")
    ends(axs[5], start, goal)
    axs[5].legend(loc="lower right", fontsize=8)

    # 7. make_stop_candidate
    stop = make_stop_candidate(EgoState(1, 3, 0, v=0.8), T.PARAMS.max_decel_mps2, 0.1)
    base(axs[6], grid, "7. Add STOP (always)",
         "make_stop_candidate(ego, decel, dt)\nBrake in a straight line until speed = 0.\n"
         "A safe fallback, so the VLM is never forced\nto pick an unsafe path.")
    path(axs[6], stop.points, CSTOP, lw=5)
    ends(axs[6], start, goal)
    axs[6].annotate(f"brakes to a stop in {stop.points[-1].x - 1:.2f} m", (stop.points[-1].x, 3),
                    (2.0, 4.6), fontsize=9, arrowprops=dict(arrowstyle="->"))

    # 8. side_label + deduplicate -> final options
    decision = near
    cands = [Candidate("normal", p1), Candidate("avoid_static_0", p2)]
    labels = [side_label(c.points, decision) for c in cands]
    kept = deduplicate(cands, 0.30)
    base(axs[7], grid, "8. Clean up -> options for the VLM",
         "side_label(path, obstacles) + deduplicate(paths)\nKeep ONE path per left/right choice, drop\n"
         "near-copies, add STOP. -> generate_candidates()\nreturns this list.", mask=None)
    path(axs[7], p1, C1, f"A: above   label {labels[0]}")
    path(axs[7], p2, C2, f"B: below   label {labels[1]}")
    path(axs[7], stop.points, CSTOP, "C: STOP", lw=5)
    ends(axs[7], start, goal)
    axs[7].legend(loc="upper right", fontsize=8.5, title=f"{len(kept) + 1} options", title_fontsize=9)

    fig.suptitle("Candidate generation: how one planner gives the VLM several real choices   "
                 "(training: the expert picks · run time: the VLM picks)", fontsize=14, y=0.995)
    fig.tight_layout(h_pad=7, rect=(0, 0.06, 1, 1))
    fig.savefig(f"{OUT}/pipeline.png", dpi=95)
    print(f"saved {OUT}/pipeline.png")


if __name__ == "__main__":
    main()
