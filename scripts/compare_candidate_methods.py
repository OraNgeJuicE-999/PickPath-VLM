"""Candidate-generation ablation (planC 5.1, level 1: generator only).

Runs every method on the SAME decision points and reports, per method:
  options     mean number of driving options (STOP not counted)
  choice      share of decision points with >= 2 driving options
  gt_safe     share where at least one DRIVING option is collision-free under the TRUE future
  best_sep    mean over decision points of the best option's smallest true gap to an actor (m)
  detour      mean (longest option / normal path) length ratio, points with a choice only
  time        mean seconds per generate_candidates call
plus a picture with the options of a few scenes, one column per method.

Usage (from the repo root):
    PYTHONPATH=. python3 scripts/compare_candidate_methods.py            # 30 scenes, levels 0-3
    PYTHONPATH=. python3 scripts/compare_candidate_methods.py --n 60 --seed 5000
Output: results/candidates/compare_methods.md, results/candidates/compare_methods.png
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

sys.path.insert(0, os.getcwd())
from vlm_jetracer.common.types import CandidateKind                          # noqa: E402
from vlm_jetracer.common.vehicle import VehicleParams                        # noqa: E402
from vlm_jetracer.planning.candidate_generator import generate_candidates    # noqa: E402
from vlm_jetracer.planning.hybrid_st_astar.collision import DynamicChecker   # noqa: E402
from vlm_jetracer.planning.hybrid_st_astar.prediction import predict_all     # noqa: E402
from vlm_jetracer.planning.hybrid_st_astar.search import HybridSTAStar, PlannerConfig   # noqa: E402
from vlm_jetracer.sim.kinematic_sim import KinematicSim                      # noqa: E402
from vlm_jetracer.sim.scene_generator import sample_scene                    # noqa: E402

METHODS = {
    "full_gap": {},
    "fixed_width_1m": {"method": "fixed_width", "fixed_wall_len_m": 1.0},
    "full_gap+wide": {"wide_berth": True, "min_path_gap": 0.3},
}
OUT = "results/candidates"


def decision_points(n, seed, planner, params, pred_cfg):
    """n scenes (levels spread evenly); decision points at t = 0 and t = 2 s (after driving the
    planner's path), so actors have moved and have a history."""
    from vlm_jetracer.data.collect import _solvable
    pts = []
    for k in range(n):
        level = k % 4
        rng = np.random.default_rng(seed + k)
        for _ in range(20):
            scene = sample_scene(level, rng)
            if _solvable(scene, planner, params):
                break
        sim = KinematicSim(params, episode_s=30.0, future_s=pred_cfg["horizon_s"])
        sim.reset(scene, seed + k)
        for t_dec in (0.0, 2.0):
            if t_dec > 0:
                obs, _ = sim.observe()
                first = planner.plan(obs.ego, obs.goal, obs.grid, predict_all(
                    obs.actors, pred_cfg["horizon_s"], pred_cfg["dt_s"], pred_cfg["uncertainty_growth_mps"]))
                if not first.success or sim.done():
                    break
                from vlm_jetracer.common.types import Candidate
                sim.execute(Candidate("p", first.points), t_dec)
                if sim.done():
                    break
            obs, priv = sim.observe()
            preds = predict_all(obs.actors, pred_cfg["horizon_s"], pred_cfg["dt_s"], pred_cfg["uncertainty_growth_mps"])
            pts.append((level, obs, preds, priv["gt_actor_futures"]))
    return pts


def evaluate(method_kw, points, planner, params):
    rows, examples = [], []
    for level, obs, preds, gt in points:
        t0 = time.perf_counter()
        out = generate_candidates(obs.ego, obs.goal, obs.grid, preds, planner, **method_kw)
        dt = time.perf_counter() - t0
        drive = [c for c in out if c.kind != CandidateKind.STOP]
        exact = DynamicChecker(gt, params, 0.0, 0.0)
        seps = [min(exact.min_separation(p.x, p.y, p.yaw, p.t) for p in c.points) for c in drive]
        lengths = [sum(math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(c.points, c.points[1:])) for c in drive]
        rows.append({"level": level, "options": len(drive), "safe": any(s > 0 for s in seps),
                     "best_sep": max(seps) if seps else float("nan"),
                     "detour": (max(lengths) / lengths[0]) if len(drive) >= 2 and lengths[0] > 0 else None,
                     "time": dt})
        examples.append(out)
    return rows, examples


def summarize(rows):
    det = [r["detour"] for r in rows if r["detour"] is not None]
    sep = [r["best_sep"] for r in rows if np.isfinite(r["best_sep"]) and r["best_sep"] < 1e9]
    return {"points": len(rows), "options": np.mean([r["options"] for r in rows]),
            "choice": np.mean([r["options"] >= 2 for r in rows]),
            "gt_safe": np.mean([r["safe"] for r in rows]),
            "best_sep": np.mean(sep) if sep else float("nan"),
            "detour": np.mean(det) if det else float("nan"),
            "time": np.mean([r["time"] for r in rows])}


def picture(points, examples_by_method, path, n_show=4):
    """Rows = decision points with the most variety between methods, columns = methods."""
    names = list(examples_by_method)
    counts = np.array([[len(examples_by_method[m][i]) for m in names] for i in range(len(points))])
    order = np.argsort(-(counts.max(axis=1) - counts.min(axis=1) + 0.01 * counts.sum(axis=1)))[:n_show]
    fig, axs = plt.subplots(len(order), len(names), figsize=(5 * len(names), 3.2 * len(order)), squeeze=False)
    colours = ["tab:blue", "tab:green", "tab:purple", "tab:orange", "tab:brown"]
    for r, i in enumerate(order):
        level, obs, _, gt = points[i]
        for c, m in enumerate(names):
            ax = axs[r][c]
            g = obs.grid
            H, W = g.data.shape
            ax.imshow(g.data, origin="lower", cmap="gray_r", extent=[0, W * g.resolution, 0, H * g.resolution])
            for k, cand in enumerate(examples_by_method[m][i]):
                stop = cand.kind == CandidateKind.STOP
                ax.plot([p.x for p in cand.points], [p.y for p in cand.points],
                        color="tab:red" if stop else colours[k % 5], lw=4 if stop else 1.8, label=cand.uid)
            for a in gt:
                ax.plot([f[1] for f in a.future][:60], [f[2] for f in a.future][:60], "k--", lw=1)
            ax.plot(obs.ego.x, obs.ego.y, "ko", ms=4)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
            ax.legend(fontsize=6, loc="upper right")
            if r == 0:
                ax.set_title(m, fontsize=11, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"level {level}, t={obs.t:.0f}s", fontsize=9)
    fig.suptitle("Candidate methods on the same decision points (dashed = TRUE actor motion)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=85)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30, help="number of scenes (2 decision points each)")
    ap.add_argument("--seed", type=int, default=700000)
    args = ap.parse_args()
    params = VehicleParams.from_yaml("configs/vehicle.yaml")
    planner = HybridSTAStar(params, PlannerConfig.from_yaml("configs/planner.yaml"))
    with open("configs/planner.yaml") as f:
        pred_cfg = yaml.safe_load(f)["prediction"]
    os.makedirs(OUT, exist_ok=True)

    points = decision_points(args.n, args.seed, planner, params, pred_cfg)
    print(f"{len(points)} decision points from {args.n} scenes")
    summaries, examples = {}, {}
    for name, kw in METHODS.items():
        rows, ex = evaluate(kw, points, planner, params)
        summaries[name], examples[name] = summarize(rows), ex
        print(f"  {name:16s} done ({summaries[name]['time']:.2f} s/call)", flush=True)

    head = "| method | options | choice | gt_safe | best_sep (m) | detour | time (s) |\n|---|---|---|---|---|---|---|"
    lines = [f"| {n} | {s['options']:.2f} | {s['choice']:.2f} | {s['gt_safe']:.2f} | {s['best_sep']:.2f} | "
             f"{s['detour']:.2f} | {s['time']:.2f} |" for n, s in summaries.items()]
    picture(points, examples, f"{OUT}/compare_methods.png")
    md = ["# Candidate-generation methods", "",
          f"{len(points)} decision points ({args.n} scenes, levels 0-3, seeds {args.seed}+), "
          "regenerate with `PYTHONPATH=. python3 scripts/compare_candidate_methods.py`", "",
          head, *lines, "",
          "- **options**: driving options per decision (STOP not counted); **choice**: share with >= 2",
          "- **gt_safe**: share where at least one driving option is collision-free under the TRUE future",
          "- **best_sep**: best option's smallest true gap to an actor; **detour**: longest / normal length",
          "", "![methods](compare_methods.png)", ""]
    with open(f"{OUT}/compare_methods.md", "w") as f:
        f.write("\n".join(md))
    print(head)
    print("\n".join(lines))
    print(f"-> {OUT}/compare_methods.md, {OUT}/compare_methods.png")


if __name__ == "__main__":
    main()
