"""Run every test, save the pytest report, and draw each planner test's scene.

Output (in results/tests/):
    pytest_report.txt       full verbose pytest output
    summary.md              pass / fail / skip table + links to the pictures
    <test_name>.png         one picture per planner test scene

Usage (from the repo root):
    PYTHONPATH=. python3 scripts/run_tests_report.py
"""
from __future__ import annotations

import datetime
import math
import os
import re
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # for plot_plan
sys.path.insert(0, os.getcwd())                                   # for tests/
from plot_plan import plot_dynamic, plot_plan                     # noqa: E402

import tests.test_hybrid_st_astar as T                           # noqa: E402
from vlm_jetracer.common.types import EgoState, Goal             # noqa: E402
from vlm_jetracer.common.vehicle import min_turning_radius, wrap_angle   # noqa: E402

OUT = "results/tests"


# --------------------------------------------------------------------------- 1. run pytest

def run_pytest():
    cmd = [sys.executable, "-m", "pytest", "tests", "-v", "-rs", "--no-header", "-p", "no:cacheprovider"]
    env = dict(os.environ, PYTHONPATH=os.getcwd())
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    with open(f"{OUT}/pytest_report.txt", "w") as f:
        f.write(p.stdout + p.stderr)
    rows = re.findall(r"^tests/(\S+)::(\S+) (PASSED|FAILED|SKIPPED|ERROR)(?: \((.*?)\))?", p.stdout, re.M)
    total = re.search(r"=+ (.*) in [\d.]+s", p.stdout)
    return rows, (total.group(1) if total else "?"), p.returncode


# --------------------------------------------------------------------------- 2. draw scenes

def scene_pictures():
    """Re-create each planner test's scene, plan it, and save a picture with the checked value."""
    shots = {}

    def save(name, grid, start, goal, extra):
        r = T.make_planner().plan(start, goal, grid, [])
        fig, ax = plt.subplots(figsize=(8, 6))
        plot_plan(ax, grid, start, goal, r, T.PARAMS)
        ax.text(0.01, 0.01, extra(r), transform=ax.transAxes, fontsize=9, va="bottom",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="0.7"))
        fig.suptitle(name, fontsize=12)
        fig.tight_layout()
        fig.savefig(f"{OUT}/{name}.png", dpi=100)
        plt.close(fig)
        shots[name] = f"{name}.png"

    # empty arena
    grid, _ = T.empty_grid()
    save("test_static_empty_arena_reaches_goal", grid, EgoState(1, 1, 0), Goal(5, 1, tol_xy=0.3),
         lambda r: f"max sideways drift: {max(abs(p.y - 1) for p in r.points):.3f} m (must be < 0.05)\n"
                   f"reverse points: {sum(p.direction < 0 for p in r.points)} (must be 0)")

    # turning radius
    def curv(r):
        k_max = 1 / min_turning_radius(T.PARAMS)
        ks = [abs(wrap_angle(b.yaw - a.yaw)) / math.hypot(b.x - a.x, b.y - a.y)
              for a, b in zip(r.points, r.points[1:]) if math.hypot(b.x - a.x, b.y - a.y) > 1e-6]
        return f"sharpest bend: {max(ks):.3f} /m   car limit: {k_max:.3f} /m (x1.05 allowed)"
    grid, _ = T.empty_grid()
    save("test_static_respects_turning_radius", grid, EgoState(1, 1, 0), Goal(1, 3, tol_xy=0.3), curv)

    # single block
    grid, data = T.empty_grid()
    data[50:70, 70:90] = True
    from vlm_jetracer.planning.hybrid_st_astar.collision import StaticChecker
    body = StaticChecker(grid, T.PARAMS, 0.0)
    save("test_static_single_block_avoids", grid, EgoState(1, 3, 0), Goal(7, 3, tol_xy=0.3),
         lambda r: f"closest body-to-block gap: {min(body.clearance(p.x, p.y, p.yaw) for p in r.points):.3f} m "
                   f"(must be > 0)")

    # unreachable
    grid, data = T.empty_grid()
    data[75:77, 100:140] = True; data[44:46, 100:140] = True
    data[44:77, 100:102] = True; data[44:77, 138:140] = True
    save("test_static_unreachable_fails_cleanly", grid, EgoState(1, 1, 0), Goal(6, 3, tol_xy=0.3),
         lambda r: f"success={r.success}  reason={r.failure_reason!r}  time={r.time_s:.3f} s (must be < 5)")

    # start in collision
    grid, data = T.empty_grid()
    data[:, 80:84] = True
    save("test_static_start_in_collision", grid, EgoState(4.05, 1, 0), Goal(7, 1, tol_xy=0.3),
         lambda r: f"reason={r.failure_reason!r}  expansions={r.expansions} (must be 0)")

    # time monotonic
    grid, data = T.empty_grid()
    data[0:80, 80:84] = True
    save("test_time_monotonic", grid, EgoState(1, 1, 0), Goal(7, 1, tol_xy=0.3),
         lambda r: f"t: {r.points[0].t:.1f} s -> {r.points[-1].t:.1f} s over {len(r.points)} points; "
                   f"smallest step {min(b.t - a.t for a, b in zip(r.points, r.points[1:])):.3f} s (must be > 0)")
    # Dynamic (space-time) scenes: map coloured by time + gap-vs-time panel.
    def save_dynamic(name, scene, note):
        grid, start, goal, actors = scene
        r = T.make_planner().plan(start, goal, grid, actors)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw=dict(width_ratios=[1.6, 1]))
        plot_dynamic(a1, a2, grid, start, goal, r, actors, T.PARAMS, T.CFG.dynamic_margin)
        fig.suptitle(f"{name}   ({note})", fontsize=12)
        fig.tight_layout()
        fname = name.replace("[", "_").replace("]", "") + ".png"
        fig.savefig(f"{OUT}/{fname}", dpi=100)
        plt.close(fig)
        shots[name] = fname

    save_dynamic("test_dynamic_crossing_actor_yields", T.crossing_scene(),
                 "pedestrian crosses the corridor: the car must WAIT")
    save_dynamic("test_dynamic_oncoming_passes_free_side[left]", T.oncoming_scene("left"),
                 "oncoming car on the left: pass on the right")
    save_dynamic("test_dynamic_oncoming_passes_free_side[right]", T.oncoming_scene("right"),
                 "oncoming car on the right: pass on the left")

    # Candidate generator (M3): every option drawn on the real map, one colour each.
    import tests.test_candidates as TC
    from vlm_jetracer.planning.candidate_generator import generate_candidates

    def save_candidates(name, scene, note):
        grid, start, goal, actors = scene
        out = generate_candidates(start, goal, grid, actors, T.make_planner())
        fig, ax = plt.subplots(figsize=(8, 6))
        H, W = grid.data.shape
        ax.imshow(grid.data, origin="lower", cmap="gray_r",
                  extent=[0, W * grid.resolution, 0, H * grid.resolution])
        colours = ["tab:blue", "tab:green", "tab:purple", "tab:orange", "tab:brown"]
        for i, c in enumerate(out):
            col = "tab:red" if c.uid == "stop" else colours[i % len(colours)]
            ax.plot([p.x for p in c.points], [p.y for p in c.points], color=col,
                    lw=5 if c.uid == "stop" else 2.2, label=c.uid)
        for a in actors:
            ax.plot([f[1] for f in a.future][:80], [f[2] for f in a.future][:80], "k--", lw=1,
                    label=f"{a.actor_id} (prediction)")
        ax.plot(start.x, start.y, "ko"); ax.plot(goal.x, goal.y, "kx", ms=9, mew=2)
        ax.set_aspect("equal"); ax.legend(loc="upper right", fontsize=8)
        ax.set_title(f"{len(out) - 1} driving option(s) + STOP")
        fig.suptitle(f"{name}   ({note})", fontsize=11)
        fig.tight_layout()
        fname = name.replace("[", "_").replace("]", "") + ".png"
        fig.savefig(f"{OUT}/{fname}", dpi=100)
        plt.close(fig)
        shots[name] = fname

    save_candidates("test_block_center_gives_left_right_stop", TC.box_scene(),
                    "box in the middle: above, below, STOP")
    save_candidates("test_never_returns_colliding_candidate[two_boxes]", TC.two_box_scene(),
                    "two boxes: several routes, none touching a wall")
    save_candidates("test_oncoming_actor_gives_both_sides", T.oncoming_scene("left"),
                    "oncoming car: pass either side, or STOP")
    save_candidates("test_actor_straight_ahead_is_a_timing_decision_not_a_side", T.crossing_scene(),
                    "pedestrian straight ahead: no side choice yet (timing deferred)")
    return shots


# --------------------------------------------------------------------------- 3. summary

def main():
    os.makedirs(OUT, exist_ok=True)
    rows, total, code = run_pytest()
    shots = scene_pictures()

    icon = {"PASSED": "✅ pass", "FAILED": "❌ FAIL", "ERROR": "❌ ERROR", "SKIPPED": "⏭️ skip"}
    lines = [
        "# Test results",
        "",
        f"Run: {datetime.datetime.now():%Y-%m-%d %H:%M}  ·  **{total}**  ·  "
        f"regenerate with `PYTHONPATH=. python3 scripts/run_tests_report.py`",
        "",
        "Full output: [pytest_report.txt](pytest_report.txt)",
        "",
        "| File | Test | Result | Note | Picture |",
        "|---|---|---|---|---|",
    ]
    for f, name, res, why in rows:
        pic = f"[view]({shots[name]})" if name in shots else ""
        note = ""
        if res == "SKIPPED":
            note = ("M3b: display IDs (vlm/rendering.py)" if f.startswith("test_candidates")
                    else "M3b/M4: VLM pipeline" if f.startswith("test_vlm") else (why or ""))
        lines.append(f"| `{f}` | `{name}` | {icon[res]} | {note} | {pic} |")
    lines += [
        "",
        "Skipped tests are not written yet: `test_ids_randomized_per_render` waits for M3b,",
        "`test_vlm_pipeline.py` for M3b/M4. `test_wait_primitive_keeps_pose` has no picture (it tests one move, not a path).\n"
        "\nDynamic pictures: the path and the actors are coloured by **time**, so the same colour means the same moment. "
        "Right panel: real body-to-body gap over time (red line = contact), WAIT periods shaded grey.\n"
        "\nCandidate pictures: every option `generate_candidates` returns, drawn on the real map (STOP = thick red stub).",
        "",
        "## Pictures",
        "",
    ]
    for name, png in shots.items():
        lines += [f"### `{name}`", "", f"![{name}]({png})", ""]
    with open(f"{OUT}/summary.md", "w") as fh:
        fh.write("\n".join(lines))

    print(f"{total}  ->  {OUT}/summary.md, {OUT}/pytest_report.txt, {len(shots)} pictures")
    sys.exit(code)


if __name__ == "__main__":
    main()
