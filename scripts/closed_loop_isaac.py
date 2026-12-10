"""Closed-loop test of the weight policies INSIDE Isaac Sim (docs/planC.md 4.7d, Isaac part).

Runs inside the headless launcher (Isaac's Python has no stable-baselines3: the SAC policies are read
from their numpy exports, rl/weight_provider.export_policy, results/rl/closed_loop/policies/):

  ~/isaac_sim/bin/python3.12 -I scripts/isaac_run.py script scripts/closed_loop_isaac.py \
      --mode kinematic --arms navsim sac_sb stop_gate --n 50

Same episode loop (eval/closed_loop.run_episode), same scenes / seeds (910000 + k, LEVEL_CYCLE), same
selectors and per-episode JSONL format as scripts/closed_loop_weights.py, so every Isaac episode pairs
with the 2D episode of the same arm and k. The sim is sim/isaac_bridge.IsaacBridge:
    kinematic  teleport, motion identical to KinematicSim -> must reproduce the 2D episodes exactly
    physics    PhysX Leatherback, Ackermann joint drives commanded by the same pure pursuit every 0.05 s;
               the ego pose / speed fed to the observation are read back from PhysX
--render renders the onboard camera once per decision (as the VLM pipeline would; the weight policies
do not use the frame) to measure the full decision latency; frames go to a scratch dir and are deleted
after each episode.
--rear_axle: rear_axle_to_center_m used by the WHOLE stack (sim contact checks, planner, monitor,
tracker, scorer); 0.15 = the policies' training tables, 0.16 = measured Leatherback (vehicle.yaml now).
Output: results/rl/closed_loop/isaac/<mode>_ax<015|016>/episodes/<arm>.jsonl (resumable).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)

import closed_loop_weights as C  # noqa: E402


_GEN_T: list = []


def _timed_generate(fn):
    """Wrap eval.closed_loop's generate_candidates to time the planner part of each decision."""
    def wrapped(*a, **kw):
        t0 = time.perf_counter()
        out = fn(*a, **kw)
        _GEN_T[:] = [time.perf_counter() - t0]
        return out
    return wrapped


class TimedSelector:
    """Adds per-decision timing (selector, optional render) to the wrapped selector's log."""

    def __init__(self, inner, sim, render: bool):
        self.inner, self.sim, self.render = inner, sim, render
        self.name = inner.name

    @property
    def log(self):
        return self.inner.log

    def reset_log(self):
        self.inner.reset_log()
        self._t_last = None

    def select(self, obs, cands):
        t0 = time.perf_counter()
        gen = _GEN_T.pop() if _GEN_T else None
        r = 0.0
        if self.render:
            self.sim.render_camera()
            r = time.perf_counter() - t0
        t1 = time.perf_counter()
        d = self.inner.select(obs, cands)
        t2 = time.perf_counter()
        cycle = None if self._t_last is None else t0 - self._t_last
        self._t_last = t0
        self.inner.log[-1].update(sel_s=round(t2 - t1, 4), render_s=round(r, 4),
                                  gen_s=None if gen is None else round(gen, 4),
                                  cycle_s=None if cycle is None else round(cycle, 3))
        return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["kinematic", "physics"], required=True)
    ap.add_argument("--arms", nargs="+", default=["navsim", "sac_sb", "stop_gate"])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--base_seed", type=int, default=910000)
    ap.add_argument("--rear_axle", type=float, default=0.15)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--out", help="default results/rl/closed_loop/isaac/<mode>_ax<..>")
    ap.add_argument("--frames", default="/tmp/claude-1000/s/095186269605/scratchpad/isaac_frames")
    args = ap.parse_args(argv)
    if os.environ.get("CL_ISAAC_TRACE"):              # debugging: dump all stacks every N s
        import faulthandler
        faulthandler.dump_traceback_later(int(os.environ["CL_ISAAC_TRACE"]), repeat=True)

    import yaml
    import torch
    torch.set_num_threads(1)
    from vlm_jetracer.control.path_tracker import PathTracker
    from vlm_jetracer.control.safety_monitor import SafetyMonitor
    from vlm_jetracer.planning.hybrid_st_astar.search import HybridSTAStar, PlannerConfig
    from vlm_jetracer.rl.weight_provider import closed_loop_params
    from vlm_jetracer.sim.isaac_bridge import IsaacBridge

    import vlm_jetracer.eval.closed_loop as CL
    CL.generate_candidates = _timed_generate(CL.generate_candidates)   # timing only, same function

    tag = f"{args.mode}_ax{int(round(args.rear_axle * 100)):03d}"
    out = args.out or os.path.join(C.OUT, "isaac", tag)
    os.makedirs(os.path.join(out, "episodes"), exist_ok=True)
    params = closed_loop_params("configs/vehicle.yaml", args.rear_axle)
    with open("configs/planner.yaml") as f:
        pred_cfg = yaml.safe_load(f)["prediction"]
    with open("configs/data.yaml") as f:
        episode_s = yaml.safe_load(f)["collect"]["episode_s"]
    with open("configs/rl.yaml") as f:
        rl_cfg = yaml.safe_load(f)
    frames = os.path.join(args.frames, tag)
    sim = IsaacBridge(params, frames, episode_s=episode_s, future_s=pred_cfg["horizon_s"],
                      render_every_observe=False, mode=args.mode, save_depth=False)
    C._W.update(params=params, pred_cfg=pred_cfg, rl_cfg=rl_cfg, episode_s=episode_s,
                planner=HybridSTAStar(params, PlannerConfig.from_yaml("configs/planner.yaml")),
                sim=sim, tracker=PathTracker(params), monitor=SafetyMonitor(params), selectors={})
    for a in args.arms:
        C._W["selectors"][a] = TimedSelector(C.make_selector(a, sim), sim, args.render)

    paths = {a: os.path.join(out, "episodes", f"{a}.jsonl") for a in args.arms}
    have = {a: C.done_keys(p) for a, p in paths.items()}
    jobs = [(a, k) for k in range(args.start, args.n) for a in args.arms if k not in have[a]]
    print(f"closed_loop_isaac {tag}: {len(jobs)} episodes to run -> {out}", flush=True)
    t0 = time.time()
    for i, (a, k) in enumerate(jobs):
        ep = C.run_one((a, k, args.base_seed))
        ep.update(sim="isaac", mode=args.mode, flipped=bool(getattr(sim, "flipped", False)),
                  wall_contacts=int(getattr(sim, "wall_contacts", 0)))
        with open(paths[a], "a") as f:
            f.write(json.dumps(ep) + "\n")
        shutil.rmtree(frames, ignore_errors=True)
        print(f"[{i + 1}/{len(jobs)} {time.time() - t0:6.0f}s] {a:10s} k={k:3d} L{ep['level']} {ep['outcome']:9s} "
              f"t={ep['time_s']:4.1f} stopdec={ep['stop_decisions']:2d}/{ep['decisions']:2d} "
              f"walls={ep['wall_contacts']} wall={ep['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
