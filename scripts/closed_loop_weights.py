"""Closed-loop test of the scorer weight policies in the 2D simulator (docs/planC.md 4.7d).

    PYTHONPATH=. python scripts/closed_loop_weights.py run --n 50 --workers 8       # pilot
    PYTHONPATH=. python scripts/closed_loop_weights.py run --n 200 --workers 8      # resumes
    PYTHONPATH=. python scripts/closed_loop_weights.py report

Every arm drives the SAME scenes (seed -> scene, identical for all arms) with eval/closed_loop.run_episode
unchanged (slow decide loop + fast pure-pursuit / safety-monitor loop). Arms:
    navsim       FixedWeights [5, 5, 2, 2]
    cmaes        FixedWeights from results/rl/v1/fixed_weights.json (CMA-ES v1)
    sac_w4       PolicyWeights runs/sac_c1_v1_n64_pred_lr5/best.zip (4 weights)
    sac_sb       PolicyWeights runs/sac_c1_v1_sb_n64_pred_li25/best.zip (4 weights + STOP bias; candidate)
    stop_gate    StopGate results/rl/closed_loop/stop_gate/stop_gate_navsim.pt (NAVSIM + "pick crashes?" MLP, val limit 0.05)
    planner      E0: the planner's own path ("normal")
    expert_true  PRIVILEGED upper bound: NAVSIM weights on the TRUE actor futures (not deployable)
Extra arms can be listed with --arms (see ARMS).

Scenes: seed = base_seed + k (default 910000 + k, closed-loop eval range 900000+, never a training seed);
level = LEVEL_CYCLE[k % 12] (configs/data.yaml collect.levels mix 50:150:250:150 = 1:3:5:3); scene =
scene_generator.sample_scene(level, default_rng(seed)), re-drawn (same rng) until the planner finds a
first path, as in eval/closed_loop.main.

Vehicle: configs/vehicle.yaml with rear_axle_to_center_m forced to 0.15 (the value the policies' tables
were built with; the yaml may say 0.16 now). Applies to the sim, planner, monitor, tracker and scorer.

Output (resumable, one JSONL line per episode): results/rl/closed_loop/episodes/<arm>.jsonl;
report -> results/rl/closed_loop/summary.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUT = "results/rl/closed_loop"
LEVEL_CYCLE = [2, 1, 3, 2, 0, 2, 1, 3, 2, 1, 3, 2]          # 1x L0, 3x L1, 5x L2, 3x L3 per 12
STOPPED_V = 0.05                                             # m/s, the sim's "stopped" threshold
FREEZE_SHARE = 0.5                                           # freeze: no goal, no collision, stopped > 50 % of the time

ARMS = {
    "navsim": ("fixed", [5.0, 5.0, 2.0, 2.0]),
    "cmaes": ("fixed_json", "results/rl/v1/fixed_weights.json"),
    "sac_w4": ("policy", "runs/sac_c1_v1_n64_pred_lr5/best.zip"),
    "sac_sb": ("policy", "runs/sac_c1_v1_sb_n64_pred_li25/best.zip"),
    "sac_sbonly": ("policy", "runs/sac_c1_v1_sbonly_navsim_li25/best.zip"),
    "sac_sb_streak3": ("policy_streak3", "runs/sac_c1_v1_sb_n64_pred_li25/best.zip"),
    "stop_gate": ("gate", "results/rl/closed_loop/stop_gate/stop_gate_navsim.pt"),
    "planner": ("planner", None),
    "expert_true": ("expert", [5.0, 5.0, 2.0, 2.0]),
}
DEFAULT_ARMS = ["navsim", "cmaes", "sac_w4", "sac_sb", "stop_gate", "planner", "expert_true"]
LABELS = {"navsim": "NAVSIM fixed [5,5,2,2]", "cmaes": "CMA-ES v1 fixed", "sac_w4": "SAC 4 weights (run 1)",
          "sac_sb": "SAC 4 weights + STOP bias (run 5)", "sac_sbonly": "SAC STOP bias only (run 6)",
          "sac_sb_streak3": "run 5 + STOP-streak limit 3 (fix, tuned on these seeds)",
          "stop_gate": "STOP-gate MLP (limit 0.05)", "planner": "planner E0",
          "expert_true": "expert, TRUE futures (privileged)"}


def scene_for(k: int, base_seed: int, planner, params):
    from vlm_jetracer.data.collect import _solvable
    from vlm_jetracer.sim.scene_generator import sample_scene
    seed = base_seed + k
    level = LEVEL_CYCLE[k % len(LEVEL_CYCLE)]
    rng = np.random.default_rng(seed)
    for _ in range(20):
        scene = sample_scene(level, rng)
        if _solvable(scene, planner, params):
            break
    return seed, level, scene


# --------------------------------------------------------------------------- worker

_W = {}


def _init_worker(rear_axle: float):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    import yaml
    torch.set_num_threads(1)
    from vlm_jetracer.control.path_tracker import PathTracker
    from vlm_jetracer.control.safety_monitor import SafetyMonitor
    from vlm_jetracer.planning.hybrid_st_astar.search import HybridSTAStar, PlannerConfig
    from vlm_jetracer.rl.weight_provider import closed_loop_params
    from vlm_jetracer.sim.kinematic_sim import KinematicSim
    params = closed_loop_params("configs/vehicle.yaml", rear_axle)
    with open("configs/planner.yaml") as f:
        pred_cfg = yaml.safe_load(f)["prediction"]
    with open("configs/data.yaml") as f:
        episode_s = yaml.safe_load(f)["collect"]["episode_s"]
    with open("configs/rl.yaml") as f:
        rl_cfg = yaml.safe_load(f)
    _W.update(params=params, pred_cfg=pred_cfg, rl_cfg=rl_cfg, episode_s=episode_s,
              planner=HybridSTAStar(params, PlannerConfig.from_yaml("configs/planner.yaml")),
              sim=KinematicSim(params, episode_s=episode_s, future_s=pred_cfg["horizon_s"]),
              tracker=PathTracker(params), monitor=SafetyMonitor(params), selectors={})


def make_selector(arm: str, sim):
    from vlm_jetracer.eval.offline_eval import PlannerSelector
    from vlm_jetracer.rl import weight_provider as wp
    kind, arg = ARMS[arm]
    cfg, pred, params = _W["rl_cfg"], _W["pred_cfg"], _W["params"]
    if kind == "fixed":
        return wp.AdaptiveGeometricSelector(wp.FixedWeights(arg), cfg, pred, params, arm)
    if kind == "fixed_json":
        with open(arg) as f:
            return wp.AdaptiveGeometricSelector(wp.FixedWeights(json.load(f)["weights"]), cfg, pred, params, arm)
    if kind == "policy":
        return wp.AdaptiveGeometricSelector(wp.PolicyWeights(arg), cfg, pred, params, arm)
    if kind == "policy_streak3":      # anti-freeze fix, TUNED ON THE CLOSED-LOOP SEEDS (planC 4.7d)
        return wp.AdaptiveGeometricSelector(wp.PolicyWeights(arg), cfg, pred, params, arm, max_stop_streak=3)
    if kind == "gate":
        return wp.AdaptiveGeometricSelector(wp.StopGate(arg, cfg, limit="0.05"), cfg, pred, params, arm)
    if kind == "planner":
        return wp.LoggingSelector(PlannerSelector(), arm)
    if kind == "expert":
        return wp.TrueFuturesSelector(sim, arg, cfg, pred, params, arm)
    raise ValueError(arm)


def longest_run(flags) -> int:
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def run_one(job):
    arm, k, base_seed = job
    from vlm_jetracer.eval.closed_loop import run_episode
    W = _W
    sel = W["selectors"].get(arm)
    if sel is None:
        sel = W["selectors"][arm] = make_selector(arm, W["sim"])
    sel.reset_log()
    t0 = time.perf_counter()
    seed, level, scene = scene_for(k, base_seed, W["planner"], W["params"])
    ep = run_episode(W["sim"], W["planner"], sel, W["tracker"], W["monitor"], scene, seed, W["pred_cfg"])
    hist = W["sim"].ego_history
    dt = np.diff([e.t for e in hist])
    stopped = np.array([abs(e.v) < STOPPED_V for e in hist[1:]])
    stops = [d["stop"] for d in sel.log]
    ep.update(arm=arm, k=k, wall_s=round(time.perf_counter() - t0, 2),
              stopped_time_s=float((dt * stopped).sum()), stopped_share=float((dt * stopped).sum() / max(dt.sum(), 1e-9)),
              stop_decisions=int(sum(stops)), longest_stop_streak=longest_run(stops),
              final_goal_dist_m=float(math.hypot(hist[-1].x - W["sim"].goal.x, hist[-1].y - W["sim"].goal.y)),
              invalid_fallbacks=sum(int(d.get("invalid_fallback", False)) for d in sel.log),
              decision_log=sel.log, rear_axle_to_center_m=W["params"].rear_axle_to_center_m)
    return ep


def done_keys(path: str) -> set:
    if not os.path.exists(path):
        return set()
    out = set()
    with open(path) as f:
        for line in f:
            try:
                out.add(json.loads(line)["k"])
            except (json.JSONDecodeError, KeyError):
                pass
    return out


def cmd_run(args):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    os.makedirs(os.path.join(args.out, "episodes"), exist_ok=True)
    paths = {a: os.path.join(args.out, "episodes", f"{a}.jsonl") for a in args.arms}
    have = {a: done_keys(p) for a, p in paths.items()}
    jobs = [(a, k, args.base_seed) for k in range(args.start, args.n) for a in args.arms if k not in have[a]]
    print(f"{len(jobs)} episodes to run ({sum(map(len, have.values()))} already done), {args.workers} workers",
          flush=True)
    t0, n = time.time(), 0
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(args.rear_axle,)) as ex:
        futs = {ex.submit(run_one, j): j for j in jobs}
        for fut in as_completed(futs):
            ep = fut.result()
            with open(paths[ep["arm"]], "a") as f:
                f.write(json.dumps(ep) + "\n")
            n += 1
            print(f"[{n}/{len(jobs)} {time.time() - t0:6.0f}s] {ep['arm']:11s} k={ep['k']:4d} L{ep['level']} "
                  f"{ep['outcome']:9s} t={ep['time_s']:4.1f} stopdec={ep['stop_decisions']:2d}/{ep['decisions']:2d} "
                  f"streak={ep['longest_stop_streak']:2d} stopped={ep['stopped_share']:.2f} wall={ep['wall_s']:.0f}s",
                  flush=True)


# --------------------------------------------------------------------------- report

def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def boot_mean(x, n_boot: int = 2000, seed: int = 0) -> tuple:
    x = np.asarray(x, float)
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return (float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)))


def is_freeze(e: dict) -> bool:
    return e["outcome"] == "timeout" and e["stopped_share"] > FREEZE_SHARE


CHOSEN_FREEZE_STREAK = 10      # chosen freeze: freeze + >= this many consecutive STOPs chosen while driving was possible


def chosen_stops(e: dict) -> list:
    """Per decision: STOP picked although a valid driving candidate existed (the selector's choice;
    STOP with n_driving 0 is forced by the planner and the same for every arm)."""
    return [d["stop"] and d["n_driving"] > 0 for d in e["decision_log"]]


def is_chosen_freeze(e: dict) -> bool:
    return is_freeze(e) and longest_run(chosen_stops(e)) >= CHOSEN_FREEZE_STREAK


def arm_metrics(eps: list) -> dict:
    n = len(eps)
    if n == 0:
        return {"n": 0}
    m = {"n": n}
    flags = {"goal": [e["outcome"] == "goal" for e in eps],
             "collision": [e["outcome"] == "collision" for e in eps],
             "timeout": [e["outcome"] == "timeout" for e in eps],
             "stopped_contact": [e["contacts_while_stopped"] > 0 for e in eps],
             "freeze": [is_freeze(e) for e in eps],
             "chosen_freeze": [is_chosen_freeze(e) for e in eps]}
    for k, f in flags.items():
        c = int(sum(f))
        m[k] = {"rate": c / n, "k": c, "ci": wilson(c, n)}
    tg = [e["time_s"] for e in eps if e["outcome"] == "goal"]
    m["time_to_goal"] = {"mean": float(np.mean(tg)) if tg else float("nan"), "ci": boot_mean(tg)}
    dec = sum(e["decisions"] for e in eps)
    m["stop_decision_rate"] = sum(e["stop_decisions"] for e in eps) / max(dec, 1)
    cs = [chosen_stops(e) for e in eps]
    m["chosen_stop_rate"] = sum(map(sum, cs)) / max(sum(sum(d["n_driving"] > 0 for d in e["decision_log"]) for e in eps), 1)
    cstreak = [longest_run(c) for c in cs]
    m["longest_chosen_stop_streak"] = {"mean": float(np.mean(cstreak)), "ci": boot_mean(cstreak),
                                       "p90": float(np.quantile(cstreak, 0.9)), "max": int(max(cstreak)),
                                       "hist": {int(a): int(b) for a, b in zip(*np.unique(cstreak, return_counts=True))}}
    m["streak_overrides"] = int(sum(d.get("streak_override", False) for e in eps for d in e["decision_log"]))
    streak = [e["longest_stop_streak"] for e in eps]
    m["longest_stop_streak"] = {"mean": float(np.mean(streak)), "ci": boot_mean(streak),
                                "p90": float(np.quantile(streak, 0.9)), "max": int(max(streak))}
    share = np.array([e["stopped_share"] for e in eps])
    m["stopped_share"] = {"mean": float(share.mean()),
                          "hist": {f"{lo:.1f}-{lo + 0.1:.1f}": int(((share >= lo) & (share < lo + 0.1 + (lo >= 0.89))).sum())
                                   for lo in np.round(np.arange(0, 1.0, 0.1), 1)}}
    to = [e for e in eps if e["outcome"] == "timeout"]
    m["timeout_stopped_share_mean"] = float(np.mean([e["stopped_share"] for e in to])) if to else float("nan")
    m["timeout_final_goal_dist_mean"] = float(np.mean([e["final_goal_dist_m"] for e in to])) if to else float("nan")
    m["streak_hist"] = {int(s): int(c) for s, c in zip(*np.unique(streak, return_counts=True))}
    m["monitor_brakes_mean"] = float(np.mean([e["validator_rejections"] for e in eps]))
    m["invalid_fallbacks"] = int(sum(e.get("invalid_fallbacks", 0) for e in eps))
    m["decisions_mean"] = dec / n
    return m


def paired(a: dict, b: dict, key) -> dict:
    """Paired comparison on common seeds: arm a vs reference b, for a 0/1 outcome key(e).
    Discordant pairs + exact two-sided sign test + bootstrap CI of the rate difference."""
    from math import comb
    ks = sorted(set(a) & set(b))
    xa = np.array([key(a[k]) for k in ks], float)
    xb = np.array([key(b[k]) for k in ks], float)
    n10, n01 = int(((xa == 1) & (xb == 0)).sum()), int(((xa == 0) & (xb == 1)).sum())
    nd = n10 + n01
    p = min(1.0, 2 * sum(comb(nd, i) for i in range(0, min(n10, n01) + 1)) / 2 ** nd) if nd else 1.0
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(ks), (2000, len(ks)))
    d = (xa[idx] - xb[idx]).mean(1)
    return {"n": len(ks), "diff": float((xa - xb).mean()), "ci": (float(np.quantile(d, .025)), float(np.quantile(d, .975))),
            "a_only": n10, "ref_only": n01, "p_sign": p}


def load_eps(out: str, arm: str, n_max=None) -> dict:
    path = os.path.join(out, "episodes", f"{arm}.jsonl")
    eps = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:          # a line cut by a killed run
                    continue
                if n_max is None or e["k"] < n_max:
                    eps[e["k"]] = e
    return eps


def cmd_report(args):
    arms = [a for a in args.arms if os.path.exists(os.path.join(args.out, "episodes", f"{a}.jsonl"))]
    E = {a: load_eps(args.out, a, args.n) for a in arms}
    common = sorted(set.intersection(*[set(e) for e in E.values()])) if E else []
    if not args.all_seeds:
        E = {a: {k: e[k] for k in common} for a, e in E.items()}
    summ = {"freeze_definition": f"outcome timeout and ego stopped (|v| < {STOPPED_V}) > {FREEZE_SHARE:.0%} of the episode",
            "chosen_freeze_definition": f"freeze and >= {CHOSEN_FREEZE_STREAK} consecutive STOP decisions taken while "
                                        "a valid driving candidate existed",
            "n_common_seeds": len(common), "arms": {}}
    pct = lambda r: f"{100 * r['rate']:.1f} [{100 * r['ci'][0]:.1f}, {100 * r['ci'][1]:.1f}]"
    lines = [f"Closed loop, 2D kinematic sim, {len(common)} common scenes (seeds {args.base_seed}+k), "
             f"rear_axle_to_center_m 0.15. Rates in % with Wilson 95 % CI; time to goal = mean over goal episodes "
             f"(bootstrap CI); freeze = {summ['freeze_definition']}; chosen freeze = {summ['chosen_freeze_definition']}; "
             f"chosen STOP = STOP although a valid driving candidate existed.", "",
             "| arm | n | goal | collision | stopped contact | timeout | freeze (all) | chosen freeze | time to goal (s) | STOP dec. % (chosen %) | longest chosen STOP streak (mean / p90 / max) | monitor brakes / ep |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in arms:
        eps = list(E[a].values())
        m = {"all": arm_metrics(eps)}
        for L in range(4):
            m[f"level_{L}"] = arm_metrics([e for e in eps if e["level"] == L])
        if "navsim" in E and a != "navsim":
            m["paired_vs_navsim"] = {o: paired(E[a], E["navsim"], f) for o, f in [
                ("collision", lambda e: e["outcome"] == "collision"), ("goal", lambda e: e["outcome"] == "goal"),
                ("freeze", is_freeze), ("chosen_freeze", is_chosen_freeze), ("stopped_contact", lambda e: e["contacts_while_stopped"] > 0)]}
        summ["arms"][a] = m
        x = m["all"]
        if not x["n"]:
            continue
        lines.append(f"| {LABELS.get(a, a)} | {x['n']} | {pct(x['goal'])} | {pct(x['collision'])} | {pct(x['stopped_contact'])} | "
                     f"{pct(x['timeout'])} | {pct(x['freeze'])} | {pct(x['chosen_freeze'])} | {x['time_to_goal']['mean']:.1f} "
                     f"[{x['time_to_goal']['ci'][0]:.1f}, {x['time_to_goal']['ci'][1]:.1f}] | {100 * x['stop_decision_rate']:.1f} "
                     f"({100 * x['chosen_stop_rate']:.1f}) | "
                     f"{x['longest_chosen_stop_streak']['mean']:.2f} / {x['longest_chosen_stop_streak']['p90']:.0f} / {x['longest_chosen_stop_streak']['max']} | "
                     f"{x['monitor_brakes_mean']:.2f} |")
    lines += ["", "Per level (goal / collision / chosen freeze %, n):", "",
              "| arm | " + " | ".join(f"L{L}" for L in range(4)) + " |", "|---|---|---|---|---|"]
    for a in arms:
        cells = []
        for L in range(4):
            x = summ["arms"][a][f"level_{L}"]
            cells.append("-" if not x["n"] else f"{100 * x['goal']['rate']:.0f} / {100 * x['collision']['rate']:.0f} / "
                         f"{100 * x['chosen_freeze']['rate']:.0f} (n {x['n']})")
        lines.append(f"| {LABELS.get(a, a)} | " + " | ".join(cells) + " |")
    if "navsim" in E:
        lines += ["", "Paired vs NAVSIM on the same seeds (difference in % points, bootstrap 95 % CI; "
                  "discordant episodes arm-only / NAVSIM-only; exact sign-test p):", "",
                  "| arm | collision | goal | freeze | chosen freeze | stopped contact |", "|---|---|---|---|---|---|"]
        for a in arms:
            if a == "navsim":
                continue
            pv = summ["arms"][a]["paired_vs_navsim"]
            lines.append(f"| {LABELS.get(a, a)} | " + " | ".join(
                f"{100 * pv[o]['diff']:+.1f} [{100 * pv[o]['ci'][0]:+.1f}, {100 * pv[o]['ci'][1]:+.1f}] "
                f"({pv[o]['a_only']}/{pv[o]['ref_only']}, p {pv[o]['p_sign']:.3f})"
                for o in ("collision", "goal", "freeze", "chosen_freeze", "stopped_contact")) + " |")
    lines += ["", "Freezing detail (stopped share of the episode, histogram 0.0-0.1 ... 0.9-1.0; timeouts: mean stopped "
              "share and mean final distance to goal):", ""]
    for a in arms:
        x = summ["arms"][a]["all"]
        lines.append(f"- {LABELS.get(a, a)}: hist {list(x['stopped_share']['hist'].values())}; timeouts "
                     f"{x['timeout']['k']} (stopped share {x['timeout_stopped_share_mean']:.2f}, goal dist "
                     f"{x['timeout_final_goal_dist_mean']:.2f} m); longest chosen-STOP streak counts "
                     f"{x['longest_chosen_stop_streak']['hist']}; streak overrides {x['streak_overrides']}")
    md = "\n".join(lines)
    print(md)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1, default=float)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(md + "\n")


def cmd_isaac_report(args):
    """Isaac runs (scripts/closed_loop_isaac.py) vs the 2D episodes of the same arm and seed."""
    import glob
    root = os.path.join(args.out, "isaac")
    E2 = {}
    summ, lines = {}, ["Isaac closed loop vs 2D (same arm, same seeds k). Rates % with Wilson 95 % CI.", ""]
    for d in sorted(p for p in glob.glob(os.path.join(root, "*")) if os.path.isdir(p)):
        tag = os.path.basename(d)
        lines += [f"**{tag}**", "",
                  "| arm | n | goal | collision | stopped contact | timeout | chosen freeze | time to goal | STOP dec. % | "
                  "wall contacts / ep | 2D same arm on these k: goal / collision | identical episodes | same pick per decision | "
                  "decision cycle s (median / p95) | candidates s (median / p95) | selector s (median) | render s (median) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        summ[tag] = {}
        for p in sorted(glob.glob(os.path.join(d, "episodes", "*.jsonl"))):
            arm = os.path.splitext(os.path.basename(p))[0]
            EI = load_eps(d, arm)
            if arm not in E2:
                E2[arm] = load_eps(args.out, arm)
            ks = sorted(set(EI) & set(E2[arm]))
            if not ks:
                continue
            I = [EI[k] for k in ks]
            D = [E2[arm][k] for k in ks]
            mi, md = arm_metrics(I), arm_metrics(D)
            ident = sum(a["outcome"] == b["outcome"] and [x["uid"] for x in a["decision_log"]] == [x["uid"] for x in b["decision_log"]]
                        for a, b in zip(I, D))
            same = tot = 0
            for a, b in zip(I, D):                 # decisions before the first difference in time stamps
                for x, y in zip(a["decision_log"], b["decision_log"]):
                    if abs(x["t"] - y["t"]) > 1e-6:
                        break
                    tot += 1
                    same += x["uid"] == y["uid"]
            dl = [x for e in I for x in e["decision_log"]]
            cyc = [x["cycle_s"] for x in dl if x.get("cycle_s") is not None]
            sel = [x["sel_s"] for x in dl if "sel_s" in x]
            gen = [x["gen_s"] for x in dl if x.get("gen_s") is not None]
            ren = [x["render_s"] for x in dl if "render_s" in x]
            wc = float(np.mean([e.get("wall_contacts", 0) for e in I]))
            pv = {o: paired({k: EI[k] for k in ks}, {k: E2[arm][k] for k in ks}, f) for o, f in [
                ("collision", lambda e: e["outcome"] == "collision"), ("goal", lambda e: e["outcome"] == "goal")]}
            summ[tag][arm] = {"isaac": mi, "2d_same_k": md, "identical_episodes": ident, "n": len(ks),
                              "decision_agreement": same / max(tot, 1), "decisions_compared": tot,
                              "cycle_s_median_p95": [float(np.median(cyc)) if cyc else None, float(np.quantile(cyc, .95)) if cyc else None],
                              "candidates_s_median_p95": [float(np.median(gen)), float(np.quantile(gen, .95))] if gen else None,
                              "selector_s_median": float(np.median(sel)) if sel else None,
                              "render_s_median": float(np.median(ren)) if ren else None,
                              "wall_contacts_mean": wc, "paired_vs_2d": pv}
            pct = lambda r: f"{100 * r['rate']:.1f} [{100 * r['ci'][0]:.1f}, {100 * r['ci'][1]:.1f}]"
            lines.append(f"| {LABELS.get(arm, arm)} | {mi['n']} | {pct(mi['goal'])} | {pct(mi['collision'])} | {pct(mi['stopped_contact'])} | "
                         f"{pct(mi['timeout'])} | {pct(mi['chosen_freeze'])} | {mi['time_to_goal']['mean']:.1f} | "
                         f"{100 * mi['stop_decision_rate']:.1f} | {wc:.2f} | {100 * md['goal']['rate']:.1f} / {100 * md['collision']['rate']:.1f} | "
                         f"{ident}/{len(ks)} | {same}/{tot} | "
                         + (f"{np.median(cyc):.2f} / {np.quantile(cyc, .95):.2f}" if cyc else "-") + " | "
                         + (f"{np.median(gen):.2f} / {np.quantile(gen, .95):.2f}" if gen else "-") + " | "
                         + (f"{np.median(sel):.3f}" if sel else "-") + " | " + (f"{np.median(ren):.3f}" if ren else "-") + " |")
        lines.append("")
    md_ = "\n".join(lines)
    print(md_)
    with open(os.path.join(root, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1, default=float)
    with open(os.path.join(root, "summary.md"), "w") as f:
        f.write(md_ + "\n")


FINAL_TABLE = "data/v1/tables_final/final_test.npz"   # data/v1/tables/final_test.npz exists (Dec 7, not ours): kept untouched
FINAL_OUT = os.path.join(OUT, "final_test")


def cmd_final_test(args):
    """ONE-TIME offline evaluation on data/v1 final_test multi (planC 4.7d). Refuses to run twice."""
    import yaml
    import torch
    from vlm_jetracer.rl import baselines, tables
    from vlm_jetracer.rl import weight_provider as wp
    done = os.path.join(FINAL_OUT, "final_test.json")
    if os.path.exists(done):
        raise SystemExit(f"{done} exists: final_test is used only once")
    os.makedirs(FINAL_OUT, exist_ok=True)
    with open("configs/rl.yaml") as f:
        cfg = yaml.safe_load(f)
    if not os.path.exists(FINAL_TABLE):
        with open("configs/planner.yaml") as f:
            cfg["prediction"] = yaml.safe_load(f)["prediction"]
        bcfg = dict(cfg, subscores=dict(cfg["subscores"], params=wp.closed_loop_params("configs/vehicle.yaml", args.rear_axle)))
        t0 = time.time()
        tables.save(FINAL_TABLE, tables.build_split("data/v1", "final_test", bcfg, workers=args.workers))
        print(f"built {FINAL_TABLE} ({time.time() - t0:.0f} s, rear_axle_to_center_m {args.rear_axle})", flush=True)
    t = tables.load(FINAL_TABLE)
    lo, hi = cfg["weight_low"], cfg["weight_high"]
    rows = {}
    rows["NAVSIM fixed [5,5,2,2]"] = baselines.evaluate_weights(t, baselines.NAVSIM_WEIGHTS)
    with open(ARMS["cmaes"][1]) as f:
        rows["CMA-ES v1 fixed"] = baselines.evaluate_weights(t, json.load(f)["weights"])
    for arm in ("sac_w4", "sac_sb"):
        pol = wp.PolicyWeights(ARMS[arm][1])
        w, b = baselines.policy_decisions(pol.model, t, pol.cfg)
        name = LABELS[arm] + (" = chosen policy (+ streak limit 3, which cannot trigger offline)" if arm == "sac_sb" else "")
        rows[name] = baselines.evaluate_weights(t, w, stop_bias=b)
    g = wp.StopGate(ARMS["stop_gate"][1], cfg, limit="0.05")
    tp = tables.with_pred_table(t)
    pk = baselines.picks(t, g.w)
    R = np.arange(len(pk))
    X = np.concatenate([tp["obs"], t["pred_gates"][R, pk][:, None], t["pred_scores"][R, pk]], 1).astype(np.float32)
    with torch.no_grad():
        risk = torch.sigmoid(g.net(torch.tensor((X - g.mu) / g.sd)).squeeze(1)).numpy()
    st = t["is_stop"] & t["mask"]
    go = (risk > g.threshold) & st.any(1)
    pk[go] = st.argmax(1)[go]
    rows[LABELS["stop_gate"]] = baselines.evaluate_picks(t, pk)
    rows["weight oracle (hindsight)"] = baselines.evaluate_weight_oracle(t, lo, hi)
    rows["weight + STOP oracle (hindsight)"] = baselines.evaluate_weight_oracle(t, lo, hi, with_stop=True)
    rows["oracle (true futures)"] = baselines.evaluate_oracle(t)
    lines = [f"final_test (data/v1, tables {FINAL_TABLE}, rear_axle_to_center_m {args.rear_axle}); evaluated ONCE "
             f"({time.strftime('%Y-%m-%d %H:%M')}). multi = >= 2 options, STOP counted. The chosen policy run 5 + "
             f"STOP-streak limit 3 picks exactly like run 5 here: every record is one decision with no history of the "
             f"policy's own previous STOPs, so the streak limit never triggers offline.", "",
             "| arm | multi n | collision | ep | STOP | all n | all collision | all ep |", "|---|---|---|---|---|---|---|---|"]
    for k, m in rows.items():
        a, x = m["multi"], m["all"]
        lines.append(f"| {k} | {a['n']} | {a['collision_rate']:.3f} | {a['mean_ep']:.3f} | {a['stop_rate']:.3f} | "
                     f"{x['n']} | {x['collision_rate']:.3f} | {x['mean_ep']:.3f} |")
    md = "\n".join(lines)
    print(md)
    with open(done, "w") as f:
        json.dump(rows, f, indent=1)
    with open(os.path.join(FINAL_OUT, "final_test.md"), "w") as f:
        f.write(md + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["run", "report", "final_test", "isaac_report"])
    ap.add_argument("--arms", nargs="+", default=DEFAULT_ARMS, choices=list(ARMS))
    ap.add_argument("--n", type=int, default=50, help="scenes k = start .. n-1")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--base_seed", type=int, default=910000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rear_axle", type=float, default=0.15,
                    help="rear_axle_to_center_m override (0.15 = what the policies were trained with)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--all_seeds", action="store_true", help="report: use every episode, not only common seeds")
    args = ap.parse_args(argv)
    if args.workers > 8:
        raise SystemExit("at most 8 workers (Isaac runs on the same machine)")
    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "isaac_report":
        cmd_isaac_report(args)
    elif args.cmd == "final_test":
        cmd_final_test(args)
    elif "--arms" not in (argv or sys.argv):          # report: every arm with episodes, in ARMS order
        args.arms = list(ARMS)
        if args.n == 50 and "--n" not in (argv or sys.argv):
            args.n = None
        cmd_report(args)
    else:
        if args.n == 50 and "--n" not in (argv or sys.argv):
            args.n = None
        cmd_report(args)


if __name__ == "__main__":
    main()
