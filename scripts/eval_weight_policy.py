"""Step 6: one comparison table of every arm on a split (val while developing, test at the end).

    conda activate pickpath
    python scripts/eval_weight_policy.py --split val
    python scripts/eval_weight_policy.py --split test --policy runs/sac_c1/best.zip

Rows: random | NAVSIM fixed | CMA-ES fixed (results/rl/fixed_weights.json, if present) |
      SAC policy (--policy, if given) | weight oracle (best weights per record in hindsight: the
      ceiling for ANY weight policy) | oracle (true futures; ceiling, not deployable).
Columns: collision rate, mean true ep, STOP rate, oracle agreement; for "multi" (>= 2 options, STOP
counted: where SAC trains), "drive2" (>= 2 driving options) and all records. Saved to results/rl/eval_<split>.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlm_jetracer.rl import baselines, tables  # noqa: E402


def policy_cfg(cfg: dict, policy_path: str) -> dict:
    """cfg with the run's action layout (bandit.stop_bias / stop_bias_range / fixed_weights) taken
    from <run>/metrics.json (or <run>/config.json, written at the start of training) when it exists,
    also for <run>/chunks/*.zip (planC 4.7c); else cfg unchanged (old 4-weight runs)."""
    d = os.path.dirname(os.path.abspath(policy_path))
    found = [os.path.join(r, f) for r in (d, os.path.dirname(d))          # <run>/x.zip or <run>/chunks/x.zip
             for f in ("metrics.json", "config.json") if os.path.exists(os.path.join(r, f))]
    if not found:
        return cfg
    run_b = json.load(open(found[0]))["cfg"]["bandit"]
    out = dict(cfg, bandit=dict(cfg["bandit"]))
    for k in ("stop_bias", "stop_bias_range", "fixed_weights"):
        if k in run_b:
            out["bandit"][k] = run_b[k]
    return out


def arms(cfg: dict, t: dict, policy_path: str = None, fixed_path: str = None) -> dict:
    low, high = cfg["weight_low"], cfg["weight_high"]
    out = {"random weights": baselines.evaluate_weights(
               t, baselines.random_weights(len(t["mask"]), low, high, seed=cfg["seeds"]["eval"])),
           "NAVSIM fixed [5,5,2,2]": baselines.evaluate_weights(t, baselines.NAVSIM_WEIGHTS)}
    if fixed_path and os.path.exists(fixed_path):
        w = json.load(open(fixed_path))["weights"]
        out[f"CMA-ES fixed {w}"] = baselines.evaluate_weights(t, w)
    if policy_path:
        from stable_baselines3 import SAC
        model = SAC.load(policy_path, device="cpu")
        w, bias = baselines.policy_decisions(model, t, policy_cfg(cfg, policy_path))
        out["SAC policy"] = baselines.evaluate_weights(t, w, stop_bias=bias)
    out["weight oracle (hindsight best weights)"] = baselines.evaluate_weight_oracle(
        t, low, high, seed=cfg["seeds"]["eval"])
    out["weight + STOP oracle (hindsight; ceiling with a STOP bias)"] = baselines.evaluate_weight_oracle(
        t, low, high, seed=cfg["seeds"]["eval"], with_stop=True)
    out["oracle (true futures)"] = baselines.evaluate_oracle(t)
    return out


def markdown(results: dict, split: str) -> str:
    lines = [f"Split `{split}`. Pick on predicted futures, graded on true futures.", "",
             "| Arm | multi: collision | multi: ep | multi: STOP | multi: =oracle | drive2: collision | drive2: ep | all: collision | all: ep |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, m in results.items():
        a, d, b = m["multi"], m["drive2"], m["all"]
        lines.append(f"| {name} | {a['collision_rate']:.3f} | {a['mean_ep']:.3f} | {a['stop_rate']:.3f} | "
                     f"{a['oracle_agree']:.3f} | {d['collision_rate']:.3f} | {d['mean_ep']:.3f} | "
                     f"{b['collision_rate']:.3f} | {b['mean_ep']:.3f} |")
    n = next(iter(results.values()))
    lines += ["", f"multi = >= 2 options, STOP counted (n = {n['multi']['n']}); drive2 = >= 2 driving options "
                  f"(n = {n['drive2']['n']}); all n = {n['all']['n']}."]
    return "\n".join(lines)


def weight_dependence(cfg: dict, t: dict, policy_path: str, near_m: float = 1.5) -> str:
    """Does the policy's weight mix depend on the scene? Mean share of the total weight per sub-score
    on the multi records, nearest actor (obs[:, 2]) < near_m vs >= near_m, plus the per-record std."""
    from stable_baselines3 import SAC
    model = SAC.load(policy_path, device="cpu")
    rows = baselines.option_rows(t, cfg["bandit"]["min_options"])
    w_full, bias = baselines.policy_decisions(model, t, policy_cfg(cfg, policy_path))
    w = w_full[rows]
    share = w / w.sum(axis=1, keepdims=True)
    near = t["obs"][rows, 2] < near_m
    fmt = lambda v: "[" + ", ".join(f"{x:.2f}" for x in v) + "]"
    out = (f"Policy weight shares [ep, ttc, clear, comfort] on multi: nearest actor < {near_m} m "
           f"(n = {int(near.sum())}) {fmt(share[near].mean(0))} vs >= {near_m} m (n = {int((~near).sum())}) "
           f"{fmt(share[~near].mean(0))}; per-record weight std {fmt(w.std(0))}")
    if bias is not None:   # planC 4.7c: does the caution (STOP bias) follow the scene?
        bb = bias[rows]
        d = t["obs"][rows, 2]
        bins = [0, 0.75, 1.5, 3.0, 1e9]
        parts = [f"[{lo:g}, {hi:g}) m: n {int(((d >= lo) & (d < hi)).sum())} bias {bb[(d >= lo) & (d < hi)].mean():.3f}"
                 for lo, hi in zip(bins, bins[1:]) if ((d >= lo) & (d < hi)).any()]
        out += ("\nSTOP bias by nearest-actor distance: " + "; ".join(parts)
                + f"; overall mean {bb.mean():.3f} std {bb.std():.3f}")
    # caution in outcomes: how often the policy takes STOP, and how often it truly crashes, per distance bin
    pick = baselines.picks(t, w_full, stop_bias=bias)[rows]
    nav = baselines.picks(t, baselines.NAVSIM_WEIGHTS)[rows]
    d = t["obs"][rows, 2]
    stop_p, stop_n = t["is_stop"][rows, pick], t["is_stop"][rows, nav]
    crash_p, crash_n = t["true_collides"][rows, pick], t["true_collides"][rows, nav]
    bins = [0, 0.75, 1.5, 3.0, 1e9]
    parts = []
    for lo, hi in zip(bins, bins[1:]):
        m = (d >= lo) & (d < hi)
        if m.any():
            parts.append(f"[{lo:g}, {hi:g}) m (n {int(m.sum())}): STOP {stop_p[m].mean():.3f} (NAVSIM {stop_n[m].mean():.3f}), "
                         f"crash {crash_p[m].mean():.3f} (NAVSIM {crash_n[m].mean():.3f})")
    out += "\nPolicy vs NAVSIM by nearest-actor distance: " + "; ".join(parts)
    # does the caution follow the REAL risk? (true crash of the NAVSIM pick is graded info, used only here)
    risky = crash_n.astype(bool)
    if risky.any() and (~risky).any():
        out += (f"\nWhen the NAVSIM pick truly crashes (n {int(risky.sum())}) vs not (n {int((~risky).sum())}): "
                f"policy STOP rate {stop_p[risky].mean():.3f} vs {stop_p[~risky].mean():.3f}"
                + (f", mean STOP bias {bias[rows][risky].mean():.3f} vs {bias[rows][~risky].mean():.3f}"
                   if bias is not None else ""))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/rl.yaml")
    ap.add_argument("--split", default="val")
    ap.add_argument("--policy", help="SB3 SAC .zip (e.g. runs/sac_c1/best.zip)")
    ap.add_argument("--fixed", default="results/rl/fixed_weights.json")
    ap.add_argument("--out_dir", default="results/rl")
    ap.add_argument("--tables_dir", help="override tables_dir in the config (e.g. data/v1/tables)")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(args.config))
    if args.tables_dir:
        cfg["tables_dir"] = args.tables_dir
    t = tables.load(os.path.join(cfg["tables_dir"], f"{args.split}.npz"))
    md = markdown(arms(cfg, t, args.policy, args.fixed), args.split)
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"eval_{args.split}.md")
    open(path, "w").write(md + "\n")
    if args.policy:
        md += "\n\n" + weight_dependence(cfg, t, args.policy)
    print(md)
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
