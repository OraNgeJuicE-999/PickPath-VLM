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
        out["SAC policy"] = baselines.evaluate_weights(t, baselines.policy_weights(model, t, low, high))
    out["weight oracle (hindsight best weights)"] = baselines.evaluate_weight_oracle(
        t, low, high, seed=cfg["seeds"]["eval"])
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


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/rl.yaml")
    ap.add_argument("--split", default="val")
    ap.add_argument("--policy", help="SB3 SAC .zip (e.g. runs/sac_c1/best.zip)")
    ap.add_argument("--fixed", default="results/rl/fixed_weights.json")
    ap.add_argument("--out_dir", default="results/rl")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(args.config))
    t = tables.load(os.path.join(cfg["tables_dir"], f"{args.split}.npz"))
    md = markdown(arms(cfg, t, args.policy, args.fixed), args.split)
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"eval_{args.split}.md")
    open(path, "w").write(md + "\n")
    print(md)
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
