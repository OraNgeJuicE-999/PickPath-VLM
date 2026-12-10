"""Step 5: CMA-ES tuned FIXED weights (baseline B2), tuned on train, reported on val.

    conda activate pickpath
    python scripts/tune_fixed_weights.py                       # -> results/rl/fixed_weights.json

CMA-ES searches log-weights (4 numbers). Objective on the train table, the same goal SAC has:
maximise mean true ep, subject to collision rate <= epsilon. Weight sets that break the constraint
are not thrown away (the search would see a flat -inf) but ranked below every feasible set by how
far over epsilon they are. Weights are clipped to [weight_low, weight_high] like the policy's.
The tuning set is chosen with --rows: "multi" (>= 2 options counting STOP, what SAC trains on) or "all".
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cma
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlm_jetracer.rl import baselines, tables  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/rl.yaml")
    ap.add_argument("--rows", choices=["multi", "all"], default="multi")
    ap.add_argument("--out", default="results/rl/fixed_weights.json")
    ap.add_argument("--tables_dir", help="override tables_dir in the config (e.g. data/v1/tables)")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(args.config))
    if args.tables_dir:
        cfg["tables_dir"] = args.tables_dir
    eps, low, high = cfg["bandit"]["epsilon"], cfg["weight_low"], cfg["weight_high"]
    tr = tables.load(os.path.join(cfg["tables_dir"], "train.npz"))
    va = tables.load(os.path.join(cfg["tables_dir"], "val.npz"))
    rows = (baselines.option_rows(tr, cfg["bandit"]["min_options"]) if args.rows == "multi"
            else np.arange(len(tr["n_driving"])))
    sub = {k: v[rows] for k, v in tr.items()}

    def to_w(x):
        return np.clip(np.exp(x), low, high)

    def objective(x):                     # CMA-ES minimises
        m = baselines.evaluate_weights(sub, to_w(x))["all"]
        over = max(0.0, m["collision_rate"] - eps)
        return -m["mean_ep"] + (10.0 * over + 1.0 if over > 0 else 0.0)

    c = cfg["cma"]
    x0 = np.log(np.array(baselines.NAVSIM_WEIGHTS))
    es = cma.CMAEvolutionStrategy(x0, c["sigma0"], {"seed": c["seed"] + 1, "maxfevals": c["max_evals"],
                                                    "verbose": -9})
    best_x, best_f = x0, objective(x0)
    while not es.stop():
        xs = es.ask()
        fs = [objective(x) for x in xs]
        es.tell(xs, fs)
        i = int(np.argmin(fs))
        if fs[i] < best_f:
            best_x, best_f = xs[i], fs[i]
    w = to_w(best_x)

    report = {"weights": [round(float(v), 4) for v in w],
              "weight_names": ["ep", "ttc", "clear", "comfort"],
              "tuned_on": f"train/{args.rows}", "epsilon": eps, "evals": int(es.countevals),
              "train": baselines.evaluate_weights(tr, w), "val": baselines.evaluate_weights(va, w),
              "navsim_train": baselines.evaluate_weights(tr, baselines.NAVSIM_WEIGHTS)}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=1)
    t, v = report["train"]["multi"], report["val"]["multi"]
    print(f"CMA-ES weights (ep, ttc, clear, comfort) = {report['weights']}  ({report['evals']} evals)")
    print(f"  train multi: collision {t['collision_rate']:.3f}  ep {t['mean_ep']:.3f}")
    print(f"  val   multi: collision {v['collision_rate']:.3f}  ep {v['mean_ep']:.3f}")
    print(f"  -> {args.out}")


if __name__ == "__main__":
    main()
