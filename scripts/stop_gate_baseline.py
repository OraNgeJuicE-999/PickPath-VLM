"""Non-RL baseline for the STOP-bias action space (planC 4.7c): a supervised "will this pick crash?"
classifier with the SAME inputs as the SAC policy, plus a STOP threshold.

    PYTHONPATH=. python scripts/stop_gate_baseline.py --tables_dir data/v1/tables --out_dir results/rl/v1

1. Fixed weights (default NAVSIM [5, 5, 2, 2]) pick a candidate on the PREDICTED table.
2. A small MLP (inputs: obs 55 + predicted table 36 + predicted gate / sub-scores of that pick 5)
   predicts whether the pick TRULY collides. Trained on train multi (BCE, AdamW), early-stopped on
   val AUC.
3. If the predicted risk > threshold, the car takes STOP instead. The threshold is chosen on val
   (largest val ep with val collision <= epsilon; the same rule as SAC's early stopping), then the
   classifier + threshold are applied unchanged to test.
It separates "SAC problem" from "information problem": if this reaches the target and SAC does not,
the inputs carry the information and the RL is what fails.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlm_jetracer.rl import baselines, tables  # noqa: E402


def features(t: dict, weights) -> tuple:
    """(X float32 (R, F), y = pick truly collides (R,), pick (R,), stop slot (R,))."""
    tp = tables.with_pred_table(t)
    pk = baselines.picks(t, weights)
    R = np.arange(len(pk))
    X = np.concatenate([tp["obs"], t["pred_gates"][R, pk][:, None], t["pred_scores"][R, pk]], axis=1)
    stop = (t["is_stop"] & t["mask"]).argmax(axis=1)
    return X.astype(np.float32), t["true_collides"][R, pk].astype(np.float32), pk, stop


def auc(s: np.ndarray, y: np.ndarray) -> float:
    o = np.argsort(s)
    r = np.empty(len(s))
    r[o] = np.arange(len(s))
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))


def gated_metrics(t, pk, stop, risk, thr, rows) -> dict:
    pick = pk.copy()
    has_stop = (t["is_stop"] & t["mask"]).any(axis=1)
    go_stop = (risk > thr) & has_stop
    pick[go_stop] = stop[go_stop]
    return baselines.evaluate_picks(t, pick)["multi"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/rl.yaml")
    ap.add_argument("--tables_dir", default="data/v1/tables")
    ap.add_argument("--weights", type=float, nargs=4, default=list(baselines.NAVSIM_WEIGHTS))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--weight_decay", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--out_dir", default="results/rl/v1")
    ap.add_argument("--select_eps", type=float, nargs="+",
                    help="val-collision limit(s) for the threshold (default: epsilon); one table row per limit")
    ap.add_argument("--save_model", help="optional: save the classifier + normalisation + thresholds here "
                    "(torch .pt; used closed loop by rl/weight_provider.StopGate)")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    cfg = yaml.safe_load(open(args.config))
    eps, mo = cfg["bandit"]["epsilon"], cfg["bandit"]["min_options"]

    T = {s: tables.load(os.path.join(args.tables_dir, f"{s}.npz")) for s in ["train", "val"] + [
        s for s in args.splits if s != "val"]}
    F = {s: features(t, args.weights) for s, t in T.items()}
    rows = {s: baselines.option_rows(t, mo) for s, t in T.items()}
    Xtr, ytr = F["train"][0][rows["train"]], F["train"][1][rows["train"]]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    norm = lambda X: torch.tensor((X - mu) / sd)
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], args.hidden), torch.nn.ReLU(),
                              torch.nn.Linear(args.hidden, args.hidden), torch.nn.ReLU(),
                              torch.nn.Linear(args.hidden, 1))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=args.weight_decay)
    X, Y = norm(Xtr), torch.tensor(ytr)
    Xv, yv = norm(F["val"][0][rows["val"]]), F["val"][1][rows["val"]]
    best_auc, best_state, log = -1.0, None, []
    for ep in range(args.epochs):
        net.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 256):
            b = perm[i:i + 256]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(X[b]).squeeze(1), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            a = auc(net(Xv).squeeze(1).numpy(), yv)
        log.append(round(a, 4))
        if a > best_auc:
            best_auc, best_state = a, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)

    def risk(s):
        with torch.no_grad():
            return torch.sigmoid(net(norm(F[s][0])).squeeze(1)).numpy()

    # threshold on val: the same constraint-aware rule as SAC's early stopping (limit = select_eps or epsilon)
    rv = risk("val")
    cands = np.unique(np.quantile(rv[rows["val"]], np.linspace(0.70, 1.0, 301)))
    R = {s: risk(s) for s in args.splits}
    report = {"weights": args.weights, "val_auc_per_epoch": log, "best_val_auc": best_auc, "epsilon": eps,
              "auc": {s: auc(R[s][rows[s]], F[s][1][rows[s]]) for s in args.splits}, "rows": []}
    lines = [f"STOP-gate baseline (weights {args.weights}, MLP 2x{args.hidden}, best val AUC {best_auc:.3f}; "
             f"AUC " + ", ".join(f"{s} {a:.3f}" for s, a in report["auc"].items()) + "; threshold chosen on val)", "",
             "| val limit | threshold | " + " | ".join(f"{s}: collision | {s}: ep | {s}: STOP" for s in args.splits) + " |",
             "|---|---|" + "---|---|---|" * len(args.splits)]
    for lim in (args.select_eps or [eps]):
        best = None
        for thr in np.append(cands, np.inf):
            m = gated_metrics(T["val"], F["val"][2], F["val"][3], rv, thr, rows["val"])
            ok = m["collision_rate"] <= lim
            key = (ok, m["mean_ep"] if ok else -m["collision_rate"])
            if best is None or key > best[0]:
                best = (key, float(thr))
        thr = best[1]
        row = {"limit": lim, "threshold": thr}
        cells = []
        for s in args.splits:
            m = gated_metrics(T[s], F[s][2], F[s][3], R[s], thr, rows[s])
            row[s] = m
            cells.append(f"{m['collision_rate']:.3f} | {m['mean_ep']:.3f} | {m['stop_rate']:.3f}")
        report["rows"].append(row)
        lines.append(f"| {lim:g} | {thr:.3f} | " + " | ".join(cells) + " |")
    if args.save_model:
        os.makedirs(os.path.dirname(args.save_model) or ".", exist_ok=True)
        torch.save({"state_dict": net.state_dict(), "n_in": int(Xtr.shape[1]), "hidden": args.hidden,
                    "mu": mu, "sd": sd, "weights": list(args.weights),
                    "thresholds": {str(r["limit"]): r["threshold"] for r in report["rows"]},
                    "default_limit": str(report["rows"][0]["limit"]), "best_val_auc": best_auc,
                    "seed": args.seed}, args.save_model)
    md = "\n".join(lines)
    print(md)
    os.makedirs(args.out_dir, exist_ok=True)
    tag = "_".join(f"{w:g}" for w in args.weights)
    json.dump(report, open(os.path.join(args.out_dir, f"stop_gate_{tag}.json"), "w"), indent=1)
    open(os.path.join(args.out_dir, f"stop_gate_{tag}.md"), "w").write(md + "\n")


if __name__ == "__main__":
    main()
