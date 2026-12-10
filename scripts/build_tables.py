"""Step 3: precompute sub-score tables (predicted + true) for each split.

    PYTHONPATH=. python3 scripts/build_tables.py                    # configs/rl.yaml dataset, all splits
    PYTHONPATH=. python3 scripts/build_tables.py --split train --limit 50
    PYTHONPATH=. python3 scripts/build_tables.py --workers 16
    PYTHONPATH=. python3 scripts/build_tables.py --dataset data/v1 --out data/v1/tables

Writes <tables_dir>/<split>.npz (see vlm_jetracer/rl/tables.py). The slow part of the whole RL
plan (collision checks) happens only here; re-run it only when sub-score definitions change.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlm_jetracer.common.vehicle import VehicleParams  # noqa: E402
from vlm_jetracer.rl import tables  # noqa: E402

SPLITS = ["train", "val", "test", "final_test"]


def load_cfg(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    with open("configs/planner.yaml") as f:
        cfg["prediction"] = yaml.safe_load(f)["prediction"]
    cfg["subscores"] = dict(cfg["subscores"], params=VehicleParams.from_yaml("configs/vehicle.yaml"))
    return cfg


def summary(split: str, a: dict, secs: float) -> str:
    multi = a["n_driving"] >= 2
    pred_ok = (a["pred_gates"] > 0) & a["mask"]
    true_ok = (a["true_gates"] > 0) & a["mask"]
    disagree = (pred_ok != true_ok).any(axis=1)
    return (f"{split:10s} records {len(a['record_ids']):5d} | >=2 driving {int(multi.sum()):4d} | "
            f"mean cands {a['mask'].sum(1).mean():.2f} | pred/true gate disagree {int(disagree.sum()):4d} | "
            f"{secs:6.1f} s")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/rl.yaml")
    ap.add_argument("--split", nargs="+", default=SPLITS)
    ap.add_argument("--limit", type=int, help="first N records of each split (quick test)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--out", help="output dir (default: tables_dir in the config)")
    ap.add_argument("--dataset", help="dataset dir (default: dataset in the config), e.g. data/v1")
    args = ap.parse_args(argv)

    cfg = load_cfg(args.config)
    if args.dataset:
        cfg["dataset"] = args.dataset
    out_dir = args.out or cfg["tables_dir"]
    for split in args.split:
        t0 = time.time()
        a = tables.build_split(cfg["dataset"], split, cfg, limit=args.limit, workers=args.workers)
        path = os.path.join(out_dir, f"{split}.npz")
        tables.save(path, a)
        print(summary(split, a, time.time() - t0), "->", path, flush=True)


if __name__ == "__main__":
    main()
