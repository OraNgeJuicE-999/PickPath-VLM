"""Filter precomputed sub-score tables (rl/tables.py format) to static-only or dynamic-only scenes.

    conda activate pickpath
    python scripts/filter_tables.py --src data/v1/tables --dst data/v1/tables_static --which static

static  = the record's scene has NO actors (scene json "actors" empty; in data/v1 this is exactly
          level 0, boxes only)
dynamic = the scene has >= 1 actor (levels 1-3)

The scene of each record comes from records.jsonl (record_id -> scene_hash), the actor list from
<dataset>/scenes/<scene_hash>.json. Every array of the npz is row-filtered, nothing else changes, so
the output loads with rl/tables.load like the original. final_test is never read or written.
Prints records and "multi" records (>= bandit.min_options options, STOP counted) per split.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlm_jetracer.rl import baselines, tables  # noqa: E402


def scene_has_actors(dataset: str) -> dict:
    """record_id -> True if the record's scene has actors."""
    cache, out = {}, {}
    with open(os.path.join(dataset, "records.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            h = r["scene_hash"]
            if h not in cache:
                s = json.load(open(os.path.join(dataset, "scenes", f"{h}.json")))
                cache[h] = len(s.get("actors") or []) > 0
            out[r["record_id"]] = cache[h]
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default="data/v1/tables")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--which", choices=["static", "dynamic"], required=True)
    ap.add_argument("--dataset", help="dataset dir with records.jsonl + scenes/ (default: parent of --src)")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--min_options", type=int, default=2)
    args = ap.parse_args(argv)
    if "final_test" in args.splits:
        raise SystemExit("final_test is never touched")

    dataset = args.dataset or os.path.dirname(os.path.normpath(args.src))
    has_actors = scene_has_actors(dataset)
    for split in args.splits:
        t = tables.load(os.path.join(args.src, f"{split}.npz"))
        dyn = np.array([has_actors[str(i)] for i in t["record_ids"]])
        keep = dyn if args.which == "dynamic" else ~dyn
        R = len(t["record_ids"])
        out = {k: (v[keep] if v.ndim >= 1 and len(v) == R else v) for k, v in t.items()}
        path = os.path.join(args.dst, f"{split}.npz")
        tables.save(path, out)
        n_multi = len(baselines.option_rows(out, args.min_options))
        print(f"{split}: {int(keep.sum())} / {R} records ({args.which}), multi {n_multi} -> {path}")


if __name__ == "__main__":
    main()
