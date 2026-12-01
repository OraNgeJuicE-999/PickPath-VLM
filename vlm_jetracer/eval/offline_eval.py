"""Evaluate any selector on a frozen split of a labelled dataset (M4 / M5 / M7).

    PYTHONPATH=. python3 -m vlm_jetracer.eval.offline_eval --selector planner --split test
    PYTHONPATH=. python3 -m vlm_jetracer.eval.offline_eval --selector vlm --split test --name zeroshot

Selectors (all get the same Observation + candidates, rule 1 in planC.md):
  planner    E0: the planner's own best path ("normal"; STOP if there is none)
  stop       always STOP (sanity floor)
  random     uniformly random candidate (sanity floor)
  geometric  E1: vlm/selector.GeometricSelector (needs planning/scorer.geometric_score)
  vlm        E2-E4: vlm/selector.VLMSelector with the backbone from configs/vlm.yaml

Needs <out>/splits/<split>.txt (split.py) and <out>/labels.jsonl (label.py).
Writes results/eval/<name>_<split>.jsonl (one Decision per record) and <name>_<split>_metrics.json.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict
from typing import List, Optional

import yaml

from ..common.types import Candidate, CandidateKind, Decision, Observation
from ..data.records import (label_from_dict, load_by_id, load_grid, record_candidates,
                            record_observation)
from .metrics import format_offline, offline_metrics


# --------------------------------------------------------------------------- simple selectors

class PlannerSelector:
    """E0: the planner's own cheapest path (the generator always puts it first, uid 'normal')."""
    name = "planner"

    def select(self, obs: Observation, candidates: List[Candidate]) -> Decision:
        driving = [c for c in candidates if c.kind != CandidateKind.STOP and c.valid]
        pick = driving[0] if driving else next(c for c in candidates if c.kind == CandidateKind.STOP)
        return Decision(pick.uid, parsed_ok=True, selector=self.name)


class StopSelector:
    name = "stop"

    def select(self, obs, candidates):
        return Decision(next(c.uid for c in candidates if c.kind == CandidateKind.STOP), parsed_ok=True,
                        selector=self.name)


class RandomSelector:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def select(self, obs, candidates):
        return Decision(self.rng.choice(candidates).uid, parsed_ok=True, selector=self.name)


def make_selector(kind: str, seed: int = 0):
    if kind == "planner":
        return PlannerSelector()
    if kind == "stop":
        return StopSelector()
    if kind == "random":
        return RandomSelector(seed)
    if kind == "geometric":
        from ..vlm.selector import GeometricSelector
        return GeometricSelector()
    if kind == "vlm":
        from ..vlm.backbone.qwen_vl import QwenVLBackbone
        from ..vlm.backbone.base import BackboneConfig
        from ..vlm.selector import VLMSelector
        with open("configs/vlm.yaml") as f:
            vcfg = yaml.safe_load(f)
        backbone = QwenVLBackbone(BackboneConfig(**vcfg["backbone"]))
        backbone.load()
        return VLMSelector(backbone, vcfg, seed=seed)
    raise ValueError(f"unknown selector {kind!r}")


# --------------------------------------------------------------------------- evaluation loop

def evaluate(selector, out: str, split: str, limit: Optional[int] = None, progress: bool = True):
    """Run `selector` on every labelled record of `split`. Returns (rows, metrics)."""
    split_path = os.path.join(out, "splits", f"{split}.txt")
    if not os.path.exists(split_path):
        raise SystemExit(f"offline_eval: {split_path} missing (run data.split first)")
    ids = [line.strip() for line in open(split_path) if line.strip()]
    records = load_by_id(os.path.join(out, "records.jsonl"))
    labels = load_by_id(os.path.join(out, "labels.jsonl"))
    if not labels:
        raise SystemExit(f"offline_eval: {out}/labels.jsonl missing (run data.label first)")
    ids = [i for i in ids if i in labels][:limit]

    grids, rows, decisions, labs, stops = {}, [], [], [], []
    t_start = time.perf_counter()
    for k, rid in enumerate(ids):
        rec = records[rid]
        h = rec["scene_hash"]
        if h not in grids:
            grids[h] = load_grid(out, h)
        obs = record_observation(rec, out, grids[h])
        cands = record_candidates(rec)
        t0 = time.perf_counter()
        try:
            d = selector.select(obs, cands)
        except Exception as e:                       # a crashing selector counts as invalid, not a crash
            d = Decision(None, parsed_ok=False, raw_text=f"EXCEPTION: {e!r}")
        if not d.latency_s:
            d.latency_s = time.perf_counter() - t0
        if d.chosen_uid is not None and d.chosen_uid not in {c.uid for c in cands}:
            d.chosen_uid = None                      # unknown uid = invalid
        lab = label_from_dict(labels[rid]["label"])
        stop_uid = next(c.uid for c in cands if c.kind == CandidateKind.STOP)
        decisions.append(d)
        labs.append(lab)
        stops.append(stop_uid)
        rows.append({"record_id": rid, "decision": asdict(d), "best_uid": lab.best_uid,
                     "acceptable_uids": lab.acceptable_uids, "is_hard": lab.is_hard})
        if progress and (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(ids)}  ({time.perf_counter() - t_start:.0f} s)", flush=True)
    return rows, offline_metrics(decisions, labs, stops)


def main(argv: Optional[list] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selector", required=True, choices=["planner", "stop", "random", "geometric", "vlm"])
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "final_test"])
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--out", help="dataset dir (default: out_dir in the config)")
    ap.add_argument("--name", help="run name for the result files (default: the selector)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results", default="results/eval")
    args = ap.parse_args(argv)
    if args.split == "final_test":
        print("WARNING: final_test is the frozen split. Report it once, never tune on it.")

    with open(args.config) as f:
        out = args.out or yaml.safe_load(f)["out_dir"]
    rows, m = evaluate(make_selector(args.selector, args.seed), out, args.split, args.limit)
    name = args.name or args.selector
    os.makedirs(args.results, exist_ok=True)
    base = os.path.join(args.results, f"{name}_{args.split}")
    with open(base + ".jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(base + "_metrics.json", "w") as f:
        json.dump({"selector": args.selector, "split": args.split, "dataset": out, **m}, f, indent=1)
    print(f"{name} on {args.split} ({out}):")
    print(format_offline(m))
    print(f"-> {base}.jsonl, {base}_metrics.json")


if __name__ == "__main__":
    main()
