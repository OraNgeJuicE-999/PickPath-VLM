"""Step 3: precompute sub-score tables for every record of a split.

For each record, TWO tables (planning/subscores.subscore_table):
    pred  candidates vs PREDICTED actor futures (predict_all on the record's observed actors,
          exactly what the planner used at collection time)
          -> what the policy's weights act on (deployable information only)
    true  candidates vs the TRUE futures from privileged.jsonl
          -> only used to GRADE the pick (reward / cost); never an input to the policy

Saved as one compressed .npz per split (padded to N_MAX candidate slots, with a mask), plus the
per-record observation vector from rl/features.py, so the bandit env never touches the planner.

Arrays (R records, N_MAX candidate slots, 4 = WEIGHT_NAMES):
    record_ids  (R,)        str
    uids        (R, N_MAX)  str, "" in empty slots
    mask        (R, N_MAX)  bool, True where a candidate exists
    is_stop     (R, N_MAX)  bool
    n_driving   (R,)        int, valid driving options (for bandit.min_options)
    pred_gates, true_gates  (R, N_MAX)        0 in empty slots
    pred_scores, true_scores(R, N_MAX, 4)     0 in empty slots
    true_collides           (R, N_MAX) bool
    true_min_sep            (R, N_MAX)        inf if no actors / empty slot
    obs         (R, OBS_DIM) float32, features.observation(...)

cfg = the configs/rl.yaml dict PLUS two entries the caller adds (scripts/build_tables.py):
    cfg["subscores"]["params"] = VehicleParams          cfg["prediction"] = planner.yaml prediction:
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

import numpy as np

from ..common.types import CandidateKind
from ..data.records import (load_by_id, load_grid, predicted_from_dict, read_jsonl,
                            record_candidates, record_goal, record_observation)
from ..planning.hybrid_st_astar.prediction import predict_all
from ..planning.subscores import WEIGHT_NAMES, subscore_table
from . import features

N_MAX = 6          # 4 driving candidates + STOP + 1 spare (planner.yaml candidates.max_candidates = 4)
NW = len(WEIGHT_NAMES)


def split_ids(dataset: str, split: str) -> list:
    with open(os.path.join(dataset, "splits", f"{split}.txt")) as f:
        return [line.strip() for line in f if line.strip()]


def record_row(rec: dict, truth_dicts: list, grid, cfg: dict) -> dict:
    """Everything one record contributes: both tables, padded, plus its observation."""
    cands = record_candidates(rec)
    if len(cands) > N_MAX:
        raise ValueError(f"{rec['record_id']}: {len(cands)} candidates > N_MAX={N_MAX}")
    goal = record_goal(rec)
    obs = record_observation(rec, "", grid)
    p = cfg["prediction"]
    preds = predict_all(obs.actors, p["horizon_s"], p["dt_s"], p["uncertainty_growth_mps"])
    truth = [predicted_from_dict(d) for d in truth_dicts]
    tp = subscore_table(cands, preds, grid, goal, cfg["subscores"])
    tt = subscore_table(cands, truth, grid, goal, cfg["subscores"])
    n = len(cands)

    def pad(a, fill=0.0, dtype=float, tail=()):
        out = np.full((N_MAX,) + tail, fill, dtype=dtype)
        out[:n] = a
        return out

    return {
        "record_id": rec["record_id"],
        "uids": pad([c.uid for c in cands], "", "U32"),
        "mask": pad(True, False, bool),
        "is_stop": pad([c.kind == CandidateKind.STOP or c.uid == "stop" for c in cands], False, bool),
        "n_driving": features.n_driving(cands),
        "pred_gates": pad(tp.gates), "true_gates": pad(tt.gates),
        "pred_scores": pad(tp.scores, tail=(NW,)), "true_scores": pad(tt.scores, tail=(NW,)),
        "true_collides": pad(tt.collides, False, bool),
        "true_min_sep": pad(tt.min_sep, np.inf),
        "obs": features.observation_from(obs, cands, cfg),
    }


def _rows_for_scene(args):
    """Worker: all records of one scene (the grid is loaded once per scene)."""
    dataset, scene_hash, recs, truths, cfg = args
    grid = load_grid(dataset, scene_hash)
    return [record_row(r, t, grid, cfg) for r, t in zip(recs, truths)]


def build_split(dataset: str, split: str, cfg: dict, limit: Optional[int] = None,
                workers: int = 1) -> dict:
    """Return the arrays above for one split (records in split-file order)."""
    ids = split_ids(dataset, split)
    if limit:
        ids = ids[:limit]
    want = set(ids)
    recs = {r["record_id"]: r for r in read_jsonl(os.path.join(dataset, "records.jsonl"))
            if r["record_id"] in want}
    missing = want - recs.keys()
    if missing:
        raise ValueError(f"{split}: {len(missing)} ids not in records.jsonl, e.g. {sorted(missing)[:3]}")
    priv = load_by_id(os.path.join(dataset, "privileged.jsonl"))

    by_scene = {}
    for rid in ids:
        by_scene.setdefault(recs[rid]["scene_hash"], []).append(rid)
    jobs = [(dataset, h, [recs[i] for i in rids], [priv[i]["gt_actor_futures"] for i in rids], cfg)
            for h, rids in by_scene.items()]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(_rows_for_scene, jobs, chunksize=4))
    else:
        parts = [_rows_for_scene(j) for j in jobs]
    rows = {row["record_id"]: row for part in parts for row in part}
    rows = [rows[i] for i in ids]

    keys = [k for k in rows[0] if k != "record_id"]
    out = {"record_ids": np.array(ids, dtype="U64")}
    for k in keys:
        out[k] = np.stack([np.asarray(r[k]) for r in rows])
    out["n_driving"] = out["n_driving"].astype(np.int64)
    out["obs"] = out["obs"].astype(np.float32)
    return out


def save(path: str, arrays: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(path, **arrays)


def load(path: str) -> dict:
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


# Richer observation (planC 4.7 overfitting fix 5): the base observation + the PREDICTED sub-score
# table the weights act on: pred_gates (N_MAX), pred_scores (N_MAX x NW), mask (N_MAX).
OBS_DIM_PRED = features.OBS_DIM + N_MAX * (NW + 2)


def with_pred_table(t: dict) -> dict:
    """Copy of tables t whose 'obs' has the predicted table appended (no rebuild needed: the
    predicted table is already stored). Enabled by configs/rl.yaml bandit.obs_pred_table."""
    R = len(t["obs"])
    extra = np.concatenate([t["pred_gates"], t["pred_scores"].reshape(R, -1),
                            t["mask"].astype(float)], axis=1)
    out = dict(t)
    out["obs"] = np.concatenate([t["obs"], extra], axis=1).astype(np.float32)
    return out
