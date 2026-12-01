"""Evaluation metrics (measurement only: nothing here touches training or the loss).

Offline (one decision per record, compared with the expert label):
  exact          chose the expert's best_uid
  acceptable     chose any uid in acceptable_uids (near-tie aware: the headline number)
  invalid        output couldn't be parsed / mapped to a candidate (Decision.chosen_uid is None)
  effective_*    the same after the executor's fallback (invalid -> STOP), i.e. what would be driven
  collision_pick chose a candidate that collides with the TRUE future (label.collides)
  stop_rate      chose STOP
  latency        mean / p50 / p95 seconds
every number is reported for ALL records and separately for HARD and EASY (label.is_hard), because
a model can look good overall by only getting the easy majority right (lesson v1-v23).

Closed loop (M6): success, collision, timeout rates, path ratio, min clearance, validator rejections.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from ..common.types import Decision, ExpertLabel


def _rate(flags: List[bool]) -> Optional[float]:
    return float(np.mean(flags)) if flags else None


def _offline_block(pairs) -> dict:
    """pairs: list of (Decision, ExpertLabel, stop_uid)."""
    n = len(pairs)
    if n == 0:
        return {"n": 0}
    chosen = [d.chosen_uid for d, _, _ in pairs]
    effective = [c if c is not None else stop for c, (_, _, stop) in zip(chosen, pairs)]
    labs = [lab for _, lab, _ in pairs]
    lat = [d.latency_s for d, _, _ in pairs]
    return {
        "n": n,
        "exact": _rate([c == lab.best_uid for c, lab in zip(chosen, labs)]),
        "acceptable": _rate([c in (lab.acceptable_uids or [lab.best_uid]) for c, lab in zip(chosen, labs)]),
        "invalid": _rate([c is None for c in chosen]),
        "effective_exact": _rate([c == lab.best_uid for c, lab in zip(effective, labs)]),
        "effective_acceptable": _rate([c in (lab.acceptable_uids or [lab.best_uid]) for c, lab in zip(effective, labs)]),
        "collision_pick": _rate([bool(lab.collides.get(c, False)) for c, lab in zip(effective, labs)]),
        "stop_rate": _rate([c == stop for c, (_, _, stop) in zip(effective, pairs)]),
        "latency_mean_s": float(np.mean(lat)),
        "latency_p50_s": float(np.percentile(lat, 50)),
        "latency_p95_s": float(np.percentile(lat, 95)),
    }


def offline_metrics(decisions: List[Decision], labels: List[ExpertLabel],
                    stop_uids: Optional[List[str]] = None) -> Dict[str, dict]:
    """decisions[i] and labels[i] belong to the same record. stop_uids[i] = that record's STOP uid
    (default "stop"), used for the invalid -> STOP fallback. Returns {"all", "hard", "easy"}."""
    if len(decisions) != len(labels):
        raise ValueError(f"{len(decisions)} decisions but {len(labels)} labels")
    stop_uids = stop_uids or ["stop"] * len(decisions)
    pairs = list(zip(decisions, labels, stop_uids))
    return {"all": _offline_block(pairs),
            "hard": _offline_block([p for p in pairs if p[1].is_hard]),
            "easy": _offline_block([p for p in pairs if not p[1].is_hard])}


def closed_loop_metrics(episodes: List[dict]) -> dict:
    """episodes: one dict per run with keys
         outcome        'goal' | 'collision' | 'timeout'
         path_length_m  distance actually driven
         ref_length_m   length of a reference path (e.g. the planner's first plan from the start)
         min_clearance_m, validator_rejections (int), selector_timeouts (int)   (optional)
    """
    n = len(episodes)
    if n == 0:
        return {"n": 0}
    out = {"n": n}
    for o in ("goal", "collision", "timeout"):
        out[f"{o}_rate"] = _rate([e["outcome"] == o for e in episodes])
    ratios = [e["path_length_m"] / e["ref_length_m"] for e in episodes
              if e["outcome"] == "goal" and e.get("ref_length_m")]
    out["path_ratio_mean"] = float(np.mean(ratios)) if ratios else None   # successful runs only
    clear = [e["min_clearance_m"] for e in episodes if e.get("min_clearance_m") is not None]
    out["min_clearance_mean_m"] = float(np.mean(clear)) if clear else None
    out["validator_rejections_mean"] = float(np.mean([e.get("validator_rejections", 0) for e in episodes]))
    out["selector_timeouts_total"] = int(sum(e.get("selector_timeouts", 0) for e in episodes))
    return out


def format_offline(m: Dict[str, dict]) -> str:
    """Small text table: rows = metrics, columns = all / hard / easy."""
    keys = ["n", "acceptable", "exact", "invalid", "effective_acceptable", "collision_pick",
            "stop_rate", "latency_mean_s", "latency_p95_s"]
    lines = [f"{'':22s}{'all':>10s}{'hard':>10s}{'easy':>10s}"]
    for k in keys:
        row = f"{k:22s}"
        for part in ("all", "hard", "easy"):
            v = m[part].get(k)
            row += f"{'-':>10s}" if v is None else (f"{v:>10d}" if k == "n" else f"{v:>10.3f}")
        lines.append(row)
    return "\n".join(lines)
