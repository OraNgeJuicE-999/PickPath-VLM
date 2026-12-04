"""Step 2 (scorer v2): NAVSIM / PDM-style sub-scores for every candidate. TEMPLATE.

Score of one candidate (docs/planC.md 4.7, NAVSIM Eq. 1 adapted):

    S = nc * feasible * (w_ep*ep + w_ttc*ttc + w_clear*clear + w_comfort*comfort) / sum(w)

    gates (multiplicative, NEVER weighted):
      nc        1, or 0 if the ego overlaps an actor while moving and is not hit from behind,
                or `static_hit_gate` (0.5) for a static hit
      feasible  1 if candidate.valid else 0 (STOP is always kept, so it may be 0 here)
    weighted scores, each in [0, 1], ALWAYS in this order (WEIGHT_NAMES):
      ep        progress toward the goal at the fixed horizon t0 + ep_horizon_s (position on the
                STRETCHED path), divided by the best progress among gated candidates; if that best
                is below ep_min_m, every candidate gets 1 (NAVSIM code behaviour)
      ttc       NAVSIM style, binary: at each point, push the ego ttc_lookahead_s ahead at constant
                speed and heading; 0 if that hits an actor; points slower than ttc_stopped_v skipped
      clear     clip(min_sep / clear_safe_m, 0, 1)  (min_sep from scorer._check_actors)
      comfort   binary: 1 if every point has v^2*curvature <= comfort_max_lat_acc and
                |yaw rate| <= comfort_max_yaw_rate

The weights are NOT used here: this module only builds the table. That is what makes the RL fast
(step 3 precomputes tables once; a weight change is then just a dot product).

Reuse from scorer.py: _extend_to (common horizon), _check_actors (moving-only overlap, min_sep).
Config: configs/rl.yaml `subscores:` (pass that dict as cfg, plus "params": VehicleParams).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import math
from .hybrid_st_astar.collision import DynamicChecker
from .scorer import _check_actors, _extend_to
from ..common.types import Candidate
from ..common.vehicle import wrap_angle

WEIGHT_NAMES = ("ep", "ttc", "clear", "comfort")


@dataclass
class SubscoreTable:
    """Sub-scores of all candidates of ONE decision, against ONE set of actor futures."""
    uids: List[str]          # candidate uids, same order as the rows below
    gates: np.ndarray        # (N,)   nc * feasible
    scores: np.ndarray       # (N, 4) columns = WEIGHT_NAMES
    collides: np.ndarray     # (N,)   bool, moving overlap (for the RL cost)
    min_sep: np.ndarray      # (N,)   metres (inf if no actors)


def nc_gate(collides: bool, cfg: dict) -> float:
    """TODO: 1.0 if not collides else 0.0 (static hits: cfg['static_hit_gate'], later)."""
    return 1.0 if not collides else 0.0


def progress_scores(candidates: List[Candidate], gates: np.ndarray, goal, t0: float, cfg: dict) -> np.ndarray:
    """(N,) ep scores.
    TODO:
      1. for each candidate: stretched = _extend_to(points, t0 + ep_horizon_s); take the pose at
         time t0 + ep_horizon_s (np.interp on t, or the last point <= that time)
      2. progress = dist(start, goal) - dist(that pose, goal), clipped at 0
      3. best = max(progress * gates); if best < ep_min_m: return all ones
      4. return clip(progress / best, 0, 1)
    """
    t_h = t0 + cfg["ep_horizon_s"]
    progress = []
    for c in candidates:
        pts = _extend_to(c.points, t_h)
        ts = [p.t for p in pts]
        x = np.interp(t_h, ts, [p.x for p in pts])
        y = np.interp(t_h, ts, [p.y for p in pts])
        d_start = math.hypot(goal.x - pts[0].x, goal.y - pts[0].y)
        d_now = math.hypot(goal.x - x, goal.y - y)
        progress.append(max(0.0, d_start - d_now))

    progress = np.array(progress)
    best = np.max(progress * gates)
    if best < cfg["ep_min_m"]:
        return np.ones(len(candidates))
    return np.clip(progress/best, 0, 1)


def ttc_score(points, checker, cfg: dict) -> float:
    """1.0 or 0.0 for one (stretched) trajectory.
    TODO: for each point with |v| >= ttc_stopped_v, for dt in (0.0, 0.3, 0.6, 0.9) * (lookahead/1.0):
          project x + v*dt*cos(yaw), y + v*dt*sin(yaw); if checker.min_separation(x', y', yaw, t + dt) <= 0:
          return 0.0. Return 1.0 otherwise.
    """
    look = cfg["ttc_lookahead_s"]
    for p in points:
        if abs(p.v) < cfg["ttc_stopped_v"]:
            continue
        for f in (0.0, 0.3, 0.6, 0.9):
            dt = f * look
            fx = p.x + p.v * dt * math.cos(p.yaw)
            fy = p.y + p.v * dt * math.sin(p.yaw)
            if checker.min_separation(fx, fy, p.yaw, p.t + dt) <= 0:
                return 0.0
    return 1.0

def clearance_score(min_sep: float, cfg: dict) -> float:
    """TODO: clip(min_sep / clear_safe_m, 0, 1); inf -> 1.0."""
    if math.isinf(min_sep):
        return 1.0
    return float(np.clip(min_sep/cfg["clear_safe_m"], 0, 1))


def comfort_score(points, cfg: dict) -> float:
    """TODO: curvature = |dyaw| / ds between neighbours (skip ds ~ 0), yaw rate = dyaw / dt;
    return 1.0 if all v^2*curvature <= comfort_max_lat_acc and |yaw rate| <= comfort_max_yaw_rate else 0.0."""
    for a, b in zip(points, points[1:]):
        dt = b.t - a.t
        if dt <= 1e-9:
            continue
        dyaw = wrap_angle(b.yaw - a.yaw)
        if abs(dyaw / dt) > cfg["comfort_max_yaw_rate"]:
            return 0.0  # Not comfortable if turn too much
        
        ds = math.hypot(b.x - a.x, b.y - a.y)
        if ds < 1e-6:
            continue
        if b.v ** 2 * abs(dyaw) / ds > cfg["comfort_max_lat_acc"]: # Calculate the push
            return 0.0 # Not comfortable if accelerate too much
        
    return 1.0


def subscore_table(candidates: List[Candidate], actors, grid, goal, cfg: dict) -> SubscoreTable:
    """Build the table for one decision: one row per candidate, against ONE set of actor futures
    (predicted -> what the policy sees; true -> what grades its pick). Weights are not used here.

    1. every candidate is stretched to the common end T (parked at its last pose), as in scorer v1
    2. per candidate: collides / min_sep (moving overlap), gate = nc * valid, ttc, clear, comfort
       (comfort on the ORIGINAL points: the parked tail adds nothing)
    3. ep last, for all candidates together: it divides by the best GATED progress
    """
    if not candidates:
        raise ValueError("subscore_table needs at least one candidate")
    T = max(c.points[-1].t for c in candidates)
    t0 = candidates[0].points[0].t
    checker = DynamicChecker(actors, cfg["params"], 0.0, 0.0)

    n = len(candidates)
    gates = np.zeros(n)
    scores = np.zeros((n, len(WEIGHT_NAMES)))
    collides = np.zeros(n, dtype=bool)
    min_sep = np.full(n, math.inf)
    for i, c in enumerate(candidates):
        stretched = _extend_to(c.points, T)
        hit, sep = _check_actors(stretched, checker)        # moving-only overlap, as in scorer v1
        collides[i], min_sep[i] = hit, sep
        gates[i] = nc_gate(hit, cfg) * (1.0 if c.valid else 0.0)
        scores[i, 1] = ttc_score(stretched, checker, cfg)
        scores[i, 2] = clearance_score(sep, cfg)
        scores[i, 3] = comfort_score(c.points, cfg)
    scores[:, 0] = progress_scores(candidates, gates, goal, t0, cfg)

    return SubscoreTable(uids=[c.uid for c in candidates], gates=gates, scores=scores,
                         collides=collides, min_sep=min_sep)


def pdm_scores(table: SubscoreTable, weights) -> np.ndarray:
    """(N,) final scores S for given weights (len 4, order WEIGHT_NAMES). Higher = better.
    TODO: w = np.asarray(weights); return table.gates * (table.scores @ w) / w.sum()
    """
    w = np.array(weights, dtype=float)
    weighted = table.scores @ w
    return table.gates * weighted / w.sum()

