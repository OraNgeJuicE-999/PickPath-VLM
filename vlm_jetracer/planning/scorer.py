"""Candidate scoring, in two modes:

  expert_label(...)  -> uses PRIVILEGED ground-truth actor futures. Dataset labels + eval only.
  geometric_score(.) -> uses only predictions. This is baseline E1.

Keep the two separate so privileged info can't leak into E1 or into the prompt.
Lessons from jetracer_nav: apply a near-tie margin -> acceptable_ids, and score far enough
ahead that late collisions count (the horizon bug).
"""
from __future__ import annotations

import math
from typing import List

from ..common.types import Candidate, CandidateKind, ExpertLabel, TrajectoryPoint
from .hybrid_st_astar.collision import DynamicChecker


def _extend_to(points: List[TrajectoryPoint], T: float, dt: float = 0.1) -> List[TrajectoryPoint]:
    """Copy of points, with the car parked at its last pose (v = 0) every dt until time T."""
    out = list(points)
    last = points[-1]
    t = last.t + dt
    while t <= T + 1e-9:
        out.append(TrajectoryPoint(last.x, last.y, last.yaw, v=0.0, t=t, direction=0))
        t += dt
    return out



def _check_actors(points: List[TrajectoryPoint], checker: DynamicChecker, moving_v: float = 0.05):
    """(collides, min_sep) of one trajectory vs the actors in `checker`.
    collides counts only overlaps while the ego is moving."""
    collides, min_sep = False, float("inf")
    for p in points:
        s = checker.min_separation(p.x, p.y, p.yaw, p.t)
        min_sep = min(min_sep, s)
        if s <= 0 and abs(p.v) > moving_v:
            collides = True
    return collides, min_sep


def _cost(points: List[TrajectoryPoint], collides: bool, min_sep: float, goal, cfg: dict) -> float:
    """Lower is better. points = the ORIGINAL (not stretched) trajectory."""
    cost = 0.0
    if collides:
        cost += cfg.get("w_collision", 1000.0)
    safe = cfg.get("safe_sep_m", 0.5)
    if min_sep < safe:
        cost += cfg.get("w_close", 10.0) * (safe - min_sep)
    cost += cfg.get("w_time", 1.0) * (points[-1].t - points[0].t)          # duration in seconds
    last = points[-1]
    cost += cfg.get("w_progress", 3.0) * math.hypot(goal.x - last.x, goal.y - last.y)   # metres left to the goal
    return cost


def _score_all(candidates: List[Candidate], actors, grid, goal, cfg: dict) -> dict:
    """{uid: {"cost", "collides", "min_sep"}} for every candidate vs `actors`.
    The ONE core used by both expert_label (true futures) and geometric_score (predictions)."""
    T = max(c.points[-1].t for c in candidates) + cfg.get("extra_horizon_s", 0.0)   # common horizon
    checker = DynamicChecker(actors, cfg["params"], 0.0, 0.0)
    out = {}
    for c in candidates:
        collides, min_sep = _check_actors(_extend_to(c.points, T), checker)
        out[c.uid] = {"cost": _cost(c.points, collides, min_sep, goal, cfg),
                      "collides": collides, "min_sep": min_sep}
    return out


def expert_label(candidates: List[Candidate], gt_actor_futures, grid, goal, cfg) -> ExpertLabel:
    """Label one decision with the TRUE actor futures (privileged: dataset labels + eval only).

    best_uid        lowest cost
    acceptable_uids every non-colliding candidate within `margin` of the best (near-ties), best first
    scores          uid -> -cost (higher = better, same convention as geometric_score)
    is_hard         a driving candidate truly collides, or the best isn't the planner's own path
    """
    r = _score_all(candidates, gt_actor_futures, grid, goal, cfg)
    margin = cfg.get("margin", 1.0)
    order = sorted(candidates, key=lambda c: r[c.uid]["cost"])      # stable: ties keep generator order
    best = order[0]
    best_cost = r[best.uid]["cost"]
    acceptable = [c.uid for c in order
                  if c.uid == best.uid or (r[c.uid]["cost"] <= best_cost + margin and not r[c.uid]["collides"])]
    driving = [c for c in candidates if c.kind != CandidateKind.STOP]
    planner_uid = driving[0].uid if driving else None
    is_hard = any(r[c.uid]["collides"] for c in driving) or best.uid != planner_uid
    return ExpertLabel(best_uid=best.uid,
                       acceptable_uids=acceptable,
                       scores={u: -d["cost"] for u, d in r.items()},
                       collides={u: d["collides"] for u, d in r.items()},
                       min_gt_separation={u: d["min_sep"] for u, d in r.items()},
                       is_hard=is_hard,
                       margin=margin)


def geometric_score(candidates: List[Candidate], predicted_actors, grid, goal, cfg) -> dict:
    """Baseline E1: the same cost with PREDICTED futures only. Returns {uid: -cost} (higher = better)."""
    r = _score_all(candidates, predicted_actors, grid, goal, cfg)
    return {u: -d["cost"] for u, d in r.items()}
