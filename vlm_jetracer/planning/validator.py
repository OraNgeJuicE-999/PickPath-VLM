"""One validator used everywhere: after generation, after VLM selection, and before each execution step.

Checks, in this order (the FIRST failure is recorded in Candidate.reject_reason):
  discontinuity    time must increase; no position jump bigger than max speed allows
  dynamics         |speed| within the car's forward / reverse limits
  curvature        no bend sharper than 1 / min turning radius
  static_collision car footprint hits a wall (StaticChecker, with its margin)
  actor_collision  car footprint hits a predicted actor at the same time (DynamicChecker, with margins)
  clearance        closer than cfg.min_clearance_m to a wall or actor (0 = off: the checkers'
                   margins already enforce a minimum)
  no_progress      ends no closer to the goal than cfg.min_progress_m (skipped for STOP / no goal)

It never changes the input: it returns a COPY with valid / reject_reason / metrics filled in.
Metrics are filled for every candidate (valid or not), for the scorer, logs and the ablation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import List, Optional

import yaml

from ..common.types import Candidate, CandidateKind
from ..common.vehicle import VehicleParams, min_turning_radius, wrap_angle


@dataclass
class ValidatorConfig:
    curvature_tol: float = 1.05     # allowed bend = 1/R_min x this (the arc discretisation adds a little)
    jump_tol_m: float = 0.02        # extra position step allowed on top of max_speed x dt
    speed_tol: float = 1.01         # allowed speed = limit x this
    min_clearance_m: float = 0.0    # extra required gap to walls / actors (0 = rely on checker margins)
    min_progress_m: float = 0.05    # driving candidates must end at least this much closer to the goal

    @classmethod
    def from_yaml(cls, path: str) -> "ValidatorConfig":
        """Reads the optional `validator:` section of planner.yaml; missing keys keep the defaults."""
        with open(path) as f:
            raw = (yaml.safe_load(f) or {}).get("validator") or {}
        return cls(**{k: float(v) for k, v in raw.items()})


def compute_metrics(c: Candidate, static_checker, dynamic_checker, goal=None) -> dict:
    """Numbers describing a candidate (suggested keys from common/types.py)."""
    pts = c.points
    steps = list(zip(pts, pts[1:]))
    length = sum(math.hypot(b.x - a.x, b.y - a.y) for a, b in steps)
    curv = [abs(wrap_angle(b.yaw - a.yaw)) / d
            for a, b in steps if (d := math.hypot(b.x - a.x, b.y - a.y)) > 1e-6]
    m = {
        "length_m": length,
        "duration_s": pts[-1].t - pts[0].t,
        "max_curvature": max(curv, default=0.0),
        # time spent in WAIT moves (direction 0). STOP's final stopped point is braking, not waiting.
        "wait_time_s": 0.0 if c.kind == CandidateKind.STOP else
                       sum(b.t - a.t for a, b in steps if b.direction == 0),
        "min_static_clearance_m": min(static_checker.clearance(p.x, p.y, p.yaw) for p in pts),
        "min_actor_separation_m": min(dynamic_checker.min_separation(p.x, p.y, p.yaw, p.t) for p in pts),
    }
    if goal is not None:
        m["goal_progress_m"] = (math.hypot(goal.x - pts[0].x, goal.y - pts[0].y)
                                - math.hypot(goal.x - pts[-1].x, goal.y - pts[-1].y))
    return m


def _first_failure(c: Candidate, m: dict, static_checker, dynamic_checker, params: VehicleParams,
                   cfg: ValidatorConfig, goal) -> Optional[str]:
    pts = c.points
    # discontinuity: time goes forward, and no step longer than the car could drive in that time
    for a, b in zip(pts, pts[1:]):
        dt = b.t - a.t
        if dt <= 0:
            return "discontinuity"
        if math.hypot(b.x - a.x, b.y - a.y) > params.max_speed_mps * dt + cfg.jump_tol_m:
            return "discontinuity"
    # dynamics: speed limits. Acceleration is NOT checked: the planner's motion model changes speed
    # instantly (0 -> 0.8 m/s, or a WAIT), so a strict accel check would reject every planned path.
    for p in pts:
        limit = params.max_speed_mps if p.v >= 0 else params.max_reverse_speed_mps
        if abs(p.v) > limit * cfg.speed_tol:
            return "dynamics"
    # curvature
    if m["max_curvature"] > cfg.curvature_tol / min_turning_radius(params):
        return "curvature"
    # collisions (the checkers include their own safety margins)
    if not all(static_checker.is_free(p.x, p.y, p.yaw) for p in pts):
        return "static_collision"
    if not all(dynamic_checker.is_free(p.x, p.y, p.yaw, p.t) for p in pts):
        return "actor_collision"
    # extra clearance requirement (off by default)
    if min(m["min_static_clearance_m"], m["min_actor_separation_m"]) < cfg.min_clearance_m:
        return "clearance"
    # progress: a driving option that doesn't get closer to the goal is not an option
    if goal is not None and c.kind != CandidateKind.STOP and m["goal_progress_m"] < cfg.min_progress_m:
        return "no_progress"
    return None


def validate(candidate: Candidate, static_checker, dynamic_checker, params: VehicleParams,
             cfg: Optional[ValidatorConfig] = None, goal=None) -> Candidate:
    """Check one candidate. Returns a copy with valid, reject_reason and metrics set.

    static_checker / dynamic_checker must be built on the REAL map and the CURRENT predictions
    (never on a grid with fake walls). goal is optional; without it the progress check is skipped.
    """
    cfg = cfg or ValidatorConfig()
    if not candidate.points:
        return replace(candidate, valid=False, reject_reason="discontinuity", metrics={})
    m = compute_metrics(candidate, static_checker, dynamic_checker, goal)
    reason = _first_failure(candidate, m, static_checker, dynamic_checker, params, cfg, goal)
    return replace(candidate, valid=reason is None, reject_reason=reason,
                   metrics={**candidate.metrics, **m})


def validate_all(candidates: List[Candidate], *args, **kwargs) -> List[Candidate]:
    """validate() every candidate (same arguments). Keeps rejected ones, flagged, for logging."""
    return [validate(c, *args, **kwargs) for c in candidates]
