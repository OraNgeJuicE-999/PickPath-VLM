"""Lightweight 2D simulator for data collection without Isaac Sim.

Same job as sim/isaac_bridge.IsaacBridge: reset a scene, observe, move the ego, step time.
  - Actors follow their GROUND-TRUTH scripts (scene_generator.actor_gt_trajectory).
  - The ego follows the chosen candidate exactly (ideal tracking: the candidate's points ARE the
    motion). Control error is an M6 / Isaac topic.
  - observe() returns (Observation, privileged). Observation holds only what the car could know
    (past actor poses, the static map). privileged holds the TRUE actor futures, for the expert
    scorer only. Keep them apart.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from ..common.types import (ActorObservation, Candidate, EgoState, Goal, Observation,
                            PredictedActor)
from ..common.vehicle import VehicleParams, step as vehicle_step
from ..planning.hybrid_st_astar.collision import DynamicChecker
from .scene_generator import actor_footprint, actor_gt_trajectory, build_grid

ACTOR_DT = 0.1


class KinematicSim:
    def __init__(self, params: VehicleParams, episode_s: float = 30.0, history_s: float = 1.0,
                 future_s: float = 15.0):
        self.params = params
        self.episode_s = episode_s      # actor scripts are generated this long (+ future_s)
        self.history_s = history_s      # how much actor history the car "remembers"
        self.future_s = future_s        # how much true future the expert gets
        self.scene: Optional[dict] = None

    # ------------------------------------------------------------------ lifecycle
    def reset(self, scene_cfg: dict, seed: int = 0) -> None:
        self.scene = scene_cfg
        self.seed = seed
        self.grid = build_grid(scene_cfg)
        g = scene_cfg["goal"]
        self.goal = Goal(g["x"], g["y"], tol_xy=g["tol_xy"])
        s = scene_cfg["start"]
        self.t = 0.0
        self.ego = EgoState(s["x"], s["y"], s["yaw"], v=0.0, t=0.0)
        self.ego_history: List[EgoState] = [self.ego]
        horizon = self.episode_s + self.future_s
        self.actor_ids = [a["id"] for a in scene_cfg["actors"]]
        self.actor_kinds = [a["kind"] for a in scene_cfg["actors"]]
        self.footprints = [actor_footprint(a) for a in scene_cfg["actors"]]
        self.gt = [np.array(actor_gt_trajectory(a, horizon, ACTOR_DT)) for a in scene_cfg["actors"]]
        self.collided = False
        self.contacts_while_stopped = 0
        if hasattr(self, "_exact"):
            del self._exact

    # ------------------------------------------------------------------ sensing
    def _actor_poses_between(self, k: int, t0: float, t1: float) -> List[Tuple[float, float, float, float]]:
        tr = self.gt[k]
        sel = tr[(tr[:, 0] >= t0 - 1e-9) & (tr[:, 0] <= t1 + 1e-9)]
        return [tuple(float(v) for v in row) for row in sel]

    def observe(self) -> Tuple[Observation, dict]:
        """(Observation, privileged). privileged = {"gt_actor_futures": List[PredictedActor]}."""
        actors = [ActorObservation(aid, fp, self._actor_poses_between(k, self.t - self.history_s, self.t),
                                   kind=kind)
                  for k, (aid, fp, kind) in enumerate(zip(self.actor_ids, self.footprints, self.actor_kinds))]
        obs = Observation(t=self.t, ego=self.ego, goal=self.goal, grid=self.grid, actors=actors,
                          ego_history=list(self.ego_history[-20:]))
        futures = [PredictedActor(aid, fp, self._actor_poses_between(k, self.t, self.t + self.future_s),
                                  uncertainty_growth=0.0, t_now=self.t)
                   for k, (aid, fp) in enumerate(zip(self.actor_ids, self.footprints))]
        return obs, {"gt_actor_futures": futures}

    # ------------------------------------------------------------------ acting
    def execute(self, cand: Candidate, duration_s: float) -> None:
        """Move the ego along `cand` for duration_s (it holds the last pose if the path ends first),
        advance time, and check the REAL (ground-truth) actors for contact along the way."""
        pts = cand.points
        t_end = self.t + duration_s
        ts = np.array([p.t for p in pts])
        exact = DynamicChecker(self._gt_as_predictions(), self.params, margin_m=0.0, time_margin_s=0.0)
        t = self.t
        while t < t_end - 1e-9:
            t = min(t + ACTOR_DT, t_end)
            i = int(np.searchsorted(ts, t, side="right")) - 1
            i = min(max(i, 0), len(pts) - 1)
            if i + 1 < len(pts) and ts[i + 1] > ts[i]:                 # interpolate between points
                a, b = pts[i], pts[i + 1]
                f = (t - a.t) / (b.t - a.t)
                f = min(max(f, 0.0), 1.0)
                x, y = a.x + f * (b.x - a.x), a.y + f * (b.y - a.y)
                yaw = a.yaw + f * math.atan2(math.sin(b.yaw - a.yaw), math.cos(b.yaw - a.yaw))
                v = b.v
            else:
                p = pts[i]
                x, y, yaw, v = p.x, p.y, p.yaw, (p.v if t <= ts[-1] else 0.0)
            self.ego = EgoState(x, y, yaw, v=v, steer=0.0, t=t)
            self.ego_history.append(self.ego)
            if exact.min_separation(x, y, yaw, t) < 0:
                # Scripted actors don't react, so one can walk INTO a stopped ego. Only contact
                # while the ego moves counts as the ego's collision (ends the episode).
                if abs(v) > 0.05:
                    self.collided = True
                else:
                    self.contacts_while_stopped += 1
        self.t = t_end

    def apply_control(self, steer: float, speed: float, dt: float = 0.05) -> None:
        """Closed-loop mode: drive the kinematic bicycle model with a steering angle and a speed
        command for dt (common/vehicle.step clamps both to the car's limits), then check contact
        with the REAL actors. Use this OR execute(), not both, within one decision period."""
        if not hasattr(self, "_exact"):
            self._exact = DynamicChecker(self._gt_as_predictions(), self.params, margin_m=0.0, time_margin_s=0.0)
        self.ego = vehicle_step(self.ego, steer, speed, dt, self.params)
        self.t = self.ego.t
        self.ego_history.append(self.ego)
        if self._exact.min_separation(self.ego.x, self.ego.y, self.ego.yaw, self.t) < 0:
            if abs(self.ego.v) > 0.05:
                self.collided = True
            else:
                self.contacts_while_stopped += 1

    def _gt_as_predictions(self) -> List[PredictedActor]:
        return [PredictedActor(aid, fp, [tuple(r) for r in tr], 0.0, 0.0)
                for aid, fp, tr in zip(self.actor_ids, self.footprints, self.gt)]

    # ------------------------------------------------------------------ status
    def at_goal(self) -> bool:
        return math.hypot(self.ego.x - self.goal.x, self.ego.y - self.goal.y) <= self.goal.tol_xy

    def done(self) -> bool:
        return self.collided or self.at_goal() or self.t >= self.episode_s
