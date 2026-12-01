"""Independent fast loop (20-50 Hz): re-check the next ~1 s of the active trajectory against the
latest grid and actors. Brake if it fails. Never waits on the VLM.

It uses the same collision checkers (and margins) as the planner and validator, on a short window
starting at the current time and at the car's ACTUAL pose (tracking error included).
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from ..common.types import EgoState, OccupancyGrid, PredictedActor, TrajectoryPoint
from ..common.vehicle import VehicleParams
from ..planning.hybrid_st_astar.collision import DynamicChecker, StaticChecker


class SafetyMonitor:
    def __init__(self, params: VehicleParams, horizon_s: float = 1.0, static_margin_m: float = 0.0,
                 dynamic_margin_m: float = 0.05, time_margin_s: float = 0.2):
        self.params = params
        self.horizon_s = horizon_s
        self.static_margin = static_margin_m      # smaller than the planner's: it's the last line,
        self.dynamic_margin = dynamic_margin_m    # not the planner (otherwise it brakes all the time)
        self.time_margin = time_margin_s
        self.last_reason: Optional[str] = None

    def check(self, ego: EgoState, active_trajectory: List[TrajectoryPoint], grid: OccupancyGrid,
              actors: List[PredictedActor]) -> bool:
        """True = safe to keep going. False = brake now (reason in self.last_reason)."""
        static = StaticChecker(grid, self.params, self.static_margin)
        dynamic = DynamicChecker(actors, self.params, self.dynamic_margin, self.time_margin)
        self.last_reason = None
        # 1. where the car actually is now
        if not static.is_free(ego.x, ego.y, ego.yaw):
            self.last_reason = "static_now"
            return False
        if not dynamic.is_free(ego.x, ego.y, ego.yaw, ego.t):
            self.last_reason = "actor_now"
            return False
        # 2. the next horizon_s of the plan, shifted to start at the car's actual position
        window = [p for p in active_trajectory if ego.t <= p.t <= ego.t + self.horizon_s]
        if window and abs(ego.v) > 0.05:
            dx, dy = ego.x - window[0].x, ego.y - window[0].y
            if math.hypot(dx, dy) > 0.5:          # way off the plan: don't trust the shift
                dx = dy = 0.0
            for p in window:
                if p.direction == 0 and p.v == 0:
                    continue                      # planned stop: standing still is the safe choice
                if not static.is_free(p.x + dx, p.y + dy, p.yaw):
                    self.last_reason = "static_ahead"
                    return False
                if not dynamic.is_free(p.x + dx, p.y + dy, p.yaw, p.t):
                    self.last_reason = "actor_ahead"
                    return False
        return True
