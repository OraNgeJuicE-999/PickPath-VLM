"""Pure pursuit steering + timed speed control following a candidate trajectory.

Steering: the same curvature formula as jetracer_nav's pure_pursuit_steer (vlm_motor_controller.py /
dwa_controller.py): goal point in the car frame at distance L, curvature = 2*y / L^2,
steer = atan(wheelbase * curvature), clamped to max_steer.

Speed: the trajectory is TIMED (a YIELD candidate contains WAIT points with v = 0), so the
reference speed is the trajectory's speed at the current time, plus a small correction for being
behind / ahead of schedule, limited by max accel / decel. Reverse segments drive backwards.
"""
from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from ..common.types import EgoState, TrajectoryPoint
from ..common.vehicle import VehicleParams


class PathTracker:
    def __init__(self, params: VehicleParams, lookahead_m: float = 0.4, k_schedule: float = 0.5,
                 dt: float = 0.05):
        self.params = params
        self.lookahead_m = lookahead_m      # pure pursuit look-ahead distance (rear axle -> goal point)
        self.k_schedule = k_schedule        # 1/s: speed correction per metre behind schedule
        self.dt = dt                        # control period, for the accel limit
        self._last_v = 0.0
        self._traj, self._i = None, 0

    def reset(self, v: float = 0.0) -> None:
        self._last_v = v
        self._traj, self._i = None, 0

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _ref_at(traj: List[TrajectoryPoint], t: float) -> Tuple[float, float, float, int]:
        """Reference (x, y, v, direction) on the trajectory at time t (holds the ends)."""
        ts = np.array([p.t for p in traj])
        if t <= ts[0]:
            p = traj[0]
            return p.x, p.y, (traj[1].v if len(traj) > 1 else p.v), (traj[1].direction if len(traj) > 1 else p.direction)
        if t >= ts[-1]:
            p = traj[-1]
            return p.x, p.y, 0.0, 0
        i = int(np.searchsorted(ts, t, side="right")) - 1
        a, b = traj[i], traj[i + 1]
        f = (t - a.t) / max(b.t - a.t, 1e-9)
        return a.x + f * (b.x - a.x), a.y + f * (b.y - a.y), b.v, b.direction

    def _goal_point(self, ego: EgoState, traj: List[TrajectoryPoint]) -> Tuple[float, float]:
        """First trajectory point at least lookahead_m from the ego, searching forward from the
        point nearest to the EGO. The search only moves forward along the path (self._i), so
        loops and U-turns where the path passes near itself don't make it jump."""
        if traj is not self._traj:                           # a new trajectory: start from its beginning
            self._traj, self._i = traj, 0                    # keep a reference: id() of a freed list can be reused
        self._i = min(self._i, len(traj) - 1)                # never index past the end
        pts = np.array([[p.x, p.y] for p in traj])
        win = pts[self._i: self._i + 60]
        self._i += int(np.argmin(np.hypot(win[:, 0] - ego.x, win[:, 1] - ego.y)))
        for p in pts[self._i:]:
            if math.hypot(p[0] - ego.x, p[1] - ego.y) >= self.lookahead_m:
                return float(p[0]), float(p[1])
        return float(pts[-1][0]), float(pts[-1][1])

    # ------------------------------------------------------------------ main
    def command(self, ego: EgoState, trajectory: List[TrajectoryPoint]) -> Tuple[float, float]:
        """Return (steer [rad, + = left], speed command [m/s, signed])."""
        if not trajectory:
            self._last_v = 0.0
            return 0.0, 0.0
        rx, ry, v_ref, direction = self._ref_at(trajectory, ego.t)

        # Schedule correction: project the ego->reference vector on the heading.
        c, s = math.cos(ego.yaw), math.sin(ego.yaw)
        along = (rx - ego.x) * c + (ry - ego.y) * s          # > 0: reference is ahead of us
        v = v_ref + (self.k_schedule * along if direction != 0 else 0.0)
        if direction == 0:                                   # WAIT / end of path: hold still
            v = 0.0
        v = max(-self.params.max_reverse_speed_mps, min(self.params.max_speed_mps, v))
        if direction > 0:
            v = max(v, 0.0)
        elif direction < 0:
            v = min(v, 0.0)
        # Accel / decel limits.
        dv_up, dv_down = self.params.max_accel_mps2 * self.dt, self.params.max_decel_mps2 * self.dt
        v = min(max(v, self._last_v - dv_down), self._last_v + dv_up)
        self._last_v = v

        # Pure pursuit steering (goal point in the car frame; mirrored when reversing).
        gx, gy = self._goal_point(ego, trajectory)
        lx = (gx - ego.x) * c + (gy - ego.y) * s
        ly = -(gx - ego.x) * s + (gy - ego.y) * c
        if v < 0:
            lx = -lx
        L = math.hypot(lx, ly)
        if L < 1e-3:
            return 0.0, v
        steer = math.atan(self.params.wheelbase_m * 2.0 * ly / (L ** 2))
        steer = max(-self.params.max_steer_rad, min(self.params.max_steer_rad, steer))
        return steer, v
