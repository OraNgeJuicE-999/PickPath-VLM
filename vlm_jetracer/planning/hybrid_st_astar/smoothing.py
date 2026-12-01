"""Optional post-processing of a planned path. Not wired into the planner by default.

smooth():                 pull each point toward the midpoint of its neighbours (classic
                          gradient smoothing with a "stay near the original" term), keeping the
                          end points and the TIMING. If the result hits a wall, an actor, or bends
                          sharper than kappa_max, the ORIGINAL path is returned unchanged.
assign_speed_profile():   new v and t along the geometry: accelerate from the current speed,
                          slow down for curves (lateral accel limit), and come to a STOP at the end
                          (planner paths otherwise end at full speed and the car overshoots).
                          For paths without WAIT points; WAITs are a timing decision the profile
                          would erase, so such paths are returned unchanged.
"""
from __future__ import annotations

import math
from typing import List

import numpy as np

from ...common.types import TrajectoryPoint
from ...common.vehicle import wrap_angle


def _curvatures(xy: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    d = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    dyaw = np.abs([wrap_angle(b - a) for a, b in zip(yaw[:-1], yaw[1:])])
    return np.where(d > 1e-6, dyaw / np.maximum(d, 1e-9), 0.0)


def _headings(xy: np.ndarray, first_yaw: float, last_yaw: float) -> np.ndarray:
    yaw = np.empty(len(xy))
    yaw[0], yaw[-1] = first_yaw, last_yaw
    for i in range(1, len(xy) - 1):
        yaw[i] = math.atan2(xy[i + 1, 1] - xy[i - 1, 1], xy[i + 1, 0] - xy[i - 1, 0])
    return yaw


def smooth(points: List[TrajectoryPoint], static_checker, dynamic_checker, kappa_max: float,
           w_data: float = 0.2, w_smooth: float = 0.3, iterations: int = 100) -> List[TrajectoryPoint]:
    """Smoothed copy of `points` (same length, same times), or the original if anything fails."""
    moving = [p for p in points if p.direction != 0]
    if len(points) < 5 or len(moving) != len(points) - (points[0].direction == 0):
        return points                         # WAIT / reverse segments: leave them alone
    if any(p.direction < 0 for p in points):
        return points
    orig = np.array([[p.x, p.y] for p in points])
    xy = orig.copy()
    for _ in range(iterations):
        xy[1:-1] += (w_data * (orig[1:-1] - xy[1:-1])
                     + w_smooth * (xy[:-2] + xy[2:] - 2 * xy[1:-1]))
    yaw = _headings(xy, points[0].yaw, points[-1].yaw)
    if _curvatures(xy, yaw).max(initial=0.0) > kappa_max * 1.05:
        return points
    out = [TrajectoryPoint(float(x), float(y), float(h), p.v, p.t, p.steer, p.direction)
           for (x, y), h, p in zip(xy, yaw, points)]
    for q in out:
        if not static_checker.is_free(q.x, q.y, q.yaw) or not dynamic_checker.is_free(q.x, q.y, q.yaw, q.t):
            return points
    return out


def assign_speed_profile(points: List[TrajectoryPoint], v_max: float, a_max: float, d_max: float,
                         a_lat_max: float = 1.0, v0: float = None) -> List[TrajectoryPoint]:
    """Copy of `points` with a trapezoidal speed profile ending at v = 0. v0 = starting speed
    (default: points[0].v). Times are recomputed from the new speeds (start time kept)."""
    if len(points) < 2 or any(p.direction <= 0 for p in points[1:]):
        return points                          # WAIT / reverse inside: keep the planner's timing
    xy = np.array([[p.x, p.y] for p in points])
    ds = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    yaw = np.array([p.yaw for p in points])
    kappa = np.append(_curvatures(xy, yaw), 0.0)
    v_lim = np.minimum(v_max, np.sqrt(a_lat_max / np.maximum(kappa, 1e-6)))
    v = v_lim.copy()
    v[0] = min(v_lim[0], points[0].v if v0 is None else v0)
    v[-1] = 0.0
    for i in range(1, len(v)):                 # forward pass: acceleration limit
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * a_max * ds[i - 1]))
    for i in range(len(v) - 2, -1, -1):        # backward pass: braking limit
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * d_max * ds[i]))
    t = [points[0].t]
    for i in range(1, len(v)):
        v_avg = max((v[i] + v[i - 1]) / 2, 1e-3)
        t.append(t[-1] + ds[i - 1] / v_avg)
    return [TrajectoryPoint(p.x, p.y, p.yaw, float(vi), float(ti), p.steer, p.direction if vi > 0 or i == 0 else 0)
            for i, (p, vi, ti) in enumerate(zip(points, v, t))]
