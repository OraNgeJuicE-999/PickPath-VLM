"""Space-time collision checking."""
from __future__ import annotations

import math
from typing import List

import numpy as np

from scipy.ndimage import distance_transform_edt

from ...common.types import Footprint, OccupancyGrid, PredictedActor
from ...common.vehicle import VehicleParams


def circle_cover(length: float, width: float, n: int, centre_offset: float = 0.0):
    """Cover a length x width rectangle with n equal circles along its long axis.

    Returns (offsets, radius): circle centres along the heading, measured from the pose
    point, where the rectangle's centre is centre_offset ahead of the pose point.
    Each circle reaches the corners of its slice, so the rectangle is fully covered.
    """
    seg = length / n
    offsets = [centre_offset - length / 2 + seg * (i + 0.5) for i in range(n)]
    radius = math.hypot(seg / 2, width / 2)
    return offsets, radius


def ego_circle_cover(params: VehicleParams, n: int = 3):
    """Ego body cover, offsets measured from the REAR AXLE (the planner's pose point)."""
    return circle_cover(params.length_m, params.width_m, n, params.rear_axle_to_center_m)


def actor_circle_cover(fp: Footprint):
    """Actor cover, offsets measured from the actor pose (= its footprint centre).

    radius > 0 -> one circle (pedestrian). Otherwise enough circles that each slice is
    about square, so a long thin actor isn't covered by one huge circle.
    """
    if fp.radius > 0:
        return [0.0], fp.radius
    if fp.length <= 0 or fp.width <= 0:
        return [0.0], 0.0                      # unknown size: treat as a point
    n = max(1, math.ceil(fp.length / fp.width))
    return circle_cover(fp.length, fp.width, n)


class StaticChecker:
    """Footprint vs static occupancy grid.

    Options: (a) a circle cover of the footprint against a distance transform (fast),
    (b) exact polygon rasterization (accurate). Start with (a).
    """

    def __init__(self, grid: OccupancyGrid, params: VehicleParams, margin_m: float):
        self.grid = grid
        self.params = params
        self.margin_m = margin_m

        # Distance map: metres from each cell centre to the nearest occupied cell's edge.
        occ = np.asarray(grid.data, dtype=bool)   # '~' is only "not" on bools
        self.dist = distance_transform_edt(~occ) * grid.resolution - grid.resolution / 2
        self.h, self.w = occ.shape

        # 3-circle cover of the body: centres along heading, measured from the rear axle.
        self.offsets, body_r = ego_circle_cover(params, 3)
        self.radius = body_r + margin_m

    def _world_to_cell(self, wx: float, wy: float) -> tuple[int, int]:
        """World point -> (ix, iy) grid indices. May be out of bounds; caller checks."""
        g = self.grid
        dx, dy = wx - g.origin_x, wy - g.origin_y
        if g.origin_yaw != 0.0:  # rotate by -origin_yaw into the grid's axes
            c, s = math.cos(g.origin_yaw), math.sin(g.origin_yaw)
            dx, dy = c * dx + s * dy, -s * dx + c * dy
        return math.floor(dx / g.resolution), math.floor(dy / g.resolution)

    def _circle_cells(self, x: float, y: float, yaw: float):
        """Yield (ix, iy) of each cover-circle centre for a rear-axle pose."""
        c, s = math.cos(yaw), math.sin(yaw)
        for off in self.offsets:
            yield self._world_to_cell(x + off * c, y + off * s)

    def _in_bounds(self, ix: int, iy: int) -> bool:
        return 0 <= ix < self.w and 0 <= iy < self.h

    def is_free(self, x: float, y: float, yaw: float) -> bool:
        """True if the car at rear-axle pose (x, y, yaw) hits nothing. Off-map counts as blocked."""
        for ix, iy in self._circle_cells(x, y, yaw):
            if not self._in_bounds(ix, iy):   # check before indexing: negative indices wrap in numpy
                return False
            if self.dist[iy, ix] <= self.radius:
                return False
        return True

    def arc_is_free(self, arc) -> bool:
        """True if every state in an apply() arc is free."""
        return all(self.is_free(s.x, s.y, s.yaw) for s in arc)

    def clearance(self, x: float, y: float, yaw: float) -> float:
        """Distance from the car's circle cover to the nearest obstacle (for scoring/validation).

        Negative = overlapping. Off-map counts as -inf (unknown = unsafe).
        """
        best = math.inf
        for ix, iy in self._circle_cells(x, y, yaw):
            if not self._in_bounds(ix, iy):
                return -math.inf
            best = min(best, float(self.dist[iy, ix]) - self.radius)
        return best


class _ActorTrack:
    """One predicted actor, pre-converted to arrays for fast interpolation."""

    def __init__(self, actor: PredictedActor):
        fut = sorted(actor.future, key=lambda p: p[0])
        self.actor_id = actor.actor_id
        self.t = np.array([p[0] for p in fut], dtype=float)
        self.x = np.array([p[1] for p in fut], dtype=float)
        self.y = np.array([p[2] for p in fut], dtype=float)
        self.yaw = np.unwrap(np.array([p[3] for p in fut], dtype=float))  # no jump at +/-pi
        self.offsets, self.radius = actor_circle_cover(actor.footprint)
        self.offsets = np.asarray(self.offsets, dtype=float)
        self.growth = actor.uncertainty_growth
        self.t_now = actor.t_now

    def circles(self, ts: np.ndarray):
        """Circle centres and radii at query times ts.

        Returns cx, cy of shape (len(ts), n_circles) and radius of shape (len(ts), 1).
        Before the first / after the last prediction the actor holds that pose
        (np.interp clamps), which is the conservative choice for a stopped actor.
        """
        x = np.interp(ts, self.t, self.x)
        y = np.interp(ts, self.t, self.y)
        yaw = np.interp(ts, self.t, self.yaw)
        cx = x[:, None] + self.offsets[None, :] * np.cos(yaw)[:, None]
        cy = y[:, None] + self.offsets[None, :] * np.sin(yaw)[:, None]
        # Prediction gets worse the further ahead it looks: grow the actor with lead time.
        r = self.radius + self.growth * np.maximum(0.0, ts - self.t_now)
        return cx, cy, r[:, None]


class DynamicChecker:
    """Footprint at time t vs every predicted actor's footprint at time t.

    Both bodies are circle covers. Actor poses are linearly interpolated between
    prediction samples. To avoid counting "missed by 0.1 s" as safe, each query checks
    the actor over the window [t - time_margin_s, t + time_margin_s], sampled every
    sample_dt_s (endpoints included).

    Separation = gap between the ego body and the (uncertainty-inflated) actor body,
    WITHOUT margin_m. is_free means separation > margin_m.
    """

    def __init__(self, actors: List[PredictedActor], params: VehicleParams, margin_m: float,
                 time_margin_s: float, sample_dt_s: float = 0.1):
        if margin_m < 0 or time_margin_s < 0:
            raise ValueError("margin_m and time_margin_s must be >= 0")
        if sample_dt_s <= 0:
            raise ValueError("sample_dt_s must be > 0")
        self.params = params
        self.margin_m = margin_m
        self.time_margin_s = time_margin_s
        self.tracks = [_ActorTrack(a) for a in actors if a.future]   # no future -> nothing to avoid
        self.ego_offsets, self.ego_radius = ego_circle_cover(params, 3)
        self.ego_offsets = np.asarray(self.ego_offsets, dtype=float)
        n = max(1, math.ceil(2 * time_margin_s / sample_dt_s))
        self.dts = np.linspace(-time_margin_s, time_margin_s, n + 1) if time_margin_s > 0 else np.zeros(1)

    def _track_separation(self, track: _ActorTrack, ex: np.ndarray, ey: np.ndarray, ts: np.ndarray) -> float:
        cx, cy, r = track.circles(ts)                              # (T, Na), (T, 1)
        # Every ego circle vs every actor circle at every sampled time: (T, Ne, Na)
        d = np.hypot(ex[None, :, None] - cx[:, None, :], ey[None, :, None] - cy[:, None, :])
        gap = d - self.ego_radius - r[:, :, None]
        return float(gap.min())

    def min_separation(self, x: float, y: float, yaw: float, t: float) -> float:
        """Smallest body-to-body gap (m) to any actor around time t. inf if no actors.

        Negative = predicted overlap. Used for validation and candidate scoring.
        """
        if not self.tracks:
            return math.inf
        ex = x + self.ego_offsets * math.cos(yaw)
        ey = y + self.ego_offsets * math.sin(yaw)
        ts = t + self.dts
        return min(self._track_separation(tr, ex, ey, ts) for tr in self.tracks)

    def is_free(self, x: float, y: float, yaw: float, t: float) -> bool:
        """True if the ego at rear-axle pose (x, y, yaw) at time t clears every actor by margin_m."""
        if not self.tracks:
            return True
        ex = x + self.ego_offsets * math.cos(yaw)
        ey = y + self.ego_offsets * math.sin(yaw)
        ts = t + self.dts
        for tr in self.tracks:                                     # early exit on first hit
            if self._track_separation(tr, ex, ey, ts) <= self.margin_m:
                return False
        return True

    def arc_is_free(self, arc) -> bool:
        """True if every timed state in an apply() arc is free."""
        return all(self.is_free(s.x, s.y, s.yaw, s.t) for s in arc)
