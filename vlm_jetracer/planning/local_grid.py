"""Build the local OccupancyGrid from a lidar point cloud (what the car really senses).

Ported from jetracer_nav/training/data_pipeline/candidate_path_generator.py::
build_local_grid_from_pointcloud, with three changes:
  - returns this project's OccupancyGrid (world-aligned, origin_yaw = 0, so the heuristic, which
    ignores origin_yaw, stays correct) centred on the car;
  - filters points by height (z band) so the floor and overhangs aren't obstacles;
  - no hallway-specific wall exclusion (that was for the old scene).
Like the original: one-shot snapshot, no ray-carving; a cell with no hit is FREE.
"""
from __future__ import annotations

import math

import numpy as np

from ..common.types import EgoState, OccupancyGrid


def from_pointcloud(points_xyz, ego: EgoState, size_m: float = 8.0, resolution_m: float = 0.05,
                    max_range_m: float = 4.0, z_min: float = 0.03, z_max: float = 1.5,
                    hit_radius_m: float = 0.1) -> OccupancyGrid:
    """points_xyz: (N, 3) or (N, 2) array in the CAR frame (x forward, y left, z up; base_link at
    the rear axle). For (N, 2) the height filter is skipped. Returns a size_m x size_m grid centred
    on the car, in the world frame."""
    pts = np.atleast_2d(np.asarray(points_xyz, dtype=np.float64))
    n = int(round(size_m / resolution_m))
    data = np.zeros((n, n), dtype=bool)
    origin_x, origin_y = ego.x - size_m / 2, ego.y - size_m / 2
    grid = OccupancyGrid(data=data, resolution=resolution_m, origin_x=origin_x, origin_y=origin_y,
                         origin_yaw=0.0, t=ego.t, frame="world")
    if pts.size == 0:
        return grid
    if pts.shape[1] >= 3:
        pts = pts[(pts[:, 2] >= z_min) & (pts[:, 2] <= z_max)]
    lx, ly = pts[:, 0], pts[:, 1]
    keep = np.hypot(lx, ly) <= max_range_m
    lx, ly = lx[keep], ly[keep]
    c, s = math.cos(ego.yaw), math.sin(ego.yaw)
    wx = ego.x + lx * c - ly * s
    wy = ego.y + lx * s + ly * c

    r = max(1, int(round(hit_radius_m / resolution_m)))
    ix = np.floor((wx - origin_x) / resolution_m).astype(int)
    iy = np.floor((wy - origin_y) / resolution_m).astype(int)
    for dy in range(-r, r + 1):                      # stamp a small square around every hit
        for dx in range(-r, r + 1):
            jx, jy = ix + dx, iy + dy
            ok = (jx >= 0) & (jx < n) & (jy >= 0) & (jy < n)
            data[jy[ok], jx[ok]] = True
    return grid
