"""Step 3: the policy's observation vector for one decision (observable info only).

Mirrors SFW-SAC's state, adapted (docs/planC.md 4.7):
    goal        2   distance (m), angle of the goal relative to the ego heading (rad)
    actors   4x4    k_actors nearest observed actors, nearest first: distance (m), angle relative
                    to the ego heading (rad), speed (m/s), heading of motion relative to the ego
                    heading (rad); distance capped at actor_max_m; missing actors padded with
                    (actor_max_m, 0, 0, 0), i.e. "far away and still"
    rays       36   ranges from the ego over 360 deg on the occupancy grid (unknown / off-map count
                    as occupied), saturated at ray_max_m; ray 0 points along the ego heading
    n_options   1   number of VALID driving candidates (tells the policy whether weights matter)
    total      55
No previous weights (each bandit decision is independent; they come back for closed-loop C2).
NEVER use privileged.jsonl here: only what the car can sense at decision time.

Two entry points with the same output:
    observation(rec, grid, cfg)                     from a dataset record (rl/tables.py)
    observation_from(obs, candidates, cfg)          from a live Observation (rl/weight_provider.py)
"""
from __future__ import annotations

import math
from typing import List

import numpy as np

from ..common.types import Candidate, CandidateKind, EgoState, Goal, OccupancyGrid
from ..common.vehicle import wrap_angle

K_ACTORS, N_RAYS = 4, 36
OBS_DIM = 2 + 4 * K_ACTORS + N_RAYS + 1


def goal_features(ego: EgoState, goal: Goal) -> np.ndarray:
    """(2,): distance to the goal, and its direction relative to where the car points."""
    dx, dy = goal.x - ego.x, goal.y - ego.y
    return np.array([math.hypot(dx, dy), wrap_angle(math.atan2(dy, dx) - ego.yaw)])


def actor_features(ego: EgoState, actors, k: int, max_dist: float) -> np.ndarray:
    """(4*k,): the k nearest actors as (distance, angle, speed, motion heading), nearest first.
    Velocity comes from the last two history poses (t, x, y, yaw); with one pose the actor counts
    as still and its heading is its pose yaw."""
    rows = []
    for a in actors:
        if not a.history:
            continue
        t1, x1, y1, yaw1 = a.history[-1]
        speed, heading = 0.0, yaw1
        if len(a.history) >= 2:
            t0, x0, y0, _ = a.history[-2]
            if t1 - t0 > 1e-6:
                vx, vy = (x1 - x0) / (t1 - t0), (y1 - y0) / (t1 - t0)
                speed = math.hypot(vx, vy)
                if speed > 1e-3:
                    heading = math.atan2(vy, vx)
        dx, dy = x1 - ego.x, y1 - ego.y
        rows.append((min(math.hypot(dx, dy), max_dist),
                     wrap_angle(math.atan2(dy, dx) - ego.yaw),
                     speed,
                     wrap_angle(heading - ego.yaw)))
    rows.sort(key=lambda r: r[0])
    rows = rows[:k] + [(max_dist, 0.0, 0.0, 0.0)] * max(0, k - len(rows))
    return np.array(rows, dtype=float).reshape(-1)


def ray_features(ego: EgoState, grid: OccupancyGrid, n_rays: int, max_m: float,
                 step_m: float = 0.05) -> np.ndarray:
    """(n_rays,): fake 360-degree lidar on the grid. Each ray marches from the ego in steps of
    step_m and stops at the first occupied or off-map cell; max_m if it hits nothing."""
    if grid is None:
        return np.full(n_rays, max_m)
    angles = ego.yaw + 2.0 * math.pi * np.arange(n_rays) / n_rays          # (R,)
    dists = np.arange(step_m, max_m + 1e-9, step_m)                         # (S,)
    wx = ego.x + np.cos(angles)[:, None] * dists[None, :]                   # (R, S)
    wy = ego.y + np.sin(angles)[:, None] * dists[None, :]
    # world -> grid-local (undo the origin pose), then -> cell indices
    c, s = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
    lx = c * (wx - grid.origin_x) + s * (wy - grid.origin_y)
    ly = -s * (wx - grid.origin_x) + c * (wy - grid.origin_y)
    ix = np.floor(lx / grid.resolution).astype(int)
    iy = np.floor(ly / grid.resolution).astype(int)
    H, W = grid.data.shape
    inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    blocked = ~inside                                                        # off-map = wall
    blocked[inside] = grid.data[iy[inside], ix[inside]]
    hit = blocked.any(axis=1)
    first = blocked.argmax(axis=1)                                           # first blocked step
    return np.where(hit, dists[first], max_m)


def n_driving(candidates: List[Candidate]) -> int:
    """Valid candidates that move (everything except STOP and rejected ones)."""
    return sum(1 for c in candidates if c.valid and c.kind != CandidateKind.STOP and c.uid != "stop")


def observation_from(obs, candidates: List[Candidate], cfg: dict) -> np.ndarray:
    """(OBS_DIM,) float32 from a live Observation. cfg = the whole configs/rl.yaml dict."""
    b = cfg["bandit"]
    if b["k_actors"] != K_ACTORS or b["n_rays"] != N_RAYS:
        raise ValueError("rl.yaml k_actors / n_rays must match features.K_ACTORS / N_RAYS")
    vec = np.concatenate([
        goal_features(obs.ego, obs.goal),
        actor_features(obs.ego, obs.actors, K_ACTORS, b["actor_max_m"]),
        ray_features(obs.ego, obs.grid, N_RAYS, b["ray_max_m"]),
        [float(n_driving(candidates))],
    ]).astype(np.float32)
    assert vec.shape == (OBS_DIM,)
    return vec


def observation(rec: dict, grid: OccupancyGrid, cfg: dict) -> np.ndarray:
    """(OBS_DIM,) float32 for one dataset record (model-visible fields only)."""
    from ..data.records import record_candidates, record_observation
    return observation_from(record_observation(rec, "", grid), record_candidates(rec), cfg)
