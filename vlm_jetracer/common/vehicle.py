"""Kinematic bicycle (Ackermann) model for the ego car (currently the Leatherback). Milestone M0.

Constants live in configs/vehicle.yaml (sources documented there).
Sanity check: min turning radius = wheelbase / tan(max_steer) ~= 0.32 / tan(0.322) ~= 0.96 m.
"""
from __future__ import annotations

from .types import EgoState

import yaml
import math

import numpy as np
from dataclasses import dataclass, fields

_IGNORED_KEYS = {"asset_max_steer_rad"}

@dataclass
class VehicleParams:
    """TODO: one field per key in configs/vehicle.yaml (wheelbase_m, track_width_m, wheel_radius_m,
    length_m, width_m, rear_axle_to_center_m, max_steer_rad, max_steer_rate_radps, max_speed_mps,
    cruise_speed_mps, recovery_speed_mps, max_reverse_speed_mps, max_accel_mps2, max_decel_mps2,
    collision_margin_m). Ignore asset_max_steer_rad for planning."""
    wheelbase_m: float            # rear axle -> front axle
    track_width_m: float
    wheel_radius_m: float
    length_m: float               # body bounding box, along heading
    width_m: float
    rear_axle_to_center_m: float  # body centre is this far AHEAD of the rear axle

    # --- steering
    max_steer_rad: float
    max_steer_rate_radps: float

    # --- longitudinal
    max_speed_mps: float
    cruise_speed_mps: float
    recovery_speed_mps: float
    max_reverse_speed_mps: float
    max_accel_mps2: float
    max_decel_mps2: float

    # --- safety
    collision_margin_m: float

    name: str = "Vehicle"


    @classmethod
    def from_yaml(cls, path: str) -> "VehicleParams":
        with open(path) as f:
            raw = yaml.safe_load(f) or {}

        known = {f.name for f in fields(cls)}

        unknown = set(raw) - known - _IGNORED_KEYS
        if unknown:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)} (typo, or add a field)")

        missing = [k for k in known if k != "name" and raw.get(k) is None]
        if missing:
            raise ValueError(f"{path}: missing or null values for {sorted(missing)}")

        kwargs = {k: raw[k] for k in known if k in raw}
        params = cls(**kwargs)
        params._validate()
        return params

    def _validate(self) -> None:
        if self.wheelbase_m <= 0:
            raise ValueError("wheelbase_m must be > 0")
        if not (0 < self.max_steer_rad < 1.5):
            raise ValueError("max_steer_rad must be in (0, ~85 deg)")
        if self.max_reverse_speed_mps < 0:
            raise ValueError("max_reverse_speed_mps is a magnitude, keep it >= 0")
        if self.cruise_speed_mps > self.max_speed_mps:
            raise ValueError("cruise_speed_mps exceeds max_speed_mps")

def wrap_angle(a: float) -> float:
    a = (a + math.pi) % (2 * math.pi) - math.pi
    return math.pi if a == -math.pi else a 

def step(state: EgoState, steer: float, v: float, dt: float, params: VehicleParams) -> EgoState:
    """Advance the bicycle model by dt. Decide: rear-axle or center reference point?"""
    steer = max(-params.max_steer_rad, min(params.max_steer_rad, steer))
    v = max(-params.max_reverse_speed_mps, min(params.max_speed_mps, v))
    xx = state.x + v * math.cos(state.yaw) * dt
    yy = state.y + v * math.sin(state.yaw) * dt
    yaw = wrap_angle(state.yaw + v * math.tan(steer) / params.wheelbase_m * dt )
    
    return EgoState(x=xx, y=yy, yaw=yaw, v=v, steer=steer, t=state.t + dt)    

def footprint_polygon(x: float, y: float, yaw: float, params: VehicleParams, inflate_m: float = 0.0):
    """Return the 4 corners of the car body in world frame (used by collision checking)."""
    d = params.rear_axle_to_center_m
    c, s = math.cos(yaw), math.sin(yaw)
    cx = x + d * c
    cy = y + d * s

    hl = params.length_m / 2 + inflate_m
    hw = params.width_m / 2 + inflate_m

    # counter-clockwise: front-left, back-left, back-right, front-right
    four_corners = [(hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw)]
    result = []
    for lx, ly in four_corners:
        wx = cx + lx * c - ly * s
        wy = cy + lx * s + ly * c
        result.append((wx, wy))

    return np.array(result)


def min_turning_radius(params: VehicleParams) -> float:
    """Tightest circle the rear axle can drive: R = L / tan(max_steer)."""
    return params.wheelbase_m / math.tan(params.max_steer_rad)
