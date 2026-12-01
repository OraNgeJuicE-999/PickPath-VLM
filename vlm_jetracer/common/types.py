"""Shared data contracts. Every module talks through these types. Data only, no logic.

Conventions (every module must follow these):
  - Frame:      Isaac Sim world frame, right-handed, z up. All poses are 2D (x, y, yaw) on the floor.
                This matches jetracer_nav's car_x / car_y / car_yaw, so no conversion is needed.
  - Units:      metres, radians, seconds, m/s.
  - Yaw:        world-frame heading, 0 = +x, counter-clockwise positive, wrapped to (-pi, pi].
  - Steer:      front-wheel angle, + = left turn.
  - Reference:  the car's pose is the REAR AXLE centre (keeps the bicycle model simple);
                vehicle.footprint_polygon() offsets to the body.
  - Time:       ABSOLUTE sim time in seconds everywhere (ego, trajectories, actor histories and
                predictions), so planner t and actor t can be compared directly.
  - Grid:       data[row, col] == data[iy, ix]; row 0 is the cell at origin y. See OccupancyGrid.
  - Privilege:  only ExpertLabel may hold anything derived from ground-truth FUTURE motion.
                Observation is exactly what the car could know.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np

# (t [s, absolute], x [m], y [m], yaw [rad])
TimedPose = Tuple[float, float, float, float]


# --------------------------------------------------------------------------- ego / trajectory

@dataclass
class EgoState:
    """Vehicle state at one instant."""
    x: float              # m, world, rear axle
    y: float              # m
    yaw: float            # rad, (-pi, pi]
    v: float = 0.0        # m/s, signed (negative = reverse)
    steer: float = 0.0    # rad, + = left
    t: float = 0.0        # s, absolute sim time


@dataclass
class TrajectoryPoint:
    """One timed sample of a trajectory. Like EgoState plus driving direction."""
    x: float              # m, world, rear axle
    y: float              # m
    yaw: float            # rad
    v: float              # m/s, signed
    t: float              # s, absolute
    steer: float = 0.0    # rad, the steer used to reach this point
    direction: int = 1    # +1 forward, -1 reverse, 0 waiting


# --------------------------------------------------------------------------- environment

@dataclass
class OccupancyGrid:
    """Local static occupancy grid. At test time, built from lidar, never from sim ground truth.

    Indexing: data[iy, ix]. The world point of cell (iy, ix)'s CENTRE is:
        local = ((ix + 0.5) * resolution, (iy + 0.5) * resolution)
        world = origin pose applied to local (rotate by origin_yaw, then translate)
    """
    data: np.ndarray          # (H, W) bool, True = occupied (unknown counts as occupied)
    resolution: float         # m per cell
    origin_x: float           # m, world pose of the cell (0, 0) corner
    origin_y: float           # m
    origin_yaw: float = 0.0   # rad; 0 = grid axes aligned with world axes
    t: float = 0.0            # s, when it was built
    frame: str = "world"

    @property
    def height(self) -> int:
        return self.data.shape[0]

    @property
    def width(self) -> int:
        return self.data.shape[1]


@dataclass
class Footprint:
    """Rectangular body footprint, centred on the pose. Use radius-only for pedestrians."""
    length: float = 0.0       # m, along heading
    width: float = 0.0        # m
    radius: float = 0.0       # m; if > 0, treat the actor as a circle and ignore length/width


@dataclass
class ActorObservation:
    """A moving obstacle as the car can observe it: past poses only, never the future."""
    actor_id: str
    footprint: Footprint
    history: List[TimedPose] = field(default_factory=list)   # oldest first, absolute t
    kind: str = "unknown"     # 'vehicle' | 'pedestrian' | 'unknown' (only if perceivable)


@dataclass
class PredictedActor:
    """Predicted future of one actor. This is what the planner may use."""
    actor_id: str
    footprint: Footprint
    future: List[TimedPose] = field(default_factory=list)    # increasing absolute t
    uncertainty_growth: float = 0.0   # m/s: inflate the footprint by this * (t - t_now)
    t_now: float = 0.0                # s, when the prediction was made


# --------------------------------------------------------------------------- candidates

class CandidateKind(Enum):
    """Why a candidate exists. Diagnostics only. NEVER shown to the VLM."""
    PASS_LEFT = "pass_left"
    PASS_RIGHT = "pass_right"
    GO_FIRST = "go_first"
    YIELD = "yield"
    STRAIGHT = "straight"
    STOP = "stop"
    REVERSE = "reverse"
    OTHER = "other"


@dataclass
class Candidate:
    """One selectable trajectory.

    `uid` is stable (set by the generator). `display_id` ('A', 'B', ... / 'STOP') is assigned
    per render by vlm/rendering.py and changes every time. Labels and logs use uid.
    """
    uid: str
    points: List[TrajectoryPoint]
    kind: CandidateKind = CandidateKind.OTHER
    metrics: Dict[str, float] = field(default_factory=dict)
    # suggested metric keys: length_m, duration_s, min_static_clearance_m,
    # min_actor_separation_m, max_curvature, goal_progress_m, wait_time_s
    valid: bool = True
    reject_reason: Optional[str] = None   # 'static_collision' | 'actor_collision' | 'curvature' |
                                          # 'discontinuity' | 'no_progress' | 'clearance' | 'dynamics'
    display_id: Optional[str] = None


# --------------------------------------------------------------------------- VLM I/O

@dataclass
class Goal:
    x: float                       # m, world
    y: float                       # m
    yaw: Optional[float] = None    # rad; None = any heading
    tol_xy: float = 0.15           # m
    tol_yaw: Optional[float] = None


@dataclass
class Observation:
    """Everything the car knows at one decision point. Model-visible."""
    t: float                                                         # s, decision time
    ego: EgoState
    goal: Goal
    grid: Optional[OccupancyGrid] = None
    actors: List[ActorObservation] = field(default_factory=list)
    ego_history: List[EgoState] = field(default_factory=list)        # oldest first
    rgb_paths: List[str] = field(default_factory=list)               # camera frames, oldest first
    rgb_times: List[float] = field(default_factory=list)             # s, matching rgb_paths


@dataclass
class Decision:
    """Output of any selector (VLM, geometric, MLP)."""
    chosen_uid: Optional[str]          # None => invalid output (executor falls back to STOP)
    chosen_display_id: Optional[str] = None
    parsed_ok: bool = False
    raw_text: str = ""
    reason: Optional[str] = None
    option_scores: Dict[str, float] = field(default_factory=dict)   # uid -> score/log-prob, if available
    latency_s: float = 0.0
    selector: str = ""                 # 'vlm' | 'geometric' | 'mlp' | ...


# --------------------------------------------------------------------------- labels (privileged)

@dataclass
class ExpertLabel:
    """Made by planning/scorer.expert_label with ground-truth futures. Dataset and eval only.
    Must never flow into a prompt or into Observation."""
    best_uid: str
    acceptable_uids: List[str] = field(default_factory=list)        # within the near-tie margin
    scores: Dict[str, float] = field(default_factory=dict)          # uid -> score
    collides: Dict[str, bool] = field(default_factory=dict)         # uid -> collides with GT future
    min_gt_separation: Dict[str, float] = field(default_factory=dict)  # uid -> m
    is_hard: bool = False              # e.g. at least one forward candidate collides; used for HARD/EASY metrics
    margin: float = 0.0                # the near-tie margin used
