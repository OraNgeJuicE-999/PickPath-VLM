"""The Hybrid Space-Time A* search loop."""
from __future__ import annotations

import heapq
import itertools
import math
import time
from dataclasses import dataclass, field, replace
from typing import List, Optional

import yaml

from ...common.types import EgoState, OccupancyGrid, PredictedActor, TrajectoryPoint
from ...common.vehicle import VehicleParams, min_turning_radius, wrap_angle
from .analytic_expansion import try_shot
from .collision import StaticChecker, DynamicChecker
from .heuristics import make_heuristic
from .motion_primitives import apply, build_primitives, transition_cost
from .state import Discretization, Node, node_key

_WEIGHT_KEYS = ("distance", "time", "steer", "steer_change", "reverse", "switch", "wait")


@dataclass
class PlannerConfig:
    """All Hybrid ST-A* settings, loaded from configs/planner.yaml (units in the names there).

    Angles are stored in radians. The prediction/candidates sections of the yaml belong to
    other modules and are not read here.
    """
    disc: Discretization

    # primitives
    n_steer: int
    speeds: List[float]          # forward speeds, m/s
    reverse_speed: float         # m/s magnitude, used only if allow_reverse
    dt: float                    # s per primitive
    sub_steps: int               # collision-checked poses per primitive
    allow_reverse: bool
    allow_wait: bool             # only used when disc.use_time

    # search
    horizon_s: float
    max_expansions: int
    max_waits: int
    analytic_shot_every: int     # 0 = off

    # goal (defaults for building Goal objects; plan() uses the Goal's own tolerances)
    goal_tol_xy: float           # m
    goal_tol_yaw: Optional[float]  # rad, None = any heading

    # costs
    weights: dict

    # collision
    static_margin: float         # m
    dynamic_margin: float        # m
    time_margin: float           # s

    @classmethod
    def from_yaml(cls, path: str) -> "PlannerConfig":
        with open(path) as f:
            raw = yaml.safe_load(f) or {}

        missing = [k for k in ("discretization", "primitives", "search", "goal_tolerance",
                               "cost_weights", "collision") if k not in raw]
        if missing:
            raise ValueError(f"{path}: missing sections {missing}")

        prim, srch, goal = raw["primitives"], raw["search"], raw["goal_tolerance"]
        col, w = raw["collision"], dict(raw["cost_weights"])

        bad_w = [k for k in _WEIGHT_KEYS if k not in w]
        if bad_w:
            raise ValueError(f"{path}: cost_weights missing {bad_w}")
        if w["reverse"] <= 1.0:
            raise ValueError("cost_weights.reverse must be > 1 (it multiplies distance)")

        yaw_deg = goal.get("yaw_deg")
        cfg = cls(
            disc=Discretization.from_config(raw["discretization"]),
            n_steer=int(prim["n_steer"]),
            speeds=[float(v) for v in prim["speeds_mps"]],
            reverse_speed=float(prim["reverse_speed_mps"]),
            dt=float(prim["dt_s"]),
            sub_steps=int(prim["sub_steps"]),
            allow_reverse=bool(prim["allow_reverse"]),
            allow_wait=bool(prim["allow_wait"]),
            horizon_s=float(srch["horizon_s"]),
            max_expansions=int(srch["max_expansions"]),
            max_waits=int(srch["max_waits"]),
            analytic_shot_every=int(srch["analytic_shot_every"]),
            goal_tol_xy=float(goal["xy_m"]),
            goal_tol_yaw=None if yaw_deg is None else math.radians(yaw_deg),
            weights=w,
            static_margin=float(col["static_margin_m"]),
            dynamic_margin=float(col["dynamic_margin_m"]),
            time_margin=float(col["time_margin_s"]),
        )
        cfg._validate()
        return cfg

    def _validate(self) -> None:
        if self.sub_steps < 1:
            raise ValueError("primitives.sub_steps must be >= 1")
        if self.horizon_s <= 0 or self.max_expansions <= 0:
            raise ValueError("search.horizon_s and search.max_expansions must be > 0")
        if self.goal_tol_xy <= 0:
            raise ValueError("goal_tolerance.xy_m must be > 0")
        if min(self.static_margin, self.dynamic_margin, self.time_margin) < 0:
            raise ValueError("collision margins must be >= 0")
        # n_steer / speeds / dt are validated by build_primitives.


@dataclass
class PlanResult:
    """What one plan() call returns."""
    success: bool
    points: List[TrajectoryPoint] = field(default_factory=list)   # start -> goal, every sub-step
    cost: float = math.inf          # g of the goal node (same units as transition_cost)
    expansions: int = 0             # nodes popped and expanded
    time_s: float = 0.0             # wall-clock planning time
    failure_reason: str = ""        # "" on success; e.g. "start_in_collision", "no_path", "max_expansions"


class HybridSTAStar:
    SHOT_MAX_DIST_M = 4.0     # only try analytic shots this close to the goal (they cost collision checks)

    def __init__(self, params: VehicleParams, cfg: PlannerConfig):
        self.params = params
        self.cfg = cfg
        prims = build_primitives(params, cfg.n_steer, cfg.speeds, cfg.dt, cfg.allow_reverse,
                                 cfg.allow_wait, cfg.reverse_speed)
        if not cfg.disc.use_time:   # no time in the key: WAIT would just revisit the same tile
            prims = [p for p in prims if p.direction != 0]
        self.prims = prims
        self.turning_radius = min_turning_radius(params)

    def plan(self, start: EgoState, goal, grid: OccupancyGrid, actors: List[PredictedActor],
             constraints: Optional[dict] = None) -> PlanResult:
        """Main loop:
          open = heap with start; closed = {}
          pop min f; if goal reached (or analytic shot succeeds) -> reconstruct
          for prim in primitives: apply -> collision (static + dynamic at each sub-step t) -> key
              -> skip if closed[key] has lower g -> push
          stop at max_expansions or when the time horizon is exceeded

        `constraints` is the hook the candidate diversifier uses to force different solutions,
        e.g. {"via": (x, y)}, {"side_of_actor": ("actor_3", "left")}, {"not_before_t": 2.0},
        {"forbidden_cells": ...}, {"cost_penalty_path": previous_path}.
        """
        t0 = time.perf_counter()
        if constraints and "forbidden_cells" in constraints:
            painted = grid.data + constraints["forbidden_cells"] # OR gate: If grid's wall or fake wall, the ultimate map should be a wall
            grid = replace(grid, data=painted)

        static = StaticChecker(grid, self.params, self.cfg.static_margin)
        dynamic = DynamicChecker(actors=actors, params=self.params, margin_m=self.cfg.dynamic_margin, time_margin_s=self.cfg.time_margin)
        
        heur = make_heuristic(grid, goal, self.cfg.weights, self.cfg.speeds, goal.tol_xy,
                              self.turning_radius, dist_map=static.dist)
        if not static.is_free(start.x, start.y, start.yaw):
            return PlanResult(False, failure_reason="start_in_collision",
                            time_s=time.perf_counter() - t0)
        if not dynamic.is_free(start.x, start.y, start.yaw, start.t):
            return PlanResult(False, failure_reason="start_in_collision",
                            time_s=time.perf_counter() - t0)
        
        seq = itertools.count()
        start_node = Node(f=heur(start.x, start.y, start.yaw), seq=next(seq), g=0.0,
                          x=start.x, y=start.y, yaw=start.yaw, t=start.t, direction=0)
        open_heap = [start_node]
        best_g = {node_key(start_node, self.cfg.disc): 0.0}
        closed = set()
        expansions = 0

        while open_heap and expansions < self.cfg.max_expansions:
            node = heapq.heappop(open_heap)
            key = node_key(node, self.cfg.disc)
            if key in closed: # Check if the key is already searched
                continue
            closed.add(key)          # the tile key, not the Node (Nodes aren't hashable)
            expansions += 1

            if math.hypot(goal.x - node.x, goal.y - node.y) <= goal.tol_xy:
                if goal.tol_yaw is None or abs(wrap_angle(node.yaw - goal.yaw)) <= goal.tol_yaw:
                    return PlanResult(True, self._reconstruct(node), node.g, expansions,
                                      time_s=time.perf_counter() - t0)

            # Analytic expansion: every N expansions, try a direct Dubins curve to the goal
            # (timed and checked against walls AND actors). Ends the search early when it works.
            if (self.cfg.analytic_shot_every and expansions % self.cfg.analytic_shot_every == 0
                    and math.hypot(goal.x - node.x, goal.y - node.y) <= self.SHOT_MAX_DIST_M):
                speed = max(self.cfg.speeds)
                shot = try_shot(node, goal, self.turning_radius, static, dynamic, speed,
                                self.params.max_steer_rad,
                                t_limit=start.t + self.cfg.horizon_s if self.cfg.disc.use_time else None)
                if shot:
                    length = sum(math.hypot(b.x - a.x, b.y - a.y) for a, b in zip([node] + shot, shot))
                    w = self.cfg.weights
                    cost = node.g + w["distance"] * length + w["time"] * length / speed
                    pts = self._reconstruct(node) + [TrajectoryPoint(q.x, q.y, q.yaw, q.v, q.t, q.steer, 1)
                                                     for q in shot]
                    return PlanResult(True, pts, cost, expansions, time_s=time.perf_counter() - t0)

            for prim in self.prims:
                # max_waits: skip a WAIT once this path already has max_waits of them
                # (checked before apply(), so a skipped move is never simulated)
                is_wait = prim.v == 0
                if is_wait and node.waits >= self.cfg.max_waits:
                    continue
                end, arc = apply(node, prim, self.params, self.cfg.sub_steps)

                # A1: horizon only matters in time mode (a static path can take longer than 8 s)
                end2start = end.t - start.t
                if self.cfg.disc.use_time and end2start > self.cfg.horizon_s:
                    continue

                if not static.arc_is_free(arc):
                    continue
                if not dynamic.arc_is_free(arc):
                    continue
                
                g2 = node.g + transition_cost(node, prim, self.cfg.weights)

                direction = prim.direction if prim.direction != 0 else node.direction
                child = Node(
                    f=0.0, seq=next(seq), g=g2, x=end.x, y=end.y, yaw=end.yaw,
                    t=end.t, v=prim.v, steer=prim.steer, direction=direction,
                    parent=node, prim=prim, arc=arc,
                    waits=node.waits + (1 if is_wait else 0),   # count WAITs along the path
                )

                # A5: skip if this tile is already explored, or already reached as cheaply
                k2 = node_key(child, self.cfg.disc)
                if k2 in closed or g2 >= best_g.get(k2, math.inf):
                    continue

                h2 = heur(x=child.x, y=child.y, yaw=child.yaw)
                if h2 >= math.inf:
                    continue

                best_g[k2] = g2
                child.f = g2 + h2
                heapq.heappush(open_heap, child)

        reason = "no_path" if not open_heap else "max_expansions"
        return PlanResult(False, expansions=expansions, time_s=time.perf_counter()-t0, failure_reason=reason)
                

    def _reconstruct(self, node) -> List[TrajectoryPoint]:
        path = []
        while node is not None:
            path.append(node)
            node = node.parent

        path.reverse()
        starting_point = path[0]
        points = [TrajectoryPoint(starting_point.x, starting_point.y, starting_point.yaw, starting_point.v, starting_point.t, starting_point.steer, starting_point.direction)]
        for n in path[1:]:
            for s in n.arc:   # the move's small steps; speed/steer/direction come from the move itself
                points.append(TrajectoryPoint(s.x, s.y, s.yaw, n.prim.v, s.t, n.prim.steer, n.prim.direction))

        return points
