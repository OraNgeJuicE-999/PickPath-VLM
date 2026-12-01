"""Ackermann motion primitives, including WAIT (and optionally REVERSE)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .state import Node
from ...common.types import EgoState
from ...common.vehicle import VehicleParams, step as vehicle_step



@dataclass(frozen=True)
class Primitive:
    """One move on the menu: hold `steer` at speed `v` for `dt` seconds. v = 0 means WAIT."""
    steer: float  # rad, + = left
    v: float      # m/s, signed: + forward, - reverse, 0 WAIT
    dt: float     # s

    @property
    def direction(self) -> int:
        if self.v > 0:
            return 1
        elif self.v < 0:
            return -1
        else:
            return 0


def build_primitives(params: VehicleParams, n_steer: int, speeds: List[float], dt: float,
                     allow_reverse: bool, allow_wait: bool,
                     reverse_speed: Optional[float] = None) -> List[Primitive]:
    """Build the move menu once: every steer x forward speed, then reverse moves, then WAIT.

    reverse_speed: magnitude for reverse moves (planner.yaml primitives.reverse_speed_mps);
    defaults to the car's limit, and is never allowed above it.
    """
    if n_steer < 1 or n_steer % 2 == 0:
        raise ValueError(f"n_steer must be a positive odd number (got {n_steer}) so straight (0) is included")
    if dt <= 0:
        raise ValueError(f"dt must be > 0 (got {dt})")
    if not speeds or any(spd <= 0 for spd in speeds):
        raise ValueError(f"speeds must be non-empty and all > 0 (got {speeds}); "
                         "reverse comes from allow_reverse, waiting from allow_wait")

    # evenly spaced from -max to +max; exactly 0 in the middle
    if n_steer == 1:
        steer_values = [0.0]
    else:
        steer_values = [params.max_steer_rad * (2 * i / (n_steer - 1) - 1) for i in range(n_steer)]

    actions = []
    for steer in steer_values:
        for spd in speeds:
            actions.append(Primitive(steer=steer, v=spd, dt=dt))

    if allow_reverse:
        rev = params.max_reverse_speed_mps if reverse_speed is None else min(reverse_speed, params.max_reverse_speed_mps)
        if rev <= 0:
            raise ValueError(f"reverse speed must be > 0 when allow_reverse is on (got {rev})")
        for steer in steer_values:
            actions.append(Primitive(steer=steer, v=-rev, dt=dt))

    if allow_wait:
        actions.append(Primitive(steer=0.0, v=0.0, dt=dt))

    return actions


def apply(node: Node, prim: Primitive, params: VehicleParams, sub_steps: int) -> Tuple[EgoState, List[EgoState]]:
    """Test-drive one move from `node`: integrate the bicycle model in `sub_steps` pieces.
    Returns (end EgoState, arc). arc holds the sub_steps new poses (not the start), for collision checks;
    arc[-1] is the end state. The search turns the end state into a Node (only it knows f, g, seq)."""
    if sub_steps < 1:
        raise ValueError("[Motion Prim]: Sub Step lower than 1.")
    
    state = EgoState(x=node.x, y=node.y, yaw=node.yaw, v=node.v, steer=node.steer, t=node.t)

    sub_dt = prim.dt / sub_steps
    arc = []
    for _ in range(sub_steps):
        state = vehicle_step(state, prim.steer, prim.v, sub_dt, params)
        arc.append(state)  

    return state, arc


def transition_cost(parent: Node, prim: Primitive, weights: dict) -> float:
    """Price of taking `prim` from `parent`; the search adds it to the child's g.

    weights = the cost_weights block of configs/planner.yaml (unit: metres of driving).
    """
    arc_len = abs(prim.v) * prim.dt
    cost = 0.0

    # distance: reverse metres cost `reverse` times a forward metre
    if prim.direction == 1:
        cost += weights["distance"] * arc_len
    elif prim.direction == -1:
        cost += weights["distance"] * weights["reverse"] * arc_len

    cost += weights["time"] * prim.dt
    cost += weights["steer"] * abs(prim.steer) * arc_len
    cost += weights["steer_change"] * abs(prim.steer - parent.steer)

    # forward <-> reverse switch; WAIT (0) on either side is not a switch
    if prim.direction != 0 and parent.direction != 0 and prim.direction != parent.direction:
        cost += weights["switch"]

    if prim.direction == 0:
        cost += weights["wait"] * prim.dt

    return cost
