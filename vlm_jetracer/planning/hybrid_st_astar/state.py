"""Search node and closed-set discretization."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple
import math

from ...common.vehicle import wrap_angle


@dataclass(order=True)
class Node:
    """A search node: exact continuous pose + bookkeeping. heapq orders by (f, seq) only."""
    f: float                                   # g + h, the ONLY sort key
    seq: int = field(compare=True)             # tie-breaker: insertion counter
    g: float = field(compare=False, default=0.0)
    x: float = field(compare=False, default=0.0)
    y: float = field(compare=False, default=0.0)
    yaw: float = field(compare=False, default=0.0)
    t: float = field(compare=False, default=0.0)
    v: float = field(compare=False, default=0.0)
    steer: float = field(compare=False, default=0.0)
    direction: int = field(compare=False, default=1)   # +1 fwd, -1 rev, 0 wait
    parent: Optional["Node"] = field(compare=False, default=None, repr=False)
    prim: Optional[object] = field(compare=False, default=None, repr=False)
    arc: list = field(compare=False, default_factory=list, repr=False)
    waits: int = field(compare=False, default=0)       # WAIT moves on the path to this node

@dataclass(frozen=True)
class Discretization:
    """Tile (bin) sizes for the closed set. Only bookkeeping: motion stays continuous."""
    xy_res: float = 0.10              # m
    yaw_res: float = math.radians(5)  # rad
    t_res: float = 0.4                # s
    use_time: bool = False            # False = static planning (M1), True = space-time (M2)

    @property
    def n_yaw(self) -> int:
        """Heading tiles in a full circle (72 at 5 deg). Recomputed from the current yaw_res."""
        return round(2 * math.pi / self.yaw_res)

    @classmethod
    def from_config(cls, cfg: dict) -> "Discretization":
        """cfg = the 'discretization' block of configs/planner.yaml."""
        sizes = {k: cfg.get(k) for k in ("xy_res_m", "yaw_res_deg", "t_res_s")}
        bad = [k for k, v in sizes.items() if v is None or v <= 0]
        if bad:
            raise ValueError(f"discretization: missing, null or non-positive values for {bad}")
        if (360 / sizes["yaw_res_deg"]) % 1 > 1e-9:
            raise ValueError("discretization: yaw_res_deg must divide 360 (e.g. 5, 6, 10, 15)")
        return cls(
            xy_res=float(sizes["xy_res_m"]),
            yaw_res=math.radians(sizes["yaw_res_deg"]),
            t_res=float(sizes["t_res_s"]),
            use_time=bool(cfg.get("use_time", False)),
        )

def node_key(node: Node, disc: Discretization) -> Tuple[int, ...]:
    """Map a continuous node to a discrete cell (ix, iy, iyaw, it).

    Design question: if t is in the key, the closed set never "closes" a cell, because
    waiting creates new cells. Bound the search with a time horizon and/or cap the WAIT count.
    """
    ix = math.floor(node.x / disc.xy_res)
    iy = math.floor(node.y / disc.xy_res)
    iyaw = math.floor((wrap_angle(node.yaw) + math.pi) / disc.yaw_res) % disc.n_yaw

    if not disc.use_time:
        return (ix, iy, iyaw)
    else:
        it = math.floor(node.t / disc.t_res)
        return (ix, iy, iyaw, it)