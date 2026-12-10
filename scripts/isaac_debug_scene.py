"""Debug renders of hand-made scenes (run via scripts/isaac_run.py script scripts/isaac_debug_scene.py).

Puts a pedestrian and a vehicle in front of the camera, prints the character info and renders a
few frames into results/isaac_setup/debug/. Used to check character scale / facing / animation.
"""
import json
import math
import os
import sys

import numpy as np

REPO = "/home/itri/jetracer_nav/vlm_jetracer"
sys.path.insert(0, REPO)
from vlm_jetracer.common.vehicle import VehicleParams  # noqa: E402
from vlm_jetracer.sim import isaac_bridge as ib  # noqa: E402

OUT = os.path.join(REPO, "results/isaac_setup/debug")


def scene(ped_vy=0.8, ped_y0=2.0, ped_x=2.6):
    return {"level": 1, "W": 9.0, "H": 6.0, "road_lo": 1.3, "road_hi": 4.7,
            "start": {"x": 0.6, "y": 3.0, "yaw": 0.0}, "goal": {"x": 8.3, "y": 3.0, "tol_xy": 0.3},
            "boxes": [{"x": 4.0, "y": 1.6, "w": 0.6, "h": 0.5}],
            "actors": [
                {"id": "a0", "kind": "pedestrian", "x0": ped_x, "y0": ped_y0, "behaviour": "constant",
                 "segments": [{"until": None, "vx": 0.0, "vy": ped_vy}]},
                {"id": "a1", "kind": "vehicle", "x0": 5.0, "y0": 3.6, "behaviour": "constant",
                 "segments": [{"until": None, "vx": -0.0, "vy": 0.0}]}]}


def main():
    params = VehicleParams.from_yaml(os.path.join(REPO, "configs/vehicle.yaml"))
    os.makedirs(OUT, exist_ok=True)
    br = ib.IsaacBridge(params, OUT, mode="kinematic")
    for seed in (1, 2):
        sc = scene()
        br.reset(sc, seed)
        print("person info", {k: (v.get("raw_height"), v.get("scale")) for k, v in br._person_info.items()})
        for t in (0.0, 0.3, 0.6, 0.9):
            br.t = t
            br._sync_usd()
            p = br.render_camera()
            os.replace(p, os.path.join(OUT, f"seed{seed}_t{t:.1f}.png"))
    # standing person (idle)
    sc = scene(ped_vy=0.0, ped_y0=3.0)
    br.reset(sc, 4)
    p = br.render_camera()
    os.replace(p, os.path.join(OUT, "idle.png"))
    from pxr import Usd, UsdGeom
    stage = br._stage()
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    r = bb.ComputeWorldBound(stage.GetPrimAtPath(br._actor_paths[0])).ComputeAlignedRange()
    print("person world bbox", r.GetMin(), r.GetMax())


main()
