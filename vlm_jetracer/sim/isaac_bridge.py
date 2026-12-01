"""Isaac Sim backend: the kinematic simulator + a rendered 3D scene and the onboard camera.

!! NOT TESTED LIVE YET (Isaac Sim wasn't running when this was written, 2026-11-27). It only uses
!! patterns recorded as confirmed-working in jetracer_nav (camera_capture.py, spawn_leatherback.md,
!! memory "Isaac gotchas"). Expect a debugging pass on first use.

Design: IsaacBridge SUBCLASSES KinematicSim. All motion, true futures, observations and collision
logic stay exactly the same as the Python simulator, so Isaac data has identical semantics; Isaac
only adds pixels:
  reset()   builds the scene on the open stage (floor, road-edge walls, boxes, the ego Leatherback,
            actors) from the same scene dict
  each step writes ego / actor poses straight to USD xformOps (no physics: the ego follows its
            candidate exactly, as in the kinematic sim; spawn_leatherback.md explains why the
            Leatherback must have its physics schemas stripped for this to work)
  observe() additionally renders the onboard camera and puts the PNG path in Observation.rgb_paths

Pedestrians are drawn as simple capsules for now (animated Behavior Agents are slow and fragile in
this install, see spawn_pedestrian.md); swap in characters later without touching the logic.
Must run inside Isaac Sim's Python (Script Editor, standalone app, or the MCP execute_script).
All Isaac imports are inside methods so this module imports fine without Isaac.
"""
from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np

from .kinematic_sim import KinematicSim

ROOT = "/World/vlm_scene"
LEATHERBACK_URL = "/Isaac/Robots/NVIDIA/Leatherback/leatherback.usd"
CAMERA_REL = "Rigid_Bodies/Chassis/Camera_Left"       # forward onboard camera (camera_capture.py)
CAMERA_RESOLUTION = (640, 480)
RENDER_SETTLE_TICKS = 60                             # kinematic moves need the full budget, no early break
WALL_H, BOX_H, PED_H = 0.5, 0.5, 1.7


class IsaacBridge(KinematicSim):
    def __init__(self, params, frames_dir: str, episode_s: float = 30.0, history_s: float = 1.0,
                 future_s: float = 15.0, render_every_observe: bool = True):
        super().__init__(params, episode_s, history_s, future_s)
        self.frames_dir = frames_dir
        self.render_every_observe = render_every_observe
        self._camera = None
        self._ego_path = f"{ROOT}/ego"
        self._actor_paths = []

    # ------------------------------------------------------------------ USD helpers
    @staticmethod
    def _stage():
        import omni.usd
        return omni.usd.get_context().get_stage()

    @staticmethod
    def _set_pose(prim_path: str, x: float, y: float, yaw: float, z: float = 0.0) -> None:
        """Write translate + rotateZ xformOps directly (camera_capture._set_ego_pose_kinematic)."""
        from pxr import Gf, UsdGeom
        prim = IsaacBridge._stage().GetPrimAtPath(prim_path)
        xf = UsdGeom.Xformable(prim)
        ops = {op.GetOpType(): op for op in xf.GetOrderedXformOps()}
        t = ops.get(UsdGeom.XformOp.TypeTranslate) or xf.AddTranslateOp()
        t.Set(Gf.Vec3d(x, y, z))
        r = ops.get(UsdGeom.XformOp.TypeRotateZ)
        if r is None:
            if UsdGeom.XformOp.TypeOrient in ops:
                h = yaw / 2
                ops[UsdGeom.XformOp.TypeOrient].Set(Gf.Quatd(math.cos(h), 0, 0, math.sin(h)))
                return
            r = xf.AddRotateZOp()
        r.Set(math.degrees(yaw))

    def _cube(self, path, cx, cy, sx, sy, sz, color):
        from pxr import Gf, UsdGeom
        cube = UsdGeom.Cube.Define(self._stage(), path)
        cube.GetSizeAttr().Set(1.0)
        xf = UsdGeom.Xformable(cube)
        xf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, sz / 2))
        xf.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
        cube.GetDisplayColorAttr().Set([Gf.Vec3f(*color)])

    def _leatherback(self, path):
        """Reference the Leatherback and strip its physics so xformOps move the whole body
        (spawn_leatherback.md: 'The asset is not what it looks like')."""
        from isaacsim.storage.native import get_assets_root_path
        from pxr import Usd
        prim = self._stage().DefinePrim(path, "Xform")
        prim.GetReferences().AddReference(get_assets_root_path() + LEATHERBACK_URL)
        for p in Usd.PrimRange(prim):
            for schema in list(p.GetAppliedSchemas()):
                if any(k in schema for k in ("Physics", "Rigid", "Articulation", "Joint")):
                    p.RemoveAppliedSchema(schema)
        return prim

    # ------------------------------------------------------------------ lifecycle
    def reset(self, scene_cfg: dict, seed: int = 0) -> None:
        super().reset(scene_cfg, seed)
        from pxr import UsdGeom
        stage = self._stage()
        if stage.GetPrimAtPath(ROOT).IsValid():
            stage.RemovePrim(ROOT)
        UsdGeom.Xform.Define(stage, ROOT)
        W, H = scene_cfg["W"], scene_cfg["H"]
        self._cube(f"{ROOT}/floor", W / 2, H / 2, W + 2, H + 2, 0.02, (0.55, 0.55, 0.55))
        lo, hi = scene_cfg["road_lo"], scene_cfg["road_hi"]
        self._cube(f"{ROOT}/wall_lo", W / 2, lo / 2, W, lo, WALL_H, (0.35, 0.3, 0.25))
        self._cube(f"{ROOT}/wall_hi", W / 2, (hi + H) / 2, W, H - hi, WALL_H, (0.35, 0.3, 0.25))
        for k, b in enumerate(scene_cfg["boxes"]):
            self._cube(f"{ROOT}/box_{k}", b["x"] + b["w"] / 2, b["y"] + b["h"] / 2, b["w"], b["h"], BOX_H,
                       (0.8, 0.45, 0.1))
        self._leatherback(self._ego_path)
        self._actor_paths = []
        for a in scene_cfg["actors"]:
            path = f"{ROOT}/actor_{a['id']}"
            if a["kind"] == "vehicle":
                self._leatherback(path)
            else:
                cap = UsdGeom.Capsule.Define(stage, path)
                cap.GetRadiusAttr().Set(0.25)
                cap.GetHeightAttr().Set(PED_H - 0.5)
                cap.GetAxisAttr().Set("Z")
            self._actor_paths.append(path)
        self._camera = None
        self._sync_usd()

    def _sync_usd(self) -> None:
        """Push the current ego and actor poses (ground truth at self.t) to the stage."""
        e = self.ego
        self._set_pose(self._ego_path, e.x, e.y, e.yaw)
        for k, path in enumerate(self._actor_paths):
            tr = self.gt[k]
            i = min(int(round(self.t / 0.1)), len(tr) - 1)
            _, x, y, yaw = tr[i]
            z = PED_H / 2 if self.actor_kinds[k] == "pedestrian" else 0.0
            self._set_pose(path, float(x), float(y), float(yaw), z)

    # ------------------------------------------------------------------ stepping (same logic + USD sync)
    def execute(self, cand, duration_s: float) -> None:
        super().execute(cand, duration_s)
        self._sync_usd()

    def apply_control(self, steer: float, speed: float, dt: float = 0.05) -> None:
        super().apply_control(steer, speed, dt)
        self._sync_usd()

    # ------------------------------------------------------------------ camera
    def render_camera(self) -> Optional[str]:
        """Render the onboard camera at the current pose; returns the saved PNG path."""
        import imageio
        import omni.kit.app
        if self._camera is None:
            from isaacsim.sensors.camera import Camera
            self._camera = Camera(prim_path=f"{self._ego_path}/{CAMERA_REL}", resolution=CAMERA_RESOLUTION)
            self._camera.initialize()
        app = omni.kit.app.get_app()
        rgba = None
        for _ in range(RENDER_SETTLE_TICKS):        # no early break: the buffer holds the previous frame
            app.update()
            rgba = self._camera.get_rgba()
        if rgba is None or rgba.size == 0:
            raise RuntimeError("isaac_bridge: camera returned no frame")
        os.makedirs(self.frames_dir, exist_ok=True)
        path = os.path.join(self.frames_dir, f"s{self.seed}_t{self.t:06.2f}.png")
        imageio.imwrite(path, np.asarray(rgba)[..., :3])
        return path

    def observe(self):
        obs, priv = super().observe()
        if self.render_every_observe:
            p = self.render_camera()
            obs.rgb_paths = [p]
            obs.rgb_times = [self.t]
        return obs, priv
