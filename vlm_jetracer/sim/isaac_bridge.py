"""Isaac Sim backend: the kinematic simulator + a rendered 3D scene and the onboard camera.

LIVE STATUS (2026-12-09): live-tested in Isaac Sim 6.0 (PhysX, headless standalone via
scripts/isaac_run.py). Kinematic mode passes scripts/isaac_bridge_smoke.py and runs data/collect.py
with sim: isaac; physics mode drives the articulation (USD drive targets reach PhysX). The 3D look
(textures, people, lights, per-scene domain randomisation) lives in sim/isaac_scene_assets.py.
See docs/isaac_bridge.md.

IsaacBridge SUBCLASSES KinematicSim: actor scripts, true futures, observe(), contact checks, goal
and done() are the Python simulator's. Two modes (constructor argument `mode`):

  "kinematic" (default; data collection semantics identical to KinematicSim)
      The ego follows its candidate exactly (KinematicSim.execute); the bridge writes the ego and
      actor poses straight into USD xformOps. The ego Leatherback has its physics schemas stripped
      and its Joints scope deactivated, so the xformOps move the whole body (spawn_leatherback.md).
  "physics"
      The ego Leatherback keeps its PhysX articulation. execute() runs control/path_tracker's pure
      pursuit every control_dt, turns (steer, speed) into Ackermann wheel-steer angles and wheel
      spin rates, writes them as USD joint-drive targets, steps PhysX (SimulationManager.step, on
      a FROZEN timeline) and reads the chassis pose back, so self.ego (and so observe(), contact
      checks and at_goal()) is where the car really is. Wheel / steering joint signs are found by
      a short self-calibration drive on the first physics reset (cached per process).

Both modes: actors are kinematic (pedestrians = posed Isaac People characters, capsule fallback;
vehicles = stripped Leatherbacks) and have no colliders, so they never push the ego; contact is the
KinematicSim check. observe() renders the persistent camera /World/vlm_camera (Camera_Left's
intrinsics and mounting, placed from the ego pose; 640x480, a fresh Replicator frame) and returns the
PNG path in Observation.rgb_paths with rgb_times = [decision time]; a depth PNG is saved next to it.

Frames: the ego state (x, y) is the REAR AXLE (common/types.EgoState). The Leatherback root origin
is 0.17 m ahead of the rear axle (asset: rear wheels at x=-0.17, front at +0.15), so the root is
placed at rear_axle + 0.17 * heading. Actor (x, y) is the actor centre.

Must run inside Isaac Sim's Python; rendering needs a standalone SimulationApp (scripts/isaac_run.py:
inside the Kit GUI Replicator refuses synchronous steps). All
Isaac imports are inside methods, so this module imports fine without Isaac (tests mock them).
Physics mode needs the PhysX engine (not "newton") and a stopped/paused timeline.
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..common.types import EgoState
from .kinematic_sim import KinematicSim
from .scene_generator import PED_RADIUS

ROOT = "/World/vlm_scene"
PHYSICS_SCENE = "/World/PhysicsScene"
LEATHERBACK_URL = "/Isaac/Robots/NVIDIA/Leatherback/leatherback.usd"
CAMERA_REL = "Rigid_Bodies/Chassis/Camera_Left"       # forward onboard camera (camera_capture.py)
CHASSIS_REL = "Rigid_Bodies/Chassis"
CAMERA_RESOLUTION = (640, 480)
RENDER_SETTLE_TICKS = 60                             # GUI fallback only: app updates per frame (no early break)
CAMERA_PATH = "/World/vlm_camera"                    # persistent render camera (outside ROOT, survives resets)
RENDER_SUBFRAMES = 8                                 # RTX subframes per rendered frame (removes teleport ghosting)
CHAR_YAW_OFFSET = math.pi / 2                        # Isaac People characters face their local -Y (checked live)
WALL_H, BOX_H, PED_H = 0.5, 0.5, 1.7
FLOOR_T = 0.1                                        # floor slab thickness; its TOP is at z = 0

# Leatherback geometry, read from leatherback.usd (Isaac 6.0 assets, root frame, metres):
LB_ROOT_FROM_REAR_AXLE = 0.17      # rear wheel centres x = -0.17, front x = +0.15 (wheelbase 0.32)
LB_BBOX_CENTER_X = -0.010          # body bbox x = [-0.222, 0.202]: centre 1 cm behind the root
LB_TRACK = 0.2416                  # wheel centres y = +-0.1208
LB_WHEEL_RADIUS = 0.052
LB_SPAWN_Z = 0.01                  # physics spawn height (wheel bottoms at root z ~ -0.003)
# Camera_Left extrinsics in the root frame (looks along +x, up +z) and intrinsics (USD camera).
CAM_POS_IN_ROOT = (0.1214, 0.04, 0.2128)
CAM_FOCAL_MM, CAM_HAPERTURE_MM = 18.1476, 20.955

# Joint names under <ego>/Joints (all angular drives; USD units: degrees, degrees/s).
STEER_JOINTS = ("Knuckle__Upright__Front_Left", "Knuckle__Upright__Front_Right")   # position drives
WHEEL_JOINTS = ("Wheel__Upright__Rear_Left", "Wheel__Upright__Rear_Right",           # velocity drives
                "Wheel__Knuckle__Front_Left", "Wheel__Knuckle__Front_Right")       # (front ones too:
# they are velocity drives with damping 1e8, so leaving them at 0 deg/s would brake the car)
STEER_TARGET_ATTR = "drive:angular:physics:targetPosition"
WHEEL_TARGET_ATTR = "drive:angular:physics:targetVelocity"

MODES = ("kinematic", "physics")
_RENDER: Dict[str, object] = {}                       # process-wide: stage id, render product, annotator
_CALIBRATED_SIGNS: Dict[str, int] = {}               # process-wide cache: {"wheel": +-1, "steer": +-1}


# ---------------------------------------------------------------------------- pure helpers (no Isaac)
def root_pose_from_rear_axle(x: float, y: float, yaw: float) -> Tuple[float, float, float]:
    """Leatherback root (asset origin) pose for an ego state given at the rear axle."""
    return x + LB_ROOT_FROM_REAR_AXLE * math.cos(yaw), y + LB_ROOT_FROM_REAR_AXLE * math.sin(yaw), yaw


def rear_axle_from_root_pose(x: float, y: float, yaw: float) -> Tuple[float, float, float]:
    return x - LB_ROOT_FROM_REAR_AXLE * math.cos(yaw), y - LB_ROOT_FROM_REAR_AXLE * math.sin(yaw), yaw


def actor_root_pose(kind: str, x: float, y: float, yaw: float) -> Tuple[float, float, float, float]:
    """(x, y, z, yaw) of an actor prim whose footprint is centred at (x, y)."""
    if kind == "pedestrian":
        return x, y, PED_H / 2, yaw
    return x - LB_BBOX_CENTER_X * math.cos(yaw), y - LB_BBOX_CENTER_X * math.sin(yaw), 0.0, yaw


def se2_compose(a, b):
    """a * b for planar poses (x, y, yaw)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], _wrap(a[2] + b[2]))


def se2_inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2])


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_quat_wxyz(w: float, x: float, y: float, z: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def tilt_from_quat_wxyz(w: float, x: float, y: float, z: float) -> float:
    """Angle [rad] between the body's up axis and world up (0 = level, pi = upside down)."""
    up_z = 1.0 - 2.0 * (x * x + y * y)
    return math.acos(max(-1.0, min(1.0, up_z)))


def ackermann_targets(steer: float, speed: float, wheelbase: float, track: float,
                      wheel_radius: float) -> Tuple[Tuple[float, float], Tuple[float, float, float, float]]:
    """Bicycle (steer [rad, + left], speed [m/s] at the rear axle) -> per-wheel commands.

    Returns ((left_steer, right_steer) [rad, + left],
             (rear_left, rear_right, front_left, front_right) wheel spin [rad/s, + forward]).
    Each wheel turns about the same instantaneous centre, so the inner wheel steers more and
    the outer wheels spin faster."""
    w_mid = speed / wheel_radius
    if abs(steer) < 1e-6:
        return (0.0, 0.0), (w_mid, w_mid, w_mid, w_mid)
    R = wheelbase / math.tan(steer)                  # signed: > 0 turning left (centre on +y)
    h = track / 2
    left = math.atan(wheelbase / (R - h))
    right = math.atan(wheelbase / (R + h))
    r_rl, r_rr = abs(R - h), abs(R + h)
    r_fl, r_fr = math.hypot(R - h, wheelbase), math.hypot(R + h, wheelbase)
    k = w_mid / abs(R)
    return (left, right), (k * r_rl, k * r_rr, k * r_fl, k * r_fr)


def camera_intrinsics(resolution=CAMERA_RESOLUTION, focal_mm=CAM_FOCAL_MM, haperture_mm=CAM_HAPERTURE_MM):
    """3x3 pinhole K for the onboard camera (square pixels: Isaac derives the vertical aperture
    from the horizontal one and the aspect ratio)."""
    w, h = resolution
    f = w * focal_mm / haperture_mm
    return np.array([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])


def camera_to_world(x: float, y: float, yaw: float, dz: float = 0.0) -> np.ndarray:
    """4x4 camera-to-world of the onboard camera for an ego REAR-AXLE pose (x, y, yaw), USD camera
    convention (looks along -Z, +Y up, +X right). Camera = Leatherback root + CAM_POS_IN_ROOT,
    level, looking along the heading; dz = per-scene height jitter."""
    rx, ry, ryaw = root_pose_from_rear_axle(x, y, yaw)
    c, s = math.cos(ryaw), math.sin(ryaw)
    px, py, pz = CAM_POS_IN_ROOT
    M = np.eye(4)
    M[:3, 0] = (s, -c, 0.0)          # image right = vehicle right
    M[:3, 1] = (0.0, 0.0, 1.0)       # image up = world up
    M[:3, 2] = (-c, -s, 0.0)         # -Z = forward
    M[:3, 3] = (rx + c * px - s * py, ry + s * px + c * py, pz + dz)
    return M


def depth_path_for(rgb_path: str) -> str:
    """The depth image saved next to a camera frame: s<seed>_t<t>.png -> s<seed>_t<t>.depth.png."""
    return rgb_path[:-4] + ".depth.png" if rgb_path.endswith(".png") else rgb_path + ".depth.png"


def depth_to_png16(depth_m: np.ndarray) -> np.ndarray:
    """Distance to the image plane [m] -> uint16 millimetres (0 = no hit / beyond 65.5 m)."""
    d = np.nan_to_num(np.asarray(depth_m, np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    d = np.where((d > 0) & (d < 65.535), d * 1000.0, 0.0)
    return np.round(d).astype(np.uint16)


def load_depth_png16(path: str) -> np.ndarray:
    """uint16 mm PNG -> float32 metres, with 0 (no hit) mapped to +inf."""
    from PIL import Image
    d = np.asarray(Image.open(path)).astype(np.float32) / 1000.0
    d[d <= 0] = np.inf
    return d


def lateral_errors(xy: Sequence[Tuple[float, float]], path_xy: Sequence[Tuple[float, float]]) -> np.ndarray:
    """Distance from each driven point to the commanded polyline (for tracking-error reports)."""
    P = np.asarray(path_xy, float)
    out = []
    for px, py in xy:
        if len(P) == 1:
            out.append(math.hypot(px - P[0, 0], py - P[0, 1]))
            continue
        a, b = P[:-1], P[1:]
        ab = b - a
        L2 = np.maximum((ab ** 2).sum(1), 1e-12)
        f = np.clip(((px - a[:, 0]) * ab[:, 0] + (py - a[:, 1]) * ab[:, 1]) / L2, 0.0, 1.0)
        q = a + f[:, None] * ab
        out.append(float(np.min(np.hypot(q[:, 0] - px, q[:, 1] - py))))
    return np.array(out)


# ---------------------------------------------------------------------------- the bridge
class IsaacBridge(KinematicSim):
    def __init__(self, params, frames_dir: str, episode_s: float = 30.0, history_s: float = 1.0,
                 future_s: float = 15.0, render_every_observe: bool = True, mode: str = "kinematic",
                 physics_dt: float = 1.0 / 120.0, control_dt: float = 0.05, lookahead_m: float = 0.4,
                 wheel_sign: Optional[int] = None, steer_sign: Optional[int] = None,
                 max_tilt_rad: float = 0.6, save_depth: bool = True):
        super().__init__(params, episode_s, history_s, future_s)
        if mode not in MODES:
            raise ValueError(f"IsaacBridge: mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.frames_dir = frames_dir
        self.render_every_observe = render_every_observe
        self.save_depth = save_depth              # also write <frame>.depth.png (uint16 mm, for overlay occlusion)
        self.physics_dt = physics_dt
        self.control_dt = control_dt
        self.lookahead_m = lookahead_m
        self.max_tilt_rad = max_tilt_rad          # physics: chassis tilt beyond this = flipped
        self._signs = dict(_CALIBRATED_SIGNS)
        if wheel_sign is not None:
            self._signs["wheel"] = int(wheel_sign)
        if steer_sign is not None:
            self._signs["steer"] = int(steer_sign)
        self._camera = None
        self._ego_path = f"{ROOT}/ego"
        self._actor_paths: List[str] = []
        self._tracker = None
        self._cand = None
        self._steer_cmd = 0.0
        self._steer_neutral_deg = (0.0, 0.0)
        self._read_offset = (0.0, 0.0, 0.0)       # physics: reported chassis frame relative to the root
        self.flipped = False                      # physics: chassis tilted past max_tilt_rad
        self.wall_contacts = 0                    # physics: control steps with the footprint in a wall/box
        self.trace: List[Tuple[float, float, float, float, float]] = []   # physics: (t, x, y, yaw, v)

    # ------------------------------------------------------------------ USD helpers
    @staticmethod
    def _stage():
        import omni.usd
        return omni.usd.get_context().get_stage()

    @staticmethod
    def _set_pose(prim_path: str, x: float, y: float, yaw: float, z: float = 0.0) -> None:
        """Write translate + rotation xformOps directly (camera_capture._set_ego_pose_kinematic).
        The Leatherback root has translate / orient(quatd) / scale(0.01) ops; capsules get
        translate / rotateZ."""
        from pxr import Gf, UsdGeom
        prim = IsaacBridge._stage().GetPrimAtPath(prim_path)
        if not prim.IsValid():
            raise RuntimeError(f"isaac_bridge: no prim at {prim_path}")
        xf = UsdGeom.Xformable(prim)
        ops = {op.GetOpType(): op for op in xf.GetOrderedXformOps()}
        t = ops.get(UsdGeom.XformOp.TypeTranslate) or xf.AddTranslateOp()
        t.Set(Gf.Vec3d(x, y, z))
        if UsdGeom.XformOp.TypeOrient in ops:
            op = ops[UsdGeom.XformOp.TypeOrient]
            h = yaw / 2
            quat = Gf.Quatf if op.GetTypeName() == "quatf" else Gf.Quatd   # precision varies per asset
            op.Set(quat(math.cos(h), 0, 0, math.sin(h)))
            return
        r = ops.get(UsdGeom.XformOp.TypeRotateZ) or xf.AddRotateZOp()
        r.Set(math.degrees(yaw))

    def _cube(self, path, cx, cy, cz, sx, sy, sz, color, collide=False):
        from pxr import Gf, UsdGeom, UsdPhysics
        cube = UsdGeom.Cube.Define(self._stage(), path)
        cube.GetSizeAttr().Set(1.0)
        xf = UsdGeom.Xformable(cube)
        xf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, cz))
        xf.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
        cube.GetDisplayColorAttr().Set([Gf.Vec3f(*color)])
        if collide:
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

    def _leatherback(self, path, keep_physics: bool = False):
        """Reference the Leatherback. Kinematic use: strip every physics schema and deactivate the
        Joints scope so xformOps on the root move the whole body (spawn_leatherback.md)."""
        from isaacsim.storage.native import get_assets_root_path
        from pxr import Usd
        root = get_assets_root_path()
        if not root:
            raise RuntimeError("isaac_bridge: get_assets_root_path() returned nothing (assets not reachable)")
        prim = self._stage().DefinePrim(path, "Xform")
        prim.GetReferences().AddReference(root + LEATHERBACK_URL)
        if not keep_physics:
            for p in Usd.PrimRange(prim):
                for schema in list(p.GetAppliedSchemas()):
                    if any(k in schema for k in ("Physics", "Physx", "Rigid", "Articulation", "Joint")):
                        p.RemoveAppliedSchema(schema)
            joints = self._stage().GetPrimAtPath(f"{path}/Joints")
            if joints.IsValid():
                joints.SetActive(False)   # typed joint prims would join non-rigid bodies otherwise
        return prim

    def _ensure_physics_scene(self) -> None:
        from pxr import Gf, UsdPhysics
        stage = self._stage()
        if any(p.IsA(UsdPhysics.Scene) for p in stage.Traverse()):
            return
        scene = UsdPhysics.Scene.Define(stage, PHYSICS_SCENE)
        scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0, 0, -1))
        scene.CreateGravityMagnitudeAttr().Set(9.81)

    # ------------------------------------------------------------------ lifecycle
    def reset(self, scene_cfg: dict, seed: int = 0) -> None:
        super().reset(scene_cfg, seed)
        self.flipped = False
        self.wall_contacts = 0
        self.trace = []
        self._steer_cmd = 0.0
        from .isaac_scene_assets import sample_style
        self.style = sample_style(seed, scene_cfg)   # per-scene domain randomisation (seeded)
        self._build_scene(scene_cfg)
        if self.mode == "physics":
            self._physics_start()
            if "wheel" not in self._signs or "steer" not in self._signs:
                self._calibrate_signs()
                super().reset(scene_cfg, seed)     # forget the calibration drive
                self.flipped = False
                self._build_scene(scene_cfg)       # fresh car at the start pose
                self._physics_start()
            self.ego_history = [self.ego]          # the settled pose replaces the nominal start
            from ..control.path_tracker import PathTracker
            self._tracker = PathTracker(self.params, lookahead_m=self.lookahead_m, dt=self.control_dt)
            self._tracker.reset(0.0)
            self._cand = None
            self._record_trace()
        else:
            self._sync_usd()

    def _destroy_camera(self) -> None:
        """Legacy (isaacsim Camera); the persistent render camera is never destroyed."""
        if self._camera is not None:
            try:
                self._camera.destroy()             # detach the render product before its prim goes
            except Exception as exc:               # noqa: BLE001 - best effort cleanup
                print(f"isaac_bridge: camera.destroy() failed ({exc})")
        self._camera = None

    def _build_scene(self, scene_cfg: dict) -> None:
        """Rebuild /World/vlm_scene: textured road / sidewalks / walls / boxes / lights
        (isaac_scene_assets, styled by self.style), the ego, and the actors."""
        from pxr import UsdGeom
        from . import isaac_scene_assets as sa
        stage = self._stage()
        if stage is None:
            raise RuntimeError("isaac_bridge: no USD stage open")
        self._destroy_camera()
        if stage.GetPrimAtPath(ROOT).IsValid():
            stage.RemovePrim(ROOT)
        UsdGeom.Xform.Define(stage, ROOT)
        phys = self.mode == "physics"
        if phys:
            self._ensure_physics_scene()
        style = getattr(self, "style", None) or sa.sample_style(self.seed, scene_cfg)
        self.style = style
        sa.build_static(stage, ROOT, scene_cfg, style, collide=phys)
        self._leatherback(self._ego_path, keep_physics=phys)
        rx, ry, ryaw = root_pose_from_rear_axle(self.ego.x, self.ego.y, self.ego.yaw)
        self._set_pose(self._ego_path, rx, ry, ryaw, LB_SPAWN_Z if phys else 0.0)
        self._actor_paths = []
        self._person_info = {}
        for k, a in enumerate(scene_cfg["actors"]):
            path = f"{ROOT}/actor_{a['id']}"
            if a["kind"] == "vehicle":
                self._leatherback(path)
            else:
                info = None
                person = style.get("people", {}).get(a["id"])
                if person is not None:
                    try:
                        info = sa.build_person(stage, path, person, self._assets_root())
                    except Exception as exc:  # noqa: BLE001 - fall back to a capsule, keep collecting
                        print(f"isaac_bridge: character for {a['id']} failed ({exc}); using a capsule")
                        if stage.GetPrimAtPath(path).IsValid():
                            stage.RemovePrim(path)
                        info = None
                if info is None:
                    cap = UsdGeom.Capsule.Define(stage, path)
                    cap.GetRadiusAttr().Set(PED_RADIUS)
                    cap.GetHeightAttr().Set(PED_H - 2 * PED_RADIUS)
                    cap.GetAxisAttr().Set("Z")
                    cap.GetDisplayColorAttr().Set([(0.15, 0.35, 0.8)])
                else:
                    self._person_info[k] = info
            self._actor_paths.append(path)

    @staticmethod
    def _assets_root() -> str:
        from isaacsim.storage.native import get_assets_root_path
        root = get_assets_root_path()
        if not root:
            raise RuntimeError("isaac_bridge: get_assets_root_path() returned nothing (assets not reachable)")
        return root

    def _actor_index(self) -> int:
        return int(round(self.t / 0.1))

    def actor_target_pose(self, k: int, x: float, y: float, yaw: float) -> Tuple[float, float, float, float]:
        """(x, y, z, yaw) written to actor k's prim for its footprint centre (x, y) and heading.
        Characters stand on the ground: on the kerb height while on a sidewalk band."""
        if k in getattr(self, "_person_info", {}):
            sc = self.scene
            on_walk = y < sc["road_lo"] or y > sc["road_hi"]
            z = self.style["kerb_h"] if on_walk else 0.0
            return x, y, z, yaw + CHAR_YAW_OFFSET
        return actor_root_pose(self.actor_kinds[k], x, y, yaw)

    def _sync_actors(self) -> None:
        i_now = self._actor_index()
        people = getattr(self, "_person_info", {})
        for k, path in enumerate(self._actor_paths):
            tr = self.gt[k]
            i = min(i_now, len(tr) - 1)
            _, x, y, yaw = tr[i]
            ax, ay, az, ayaw = self.actor_target_pose(k, float(x), float(y), float(yaw))
            self._set_pose(path, ax, ay, ayaw, az)
            if k in people:
                j = min(i + 1, len(tr) - 1)
                moving = j > i and math.hypot(tr[j][1] - tr[i][1], tr[j][2] - tr[i][2]) > 1e-4
                from .isaac_scene_assets import set_person_pose
                set_person_pose(self._stage(), people[k], moving, self.t)

    def _sync_usd(self) -> None:
        """Push the current ego (kinematic mode only) and actor poses at self.t to the stage."""
        if self.mode == "kinematic":
            rx, ry, ryaw = root_pose_from_rear_axle(self.ego.x, self.ego.y, self.ego.yaw)
            self._set_pose(self._ego_path, rx, ry, ryaw)
        self._sync_actors()

    # ------------------------------------------------------------------ stepping
    def execute(self, cand, duration_s: float) -> None:
        if self.mode == "kinematic":
            super().execute(cand, duration_s)
            self._sync_usd()
            return
        if cand is not self._cand:
            # PathTracker keys its progress on id(points); a freed list's id can be reused by the
            # next candidate, so reset explicitly and keep a reference to the current one.
            self._tracker.reset(self.ego.v)
            self._cand = cand
        t_end = self.t + duration_s
        while self.t < t_end - 1e-9 and not self.flipped:
            dt = min(self.control_dt, t_end - self.t)
            steer, speed = self._tracker.command(self.ego, cand.points)
            self._physics_control(steer, speed, dt)

    def apply_control(self, steer: float, speed: float, dt: float = 0.05) -> None:
        if self.mode == "kinematic":
            super().apply_control(steer, speed, dt)
            self._sync_usd()
        else:
            self._physics_control(steer, speed, dt)

    # ------------------------------------------------------------------ physics mode
    def _physics_start(self) -> None:
        """(Re)initialise PhysX for the freshly built stage, then measure where PhysX reports the
        chassis relative to the root pose we spawned (any constant body-frame offset)."""
        import omni.timeline
        from isaacsim.core.simulation_manager import SimulationManager
        if omni.timeline.get_timeline_interface().is_playing():
            raise RuntimeError("isaac_bridge physics mode: stop/pause the timeline first (step-only)")
        engine = "unknown"
        try:
            engine = SimulationManager.get_active_physics_engine()
        except Exception:  # noqa: BLE001
            pass
        if engine == "newton":
            raise RuntimeError("isaac_bridge physics mode needs PhysX; this Isaac runs 'newton' "
                               "(joint drives don't converge there). Start isaac-sim.sh.")
        try:
            SimulationManager._cleanup_stale_physics_scenes()
        except Exception:  # noqa: BLE001
            pass
        # The physics tensor view only rebuilds on timeline STOP; we just replaced the stage
        # contents, so invalidate it and force a re-warmup (same as the MCP server's refresh).
        for attr in ("_physics_sim_view", "_physics_sim_view__warp"):
            view = getattr(SimulationManager, attr, None)
            if view is not None:
                try:
                    view.invalidate()
                except Exception:  # noqa: BLE001
                    pass
                setattr(SimulationManager, attr, None)
        if hasattr(SimulationManager, "_simulation_view_created"):
            SimulationManager._simulation_view_created = False
        if hasattr(SimulationManager, "_warmup_needed"):
            SimulationManager._warmup_needed = True
        SimulationManager.setup_simulation(dt=self.physics_dt)
        SimulationManager.initialize_physics()
        self._steer_neutral_deg = tuple(self._joint_attr(j, STEER_TARGET_ATTR).Get() or 0.0
                                        for j in STEER_JOINTS)
        self._write_drive(0.0, 0.0)
        self._step_physics(1)
        rx, ry, ryaw = root_pose_from_rear_axle(self.ego.x, self.ego.y, self.ego.yaw)
        raw = self._read_chassis_raw()
        self._read_offset = se2_compose(se2_inverse((rx, ry, ryaw)), raw[:3])
        self._physics_settle(0.3)

    def _physics_settle(self, seconds: float) -> None:
        self._write_drive(0.0, 0.0)
        self._step_physics(max(1, int(round(seconds / self.physics_dt))))
        self._read_back(0.0, self.ego.t)

    def _joint_attr(self, joint: str, attr: str):
        prim = self._stage().GetPrimAtPath(f"{self._ego_path}/Joints/{joint}")
        if not prim.IsValid():
            raise RuntimeError(f"isaac_bridge: joint {joint} not found under {self._ego_path}/Joints")
        a = prim.GetAttribute(attr)
        if not a.IsValid():
            raise RuntimeError(f"isaac_bridge: {joint} has no {attr}")
        return a

    def _write_drive(self, steer: float, speed: float, signs: Optional[Dict[str, int]] = None) -> None:
        """Bicycle command -> USD drive targets (degrees, degrees/s)."""
        sg = signs or self._signs
        (sl, sr), wheels = ackermann_targets(steer, speed, self.params.wheelbase_m, LB_TRACK, LB_WHEEL_RADIUS)
        for joint, ang, neutral in zip(STEER_JOINTS, (sl, sr), self._steer_neutral_deg):
            self._joint_attr(joint, STEER_TARGET_ATTR).Set(float(neutral + sg.get("steer", 1) * math.degrees(ang)))
        for joint, w in zip(WHEEL_JOINTS, wheels):
            self._joint_attr(joint, WHEEL_TARGET_ATTR).Set(float(sg.get("wheel", 1) * math.degrees(w)))

    def _step_physics(self, n: int) -> None:
        try:
            from isaacsim.core.simulation_manager import SimulationManager
            SimulationManager.step(steps=n)
            return
        except (ImportError, AttributeError, TypeError):
            pass
        from omni.physx import get_physx_simulation_interface   # fallback: raw PhysX stepping
        sim = get_physx_simulation_interface()
        for _ in range(n):
            sim.simulate(self.physics_dt, 0.0)
            sim.fetch_results()

    def _read_chassis_raw(self) -> Tuple[float, float, float, float]:
        """(x, y, yaw, tilt) of the chassis body as PhysX reports it (USD fallback: on PhysX the
        simulated transforms are written back to USD)."""
        path = f"{self._ego_path}/{CHASSIS_REL}"
        try:
            from omni.physx import get_physx_interface
            tr = get_physx_interface().get_rigidbody_transformation(path)
            if tr and tr.get("ret_val", True):
                p, q = tr["position"], tr["rotation"]            # q = (x, y, z, w)
                return (float(p[0]), float(p[1]),
                        yaw_from_quat_wxyz(q[3], q[0], q[1], q[2]), tilt_from_quat_wxyz(q[3], q[0], q[1], q[2]))
        except Exception:  # noqa: BLE001 - fall through to USD
            pass
        from pxr import Gf, Usd, UsdGeom
        m = UsdGeom.Xformable(self._stage().GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        p = m.ExtractTranslation()
        fx, up = m.TransformDir(Gf.Vec3d(1, 0, 0)), m.TransformDir(Gf.Vec3d(0, 0, 1))
        upn = up.GetNormalized()
        return float(p[0]), float(p[1]), math.atan2(fx[1], fx[0]), math.acos(max(-1.0, min(1.0, upn[2])))

    def _read_back(self, steer: float, t: float) -> EgoState:
        """Physics pose -> rear-axle EgoState (speed = signed displacement along heading / dt)."""
        raw = self._read_chassis_raw()
        root = se2_compose(raw[:3], se2_inverse(self._read_offset))
        x, y, yaw = rear_axle_from_root_pose(*root)
        dt = t - self.ego.t
        v = 0.0
        if dt > 1e-9:
            v = ((x - self.ego.x) * math.cos(yaw) + (y - self.ego.y) * math.sin(yaw)) / dt
        if raw[3] > self.max_tilt_rad:
            self.flipped = True
            self.collided = True
        self.ego = EgoState(x, y, yaw, v=v, steer=steer, t=t)
        return self.ego

    def _physics_control(self, steer: float, speed: float, dt: float) -> None:
        """One control period: rate-limit steer, write drives, step PhysX, read back, check contact."""
        p = self.params
        steer = max(-p.max_steer_rad, min(p.max_steer_rad, steer))
        speed = max(-p.max_reverse_speed_mps, min(p.max_speed_mps, speed))
        ds = p.max_steer_rate_radps * dt
        self._steer_cmd = min(max(steer, self._steer_cmd - ds), self._steer_cmd + ds)
        self._write_drive(self._steer_cmd, speed)
        self._step_physics(max(1, int(round(dt / self.physics_dt))))
        self.t = self.ego.t + dt
        self._read_back(self._steer_cmd, self.t)
        self.ego_history.append(self.ego)
        self._record_trace()
        self._sync_actors()
        self._contact_checks()

    def _record_trace(self) -> None:
        e = self.ego
        self.trace.append((e.t, e.x, e.y, e.yaw, e.v))

    def _contact_checks(self) -> None:
        """Same rule as KinematicSim: actor contact while moving ends the episode; while stopped it
        is counted. Physics can also put the car into a wall (tracking error): counted."""
        from ..planning.hybrid_st_astar.collision import DynamicChecker, StaticChecker
        if not hasattr(self, "_exact"):
            self._exact = DynamicChecker(self._gt_as_predictions(), self.params, margin_m=0.0, time_margin_s=0.0)
        if not hasattr(self, "_static_exact") or self._static_exact[0] is not self.grid:
            self._static_exact = (self.grid, StaticChecker(self.grid, self.params, margin_m=0.0))
        e = self.ego
        if self._exact.min_separation(e.x, e.y, e.yaw, self.t) < 0:
            if abs(e.v) > 0.05:
                self.collided = True
            else:
                self.contacts_while_stopped += 1
        if not self._static_exact[1].is_free(e.x, e.y, e.yaw):
            self.wall_contacts += 1

    def _calibrate_signs(self) -> None:
        """Find the wheel-spin and steering joint signs with two short drives (cached per process).
        Requires a fresh car with ~1 m of free road ahead (true at every scene start)."""
        trial = {"wheel": 1, "steer": 1}
        x0, y0, yaw0 = self.ego.x, self.ego.y, self.ego.yaw
        self._write_drive(0.0, 0.3, trial)
        self._step_physics(int(round(0.6 / self.physics_dt)))
        e = self._read_back(0.0, self.ego.t + 0.6)
        d = (e.x - x0) * math.cos(yaw0) + (e.y - y0) * math.sin(yaw0)
        if abs(d) < 0.03:
            raise RuntimeError(f"isaac_bridge: Leatherback moved only {d:+.3f} m on a 0.3 m/s wheel command "
                               "(drives not applied? check get_joint_config / engine)")
        trial["wheel"] = 1 if d > 0 else -1
        yaw1 = e.yaw
        self._write_drive(0.3, 0.3, trial)
        self._step_physics(int(round(0.8 / self.physics_dt)))
        e = self._read_back(0.3, self.ego.t + 0.8)
        dyaw = _wrap(e.yaw - yaw1)
        if abs(dyaw) < 0.02:
            raise RuntimeError(f"isaac_bridge: steering test turned only {dyaw:+.3f} rad")
        trial["steer"] = 1 if dyaw > 0 else -1
        self._write_drive(0.0, 0.0, trial)
        self._signs.update(trial)
        _CALIBRATED_SIGNS.update(trial)
        print(f"isaac_bridge: calibrated joint signs {trial} (forward {d:+.3f} m, yaw {dyaw:+.3f} rad)")

    # ------------------------------------------------------------------ camera
    def camera_to_world_now(self) -> np.ndarray:
        """Expected 4x4 camera-to-world at the current ego pose (incl. the scene's height jitter)."""
        dz = float(getattr(self, "style", {}).get("camera_dz", 0.0)) if getattr(self, "style", None) else 0.0
        return camera_to_world(self.ego.x, self.ego.y, self.ego.yaw, dz)

    def _ensure_render_camera(self) -> None:
        """Persistent camera prim (CAMERA_PATH, outside ROOT) + one Replicator render product and
        rgb annotator per stage, cached for the whole process: scene resets never delete them, so
        nothing leaks and no Camera.destroy() is needed."""
        import omni.usd
        from pxr import Gf, UsdGeom
        stage = self._stage()
        if not stage.GetPrimAtPath(CAMERA_PATH).IsValid():
            cam = UsdGeom.Camera.Define(stage, CAMERA_PATH)
            w, h = CAMERA_RESOLUTION
            cam.CreateFocalLengthAttr(CAM_FOCAL_MM)
            cam.CreateHorizontalApertureAttr(CAM_HAPERTURE_MM)
            cam.CreateVerticalApertureAttr(CAM_HAPERTURE_MM * h / w)
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 200.0))
            UsdGeom.Xformable(cam).AddTransformOp()
        sid = omni.usd.get_context().get_stage_id()
        if _RENDER.get("stage") != sid or _RENDER.get("annot") is None:
            import omni.replicator.core as rep
            rp = rep.create.render_product(CAMERA_PATH, CAMERA_RESOLUTION)
            annot = rep.AnnotatorRegistry.get_annotator("rgb")
            annot.attach(rp)
            depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
            depth.attach(rp)
            _RENDER.update(stage=sid, rp=rp, annot=annot, depth=depth)

    def _place_camera(self) -> None:
        from pxr import Gf, UsdGeom
        M = self.camera_to_world_now()
        op = UsdGeom.Xformable(self._stage().GetPrimAtPath(CAMERA_PATH)).GetOrderedXformOps()[0]
        op.Set(Gf.Matrix4d(*M.T.flatten().tolist()))        # Gf matrices are row-vector convention

    def camera_extrinsics(self) -> np.ndarray:
        """4x4 camera-to-world (USD camera convention: looks along -Z, +Y up) of the render camera,
        read from the stage. The candidate overlay (vlm/rendering.render_camera_overlay) projects
        world points with K @ inv(this)[:3] after flipping Y and Z (OpenCV convention). Before the
        first render it returns the expected pose (camera_to_world_now)."""
        from pxr import Usd, UsdGeom
        prim = self._stage().GetPrimAtPath(CAMERA_PATH)
        if not prim.IsValid():
            return self.camera_to_world_now()
        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return np.array(m, dtype=float).T

    def render_camera(self) -> Optional[str]:
        """Render the camera at the CURRENT pose and save a PNG. Standalone (SimulationApp): a
        synchronous Replicator step renders a fresh frame (RENDER_SUBFRAMES RTX subframes, timeline
        not advanced). Inside the Kit GUI that call is refused, so it falls back to app updates
        (scripts/isaac_run.py is the supported way to collect)."""
        import imageio
        import omni.replicator.core as rep
        self._ensure_render_camera()
        self._place_camera()
        try:
            rep.orchestrator.step(rt_subframes=RENDER_SUBFRAMES, delta_time=0.0, pause_timeline=True)
        except Exception as exc:  # noqa: BLE001
            if "standalone" not in str(exc):
                raise
            import omni.kit.app
            app = omni.kit.app.get_app()
            for _ in range(RENDER_SETTLE_TICKS):
                app.update()
        rgba = _RENDER["annot"].get_data()
        if rgba is None or np.asarray(rgba).size == 0:
            raise RuntimeError("isaac_bridge: camera returned no frame (inside the Kit GUI use scripts/isaac_run.py)")
        os.makedirs(self.frames_dir, exist_ok=True)
        path = os.path.join(self.frames_dir, f"s{self.seed}_t{self.t:06.2f}.png")
        imageio.imwrite(path, np.asarray(rgba)[..., :3])
        if self.save_depth and _RENDER.get("depth") is not None:
            d = np.asarray(_RENDER["depth"].get_data(), dtype=np.float32)
            if d.size:
                imageio.imwrite(depth_path_for(path), depth_to_png16(d))
        return path

    def observe(self):
        obs, priv = super().observe()
        if self.render_every_observe:
            p = self.render_camera()
            obs.rgb_paths = [p]
            obs.rgb_times = [self.t]
        return obs, priv
