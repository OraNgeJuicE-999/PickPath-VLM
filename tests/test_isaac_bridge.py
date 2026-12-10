"""Isaac bridge logic WITHOUT Isaac: pure helpers + both modes with the Isaac calls faked.

Run from the repo root:  PYTHONPATH=. python3 -m pytest tests/test_isaac_bridge.py -v

Physics mode is tested against a fake "PhysX": a bicycle model driven by the USD joint-drive
targets the bridge writes (with deliberately INVERTED joint signs and a body-frame offset on the
reported chassis pose), so drive-target encoding, sign calibration, pose read-back, tracking and
contact checks are all exercised. Live behaviour is checked by scripts/isaac_bridge_smoke.py.
"""
import math
import subprocess
import sys
import types

import numpy as np
import pytest

from vlm_jetracer.common.types import Candidate, CandidateKind, EgoState, TrajectoryPoint
from vlm_jetracer.common.vehicle import VehicleParams
from vlm_jetracer.planning.candidate_generator import make_stop_candidate
from vlm_jetracer.sim import isaac_bridge as ib
from vlm_jetracer.sim.scene_generator import sample_scene

PARAMS = VehicleParams.from_yaml("configs/vehicle.yaml")


# --------------------------------------------------------------------------- import / helpers
def test_module_imports_without_isaac():
    code = ("import sys; import vlm_jetracer.sim.isaac_bridge as b; "
            "bad = [m for m in sys.modules if m.split('.')[0] in ('omni', 'pxr', 'isaacsim', 'carb')]; "
            "assert not bad, bad; print('ok')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "ok" in r.stdout


def test_root_rear_axle_roundtrip():
    for yaw in (0.0, 1.0, -2.5):
        rx, ry, ryaw = ib.root_pose_from_rear_axle(1.0, 2.0, yaw)
        assert math.hypot(rx - 1.0, ry - 2.0) == pytest.approx(ib.LB_ROOT_FROM_REAR_AXLE)
        assert ib.rear_axle_from_root_pose(rx, ry, ryaw) == pytest.approx((1.0, 2.0, yaw))


def test_se2_inverse_and_compose():
    a, b = (1.0, -2.0, 0.7), (0.3, 0.1, -1.2)
    assert ib.se2_compose(a, ib.se2_inverse(a)) == pytest.approx((0, 0, 0), abs=1e-12)
    ab = ib.se2_compose(a, b)
    assert ib.se2_compose(ib.se2_inverse(a), ab) == pytest.approx(b)


def test_quaternion_yaw_and_tilt():
    h = 0.4
    assert ib.yaw_from_quat_wxyz(math.cos(h), 0, 0, math.sin(h)) == pytest.approx(0.8)
    assert ib.tilt_from_quat_wxyz(math.cos(h), 0, 0, math.sin(h)) == pytest.approx(0.0, abs=1e-9)
    assert ib.tilt_from_quat_wxyz(0.0, 1.0, 0.0, 0.0) == pytest.approx(math.pi)    # upside down


def test_ackermann_targets():
    (l, r), w = ib.ackermann_targets(0.0, 0.52, 0.32, 0.24, 0.052)
    assert (l, r) == (0.0, 0.0) and w == pytest.approx((10.0,) * 4)
    (l, r), (rl, rr, fl, fr) = ib.ackermann_targets(0.3, 0.5, 0.32, 0.24, 0.052)
    assert l > 0.3 > r > 0                       # left turn: inner (left) wheel steers more
    assert rl < rr and fl < fr and fl > rl       # inner wheels slower, fronts faster than rears
    R = 0.32 / math.tan(0.3)
    assert 0.5 * (rl + rr) * 0.052 == pytest.approx(0.5, rel=1e-6)   # rear axle centre speed
    assert math.tan(l) == pytest.approx(0.32 / (R - 0.12))
    (l2, r2), _ = ib.ackermann_targets(-0.3, 0.5, 0.32, 0.24, 0.052)
    assert (l2, r2) == pytest.approx((-r, -l))  # mirror image


def test_camera_intrinsics():
    K = ib.camera_intrinsics()
    assert K[0, 0] == pytest.approx(640 * 18.1476 / 20.955) and K[0, 0] == K[1, 1]
    assert (K[0, 2], K[1, 2]) == (320, 240)


def test_lateral_errors():
    e = ib.lateral_errors([(0.5, 0.1), (2.0, -0.2), (-1.0, 0.0)], [(0, 0), (1, 0), (2, 0)])
    assert e == pytest.approx([0.1, 0.2, 1.0])


def test_bad_mode_rejected():
    with pytest.raises(ValueError):
        ib.IsaacBridge(PARAMS, "/tmp/x", mode="teleport")


# --------------------------------------------------------------------------- fakes
def scene(level=3, seed=11):
    return sample_scene(level, np.random.default_rng(seed))


def straight(ego: EgoState, length=2.0, v=0.5, dt=0.1):
    pts, t, s = [], ego.t, 0.0
    pts.append(TrajectoryPoint(ego.x, ego.y, ego.yaw, v, t, 0.0, 1))
    while s < length:
        s += v * dt
        t += dt
        pts.append(TrajectoryPoint(ego.x + s * math.cos(ego.yaw), ego.y + s * math.sin(ego.yaw), ego.yaw, v, t, 0.0, 1))
    return Candidate("straight", pts, kind=CandidateKind.OTHER)


def arc(ego: EgoState, radius=1.5, angle=1.0, v=0.5, dt=0.1):
    """Left arc starting tangent to the ego heading (curvature 1/1.5 < max 1/0.96)."""
    pts, t = [], ego.t
    cx, cy = ego.x - radius * math.sin(ego.yaw), ego.y + radius * math.cos(ego.yaw)
    n = int(radius * angle / (v * dt))
    for k in range(n + 1):
        a = angle * k / n
        th = ego.yaw + a
        pts.append(TrajectoryPoint(cx + radius * math.sin(th), cy - radius * math.cos(th), th, v, t + k * dt,
                                   math.atan(PARAMS.wheelbase_m / radius), 1))
    return Candidate("arc", pts, kind=CandidateKind.OTHER)


class FakeAttr:
    def __init__(self, v=0.0):
        self.v = v

    def Get(self):
        return self.v

    def Set(self, v):
        self.v = v


class KinematicFake(ib.IsaacBridge):
    """Isaac calls replaced by a dict of prim poses + a fake renderer."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.poses, self.builds, self.renders = {}, 0, []

    def _build_scene(self, scene_cfg):
        self.builds += 1
        self.poses = {self._ego_path: None}
        self._actor_paths = [f"{ib.ROOT}/actor_{a['id']}" for a in scene_cfg["actors"]]

    def _set_pose(self, path, x, y, yaw, z=0.0):
        self.poses[path] = (x, y, yaw, z)

    def render_camera(self):
        p = f"{self.frames_dir}/s{self.seed}_t{self.t:06.2f}.png"
        self.renders.append((self.t, self.ego))
        return p


class FakePhysicsBridge(ib.IsaacBridge):
    """Fake PhysX: the car is a bicycle model driven by the decoded drive targets. Joint signs
    are inverted relative to the bridge's trial signs, and the 'chassis' frame PhysX reports sits
    at an offset from the root, like a real body frame would."""
    TRUE_WHEEL, TRUE_STEER = -1, -1
    NEUTRAL = -2.919
    BODY_OFFSET = (-0.0106, 0.0, 0.0)

    def __init__(self, *a, slip=1.0, **k):
        super().__init__(*a, **k)
        self.slip = slip
        self.attrs = {}

    def _build_scene(self, scene_cfg):
        self._actor_paths = [f"{ib.ROOT}/actor_{a['id']}" for a in scene_cfg["actors"]]
        self.attrs = {(j, ib.STEER_TARGET_ATTR): FakeAttr(self.NEUTRAL) for j in ib.STEER_JOINTS}
        self.attrs.update({(j, ib.WHEEL_TARGET_ATTR): FakeAttr(0.0) for j in ib.WHEEL_JOINTS})
        self.root = ib.root_pose_from_rear_axle(self.ego.x, self.ego.y, self.ego.yaw)
        self.v_true = 0.0

    def _set_pose(self, path, x, y, yaw, z=0.0):
        pass

    def _joint_attr(self, joint, attr):
        return self.attrs[(joint, attr)]

    def _step_physics(self, n):
        steer_deg = np.mean([(self.attrs[(j, ib.STEER_TARGET_ATTR)].v - self.NEUTRAL) for j in ib.STEER_JOINTS])
        steer = self.TRUE_STEER * math.radians(steer_deg)
        w = np.mean([self.attrs[(j, ib.WHEEL_TARGET_ATTR)].v for j in ib.WHEEL_JOINTS[:2]])
        v_cmd = self.TRUE_WHEEL * math.radians(w) * ib.LB_WHEEL_RADIUS * self.slip
        dt = self.physics_dt
        for _ in range(n):
            self.v_true += max(-4 * dt, min(4 * dt, v_cmd - self.v_true))      # finite traction
            ax, ay, yaw = ib.rear_axle_from_root_pose(*self.root)
            ax += self.v_true * math.cos(yaw) * dt
            ay += self.v_true * math.sin(yaw) * dt
            yaw += self.v_true * math.tan(steer) / PARAMS.wheelbase_m * dt
            self.root = ib.root_pose_from_rear_axle(ax, ay, yaw)

    def _read_chassis_raw(self):
        x, y, yaw = ib.se2_compose(self.root, self.BODY_OFFSET)
        return x, y, yaw, 0.0


@pytest.fixture
def fake_isaac_modules(monkeypatch):
    """Minimal omni.timeline + isaacsim.core.simulation_manager so _physics_start runs."""
    timeline = types.SimpleNamespace(is_playing=lambda: False)
    omni = types.ModuleType("omni")
    omni_tl = types.ModuleType("omni.timeline")
    omni_tl.get_timeline_interface = lambda: timeline
    omni.timeline = omni_tl

    class SM:
        calls = []

        @classmethod
        def get_active_physics_engine(cls):
            return "physx"

        @classmethod
        def setup_simulation(cls, dt):
            cls.calls.append(("setup", dt))

        @classmethod
        def initialize_physics(cls):
            cls.calls.append(("init",))

    sm_mod = types.ModuleType("isaacsim.core.simulation_manager")
    sm_mod.SimulationManager = SM
    for name, mod in {"omni": omni, "omni.timeline": omni_tl, "isaacsim": types.ModuleType("isaacsim"),
                      "isaacsim.core": types.ModuleType("isaacsim.core"),
                      "isaacsim.core.simulation_manager": sm_mod}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(ib, "_CALIBRATED_SIGNS", {})
    return SM


# --------------------------------------------------------------------------- kinematic mode
def test_kinematic_mode_matches_kinematic_sim_and_syncs_usd(tmp_path):
    from vlm_jetracer.sim.kinematic_sim import KinematicSim
    sc = scene()
    br = KinematicFake(PARAMS, str(tmp_path))
    ref = KinematicSim(PARAMS)
    br.reset(sc, 5)
    ref.reset(sc, 5)
    assert br.mode == "kinematic"
    for _ in range(3):
        obs, priv = br.observe()
        obs_ref, _ = ref.observe()
        assert obs.rgb_paths == [f"{tmp_path}/s5_t{br.t:06.2f}.png"] and obs.rgb_times == [br.t]
        assert obs.ego == obs_ref.ego and obs_ref.rgb_paths == []
        cand = straight(obs.ego, length=1.0)
        br.execute(cand, 1.0)
        ref.execute(cand, 1.0)
        e = br.ego
        assert (e.x, e.y, e.yaw) == (ref.ego.x, ref.ego.y, ref.ego.yaw)
        rx, ry, ryaw, rz = br.poses[br._ego_path]
        assert (rx, ry, ryaw) == pytest.approx(ib.root_pose_from_rear_axle(e.x, e.y, e.yaw)) and rz == 0
        for k, path in enumerate(br._actor_paths):
            row = br.gt[k][int(round(br.t / 0.1))]
            x, y, z, yaw = ib.actor_root_pose(br.actor_kinds[k], row[1], row[2], row[3])
            assert br.poses[path] == pytest.approx((x, y, yaw, z))
    assert br.collided == ref.collided


def test_kinematic_reset_rebuilds_and_clears_actor_list(tmp_path):
    br = KinematicFake(PARAMS, str(tmp_path))
    br.reset(scene(3, 11), 1)
    first = list(br._actor_paths)
    br.reset(scene(0, 2), 2)                       # level 0: no actors
    assert br.builds == 2 and br._actor_paths == [] and first
    assert set(br.poses) == {br._ego_path}


def test_render_every_observe_off(tmp_path):
    br = KinematicFake(PARAMS, str(tmp_path), render_every_observe=False)
    br.reset(scene(), 0)
    obs, _ = br.observe()
    assert obs.rgb_paths == [] and br.renders == []


# --------------------------------------------------------------------------- physics mode
def _physics_bridge(tmp_path, **k):
    sc = scene(0, 3)                              # static boxes only
    br = FakePhysicsBridge(PARAMS, str(tmp_path), mode="physics", **k)
    br.reset(sc, 0)
    return br


def test_physics_calibrates_inverted_signs(tmp_path, fake_isaac_modules):
    br = _physics_bridge(tmp_path)
    assert br._signs == {"wheel": -1, "steer": -1}
    assert ib._CALIBRATED_SIGNS == {"wheel": -1, "steer": -1}       # cached for the next scene
    s = br.scene["start"]
    assert br.t == 0.0 and br.ego.t == 0.0                          # calibration drive forgotten
    assert math.hypot(br.ego.x - s["x"], br.ego.y - s["y"]) < 1e-6  # body offset calibrated away
    assert br._steer_neutral_deg == (FakePhysicsBridge.NEUTRAL,) * 2
    assert ("setup", br.physics_dt) in fake_isaac_modules.calls
    br2 = FakePhysicsBridge(PARAMS, str(tmp_path), mode="physics")
    assert br2._signs == {"wheel": -1, "steer": -1}


def _drive(br, cand, seconds):
    br.execute(cand, seconds)
    xy = [(x, y) for (_, x, y, _, _) in br.trace]
    return ib.lateral_errors(xy, [(p.x, p.y) for p in cand.points])


def test_physics_tracks_straight(tmp_path, fake_isaac_modules):
    br = _physics_bridge(tmp_path)
    cand = straight(br.ego, length=2.0)
    err = _drive(br, cand, 3.0)
    assert err.max() < 0.02
    assert br.ego.x - br.scene["start"]["x"] > 1.2
    assert br.t == pytest.approx(3.0)
    assert br.trace[-1][0] == pytest.approx(br.t)


def test_physics_tracks_curve(tmp_path, fake_isaac_modules):
    br = _physics_bridge(tmp_path)
    cand = arc(br.ego, radius=1.5, angle=1.0)
    err = _drive(br, cand, 3.5)
    assert err.max() < 0.15 and err.mean() < 0.03, (err.max(), err.mean())   # ideal bicycle + this tracker: 0.11 / 0.012
    assert br.ego.yaw > 0.7                        # really turned left


def test_physics_stops_on_stop_candidate(tmp_path, fake_isaac_modules):
    br = _physics_bridge(tmp_path)
    br.execute(straight(br.ego, length=3.0), 1.5)
    assert br.ego.v > 0.3
    stop = make_stop_candidate(br.ego, PARAMS.max_decel_mps2, 0.1)
    br.execute(stop, 2.0)
    assert abs(br.ego.v) < 0.02
    x = br.ego.x
    br.execute(stop, 1.0)
    assert abs(br.ego.x - x) < 0.01


def test_physics_ego_feeds_observe_and_history(tmp_path, fake_isaac_modules):
    br = _physics_bridge(tmp_path, render_every_observe=False)
    br.execute(straight(br.ego), 1.0)
    obs, _ = br.observe()
    assert obs.ego == br.ego and obs.ego_history[-1] == br.ego
    assert len(br.ego_history) == 1 + round(1.0 / br.control_dt)


def test_physics_flip_ends_episode(tmp_path, fake_isaac_modules):
    br = _physics_bridge(tmp_path)
    br._read_chassis_raw = lambda: (*ib.se2_compose(br.root, FakePhysicsBridge.BODY_OFFSET), 1.2)
    br.execute(straight(br.ego), 1.0)
    assert br.flipped and br.collided and br.done()


def test_physics_counts_wall_contact(tmp_path, fake_isaac_modules):
    br = _physics_bridge(tmp_path)
    lo = br.scene["road_lo"]
    e = br.ego
    # a path straight into the lower wall
    down = EgoState(e.x, e.y, -math.pi / 2, v=0.0, t=e.t)
    br.root = ib.root_pose_from_rear_axle(down.x, down.y, down.yaw)
    br._read_offset = (FakePhysicsBridge.BODY_OFFSET[0], 0.0, 0.0)
    br.ego = down
    br.execute(straight(down, length=e.y - lo + 0.5), (e.y - lo + 0.5) / 0.5 + 1.0)
    assert br.wall_contacts > 0


# --------------------------------------------------------------------------- camera pose + scene style (2026-12-09)
def test_camera_to_world_matches_rear_axle_offsets_and_looks_forward():
    yaw = 0.7
    M = ib.camera_to_world(1.0, 2.0, yaw, dz=0.01)
    rx, ry, _ = ib.root_pose_from_rear_axle(1.0, 2.0, yaw)
    c, s = math.cos(yaw), math.sin(yaw)
    px, py, pz = ib.CAM_POS_IN_ROOT
    assert np.allclose(M[:3, 3], [rx + c * px - s * py, ry + s * px + c * py, pz + 0.01])
    assert np.allclose(-M[:3, 2], [c, s, 0])                 # USD camera looks along -Z
    assert np.allclose(M[:3, 1], [0, 0, 1])                  # +Y up
    assert np.allclose(M[:3, :3] @ M[:3, :3].T, np.eye(3))   # proper rotation
    assert abs(np.linalg.det(M[:3, :3]) - 1) < 1e-9
    # a floor point 2 m straight ahead projects onto the image centre column, below the horizon
    K = ib.camera_intrinsics()
    p = np.linalg.inv(M) @ np.array([M[0, 3] + 2 * c, M[1, 3] + 2 * s, 0.0, 1.0])
    u = K[0, 0] * p[0] / -p[2] + K[0, 2]
    v = K[1, 1] * -p[1] / -p[2] + K[1, 2]
    assert abs(u - 320) < 1e-6 and v > 240


def test_scene_style_is_seeded_and_covers_the_scene():
    from vlm_jetracer.sim.isaac_scene_assets import ALL_TEXTURES, CHARACTERS, sample_style
    sc = scene(3, 5)
    a, b = sample_style(5, sc), sample_style(5, sc)
    assert a == b                                            # reproducible from the scene seed
    assert sample_style(6, sc) != a                          # and different between seeds
    assert len(a["boxes"]) == len(sc["boxes"])
    peds = [x["id"] for x in sc["actors"] if x["kind"] == "pedestrian"]
    assert sorted(a["people"]) == sorted(peds)
    assert all(p["character"] in CHARACTERS for p in a["people"].values())
    for k in ("road", "sidewalk", "wall", "end_wall"):
        assert a[k]["texture"] is None or a[k]["texture"] in ALL_TEXTURES
    assert 0.10 <= a["kerb_h"] <= 0.18 and abs(a["camera_dz"]) <= 0.02
    import json
    json.dumps(a)                                            # JSON-serialisable


def test_scene_style_varies_over_seeds():
    from vlm_jetracer.sim.isaac_scene_assets import sample_style
    sc = scene(0, 1)
    roads = {sample_style(s, sc)["road"]["texture"] for s in range(40)}
    walls = {sample_style(s, sc)["wall"]["texture"] for s in range(40)}
    assert len(roads) >= 6 and len(walls) >= 6


def test_overlay_depth_hides_points_behind_nearer_geometry_and_png16_roundtrip(tmp_path):
    from PIL import Image
    from vlm_jetracer.vlm.rendering import render_camera_overlay
    ego = EgoState(1.0, 3.0, 0.0)
    cand = straight(ego, length=4.0)
    K, T = ib.camera_intrinsics(), ib.camera_to_world(ego.x, ego.y, ego.yaw)
    blank = np.zeros((480, 640, 3), np.uint8)
    far = np.full((480, 640), 100.0)                     # nothing in front of the floor
    a = np.asarray(render_camera_overlay(blank, {"A": cand}, K, T, colors={"A": "#ff0000"}, depth=far))
    wall = np.full((480, 640), 0.5)                      # a wall 0.5 m ahead hides almost the whole path
    b = np.asarray(render_camera_overlay(blank, {"A": cand}, K, T, colors={"A": "#ff0000"}, depth=wall))
    red = lambda im: int(((im[..., 0] > 200) & (im[..., 1] < 50)).sum())
    assert red(a) > 3 * max(red(b), 1)                  # b keeps only the label box and the first ~0.1 m
    # depth PNG (uint16 mm) round trip; 0 = no hit -> inf
    d = np.full((4, 5), 2.5, np.float32)
    d[0, 0] = np.inf
    p = str(tmp_path / "f.depth.png")
    Image.fromarray(ib.depth_to_png16(d)).save(p)
    back = ib.load_depth_png16(p)
    assert np.isinf(back[0, 0]) and np.allclose(back[1:, 1:], 2.5, atol=1e-3)
    assert ib.depth_path_for("/x/s1_t001.00.png") == "/x/s1_t001.00.depth.png"
