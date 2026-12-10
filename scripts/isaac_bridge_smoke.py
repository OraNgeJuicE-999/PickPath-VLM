"""Live smoke test for sim/isaac_bridge.py. Runs INSIDE Isaac Sim's Python, never in plain python.

How to run (Isaac Sim 6.0 open, PhysX engine, timeline stopped; it only touches /World/vlm_scene
and adds /World/PhysicsScene if the stage has none):
  - MCP:           reload_script(file_path="<repo>/scripts/isaac_bridge_smoke.py")
                   or execute_script(code="exec(open('<repo>/scripts/isaac_bridge_smoke.py').read())")
  - Script Editor: open this file and Run.
Options (environment variables, read at run time):
  ISAAC_SMOKE_MODES=kinematic,physics   which parts to run (default both)
  ISAAC_SMOKE_OUT=<dir>                 output dir (default <repo>/results/isaac_bridge_smoke)
  ISAAC_SMOKE_SEED=11                   scene seed for the kinematic part

What it checks (prints PASS/FAIL per check and writes summary.json + PNGs to the output dir):
  kinematic: a level-3 scene from scene_generator; 3 decisions with a straight candidate:
             prims exist with the right sizes, ego root / actor poses in USD equal the
             KinematicSim state, camera world pose = ego pose + Camera_Left offset, PNGs written,
             non-blank and different between decisions; then reset() to a second scene removes the
             first scene's actors.
  physics:   an empty road: self-calibrates joint signs, then drives a straight, a left-arc and a
             STOP candidate; reports max / mean lateral error vs the commanded path, final speed
             after STOP, chassis tilt (flip) and wall contacts; renders frames in physics mode too.
Check get_isaac_logs afterwards for errors.
"""
import json
import math
import os
import shutil
import sys
import traceback

REPO = "/home/itri/jetracer_nav/vlm_jetracer"


def _fresh_import():
    """Drop cached vlm_jetracer modules AND their .pyc (see the 'Isaac gotchas' memory)."""
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    for k in [m for m in sys.modules if m == "vlm_jetracer" or m.startswith("vlm_jetracer.")]:
        del sys.modules[k]
    for root, dirs, _ in os.walk(os.path.join(REPO, "vlm_jetracer")):
        if "__pycache__" in dirs:
            shutil.rmtree(os.path.join(root, "__pycache__"), ignore_errors=True)
    import importlib
    importlib.invalidate_caches()


class Checker:
    def __init__(self):
        self.results = []

    def __call__(self, name, ok, detail=""):
        self.results.append({"check": name, "ok": bool(ok), "detail": str(detail)})
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        return ok


def _root_pose_usd(stage, path):
    from pxr import Gf, Usd, UsdGeom
    m = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    p = m.ExtractTranslation()
    fx = m.TransformDir(Gf.Vec3d(1, 0, 0))
    return float(p[0]), float(p[1]), float(p[2]), math.atan2(fx[1], fx[0])


def _straight(ego, length, v=0.5, dt=0.1):
    from vlm_jetracer.common.types import Candidate, CandidateKind, TrajectoryPoint
    pts, s, t = [TrajectoryPoint(ego.x, ego.y, ego.yaw, v, ego.t, 0.0, 1)], 0.0, ego.t
    while s < length:
        s += v * dt
        t += dt
        pts.append(TrajectoryPoint(ego.x + s * math.cos(ego.yaw), ego.y + s * math.sin(ego.yaw), ego.yaw, v, t, 0.0, 1))
    return Candidate("straight", pts, kind=CandidateKind.OTHER)


def _arc(ego, radius=1.5, angle=1.2, v=0.5, dt=0.1):
    from vlm_jetracer.common.types import Candidate, CandidateKind, TrajectoryPoint
    cx, cy = ego.x - radius * math.sin(ego.yaw), ego.y + radius * math.cos(ego.yaw)
    n = int(radius * angle / (v * dt))
    pts = []
    for k in range(n + 1):
        th = ego.yaw + angle * k / n
        pts.append(TrajectoryPoint(cx + radius * math.sin(th), cy - radius * math.cos(th), th, v,
                                   ego.t + k * dt, math.atan(0.32 / radius), 1))
    return Candidate("arc", pts, kind=CandidateKind.OTHER)


def _image_stats(path):
    import imageio
    import numpy as np
    img = np.asarray(imageio.imread(path)).astype(float)
    return img, float(img.std())


def run_kinematic(out, seed, check):
    import numpy as np
    from vlm_jetracer.common.vehicle import VehicleParams
    from vlm_jetracer.sim import isaac_bridge as ib
    from vlm_jetracer.sim.scene_generator import sample_scene
    params = VehicleParams.from_yaml(os.path.join(REPO, "configs/vehicle.yaml"))
    br = ib.IsaacBridge(params, os.path.join(out, "kinematic"), mode="kinematic")
    sc = sample_scene(3, np.random.default_rng(seed))
    br.reset(sc, seed)
    stage = br._stage()
    from pxr import UsdGeom
    check("k.prims", all(stage.GetPrimAtPath(p).IsValid() for p in
                         [ib.ROOT + "/floor", ib.ROOT + "/wall_lo", ib.ROOT + "/wall_hi", br._ego_path,
                          f"{br._ego_path}/{ib.CAMERA_REL}"] + br._actor_paths),
          f"{len(sc['boxes'])} boxes, {len(br._actor_paths)} actors")
    bbox = UsdGeom.BBoxCache(0, ["default", "render"])
    for k, b in enumerate(sc["boxes"]):
        r = bbox.ComputeWorldBound(stage.GetPrimAtPath(f"{ib.ROOT}/box_{k}")).ComputeAlignedRange()
        mn, mx = r.GetMin(), r.GetMax()
        check(f"k.box_{k}.extent", abs(mn[0] - b["x"]) < 1e-3 and abs(mx[1] - (b["y"] + b["h"])) < 1e-3
              and abs(mn[2]) < 1e-3, f"min {tuple(round(v, 3) for v in mn)} max {tuple(round(v, 3) for v in mx)}")
    r = bbox.ComputeWorldBound(stage.GetPrimAtPath(br._ego_path)).ComputeAlignedRange()
    check("k.ego.size", abs((r.GetMax()[0] - r.GetMin()[0]) - 0.424) < 0.02 and abs(r.GetMin()[2]) < 0.02,
          f"bbox size {tuple(round(v, 3) for v in r.GetSize())} zmin {r.GetMin()[2]:.3f}")
    frames = []
    for d in range(3):
        obs, _ = br.observe()
        e = br.ego
        x, y, z, yaw = _root_pose_usd(stage, br._ego_path)
        ex, ey, eyaw = ib.root_pose_from_rear_axle(e.x, e.y, e.yaw)
        check(f"k.d{d}.ego_pose", math.hypot(x - ex, y - ey) < 1e-4 and abs(math.remainder(yaw - eyaw, 2 * math.pi)) < 1e-4,
              f"usd ({x:.3f},{y:.3f},{yaw:.3f}) sim-root ({ex:.3f},{ey:.3f},{eyaw:.3f})")
        for k, path in enumerate(br._actor_paths):
            row = br.gt[k][min(int(round(br.t / 0.1)), len(br.gt[k]) - 1)]
            ax, ay, az, _ = br.actor_target_pose(k, row[1], row[2], row[3])
            px, py, pz, _ = _root_pose_usd(stage, path)
            check(f"k.d{d}.actor_{k}", math.hypot(px - ax, py - ay) < 1e-4 and abs(pz - az) < 1e-4,
                  f"usd ({px:.3f},{py:.3f},{pz:.2f}) gt ({ax:.3f},{ay:.3f},{az:.2f})")
        M = br.camera_extrinsics()
        Me = br.camera_to_world_now()
        c, s = math.cos(eyaw), math.sin(eyaw)
        cx = ex + c * ib.CAM_POS_IN_ROOT[0] - s * ib.CAM_POS_IN_ROOT[1]
        cy = ey + s * ib.CAM_POS_IN_ROOT[0] + c * ib.CAM_POS_IN_ROOT[1]
        fwd = -M[:3, 2]
        check(f"k.d{d}.camera_pose", math.hypot(M[0, 3] - cx, M[1, 3] - cy) < 1e-3 and abs(M[2, 3] - Me[2, 3]) < 1e-4
              and abs(Me[2, 3] - ib.CAM_POS_IN_ROOT[2]) <= 0.0201 and fwd[0] * c + fwd[1] * s > 0.9999
              and float(abs(M - Me).max()) < 1e-4,
              f"cam ({M[0, 3]:.3f},{M[1, 3]:.3f},{M[2, 3]:.3f}) fwd {fwd.round(3)} dz {br.style['camera_dz']}")
        p = obs.rgb_paths[0] if obs.rgb_paths else None
        ok = p is not None and os.path.isfile(p) and os.path.getsize(p) > 0
        img, std = _image_stats(p) if ok else (None, 0.0)
        check(f"k.d{d}.png", ok and std > 5.0 and obs.rgb_times == [obs.t], f"{p} std {std:.1f} t {obs.rgb_times}")
        frames.append(img)
        br.execute(_straight(e, 0.6), 1.0)
    if all(f is not None for f in frames):
        diffs = [float(abs(frames[i + 1] - frames[i]).mean()) for i in range(len(frames) - 1)]
        check("k.frames_change", all(d > 0.5 for d in diffs), f"mean abs diff {[round(d, 2) for d in diffs]}")
    # Fresh frame: the first render after a move must already show the new pose (equal to a second
    # render at the same pose) and differ from the frame before the move.
    before, _ = _image_stats(br.render_camera())
    br.execute(_straight(br.ego, 0.6), 1.0)
    first, _ = _image_stats(br.render_camera())
    second, _ = _image_stats(br.render_camera())
    d_same, d_move = float(abs(first - second).mean()), float(abs(first - before).mean())
    check("k.fresh_frame", d_same < 0.25 * d_move and d_move > 0.5,
          f"first-vs-second render {d_same:.2f}, before-vs-after move {d_move:.2f}")
    old = list(br._actor_paths)
    sc2 = sample_scene(1, np.random.default_rng(seed + 1))
    br.reset(sc2, seed + 1)
    gone = [p for p in old if p not in br._actor_paths and stage.GetPrimAtPath(p).IsValid()]
    kids = [c.GetName() for c in stage.GetPrimAtPath(ib.ROOT).GetChildren()]
    check("k.reset_cleanup", not gone and sum(1 for k in kids if k == "ego") == 1
          and len([k for k in kids if k.startswith("box_")]) == len(sc2["boxes"]), f"children {kids}")
    br.observe()
    # Many resets: random scenes of every level, a render each, no leak of prims / render products.
    import time
    n_resets = int(os.environ.get("ISAAC_SMOKE_RESETS", "12"))
    t_reset, t_render, rss = [], [], []

    def _rss_mb():
        with open("/proc/self/status") as f:
            return next(int(l.split()[1]) for l in f if l.startswith("VmRSS")) / 1024.0
    for i in range(n_resets):
        sc_i = sample_scene(i % 4, np.random.default_rng(seed + 100 + i))
        t0 = time.perf_counter()
        br.reset(sc_i, seed + 100 + i)
        t1 = time.perf_counter()
        br.render_camera()
        t2 = time.perf_counter()
        t_reset.append(t1 - t0)
        t_render.append(t2 - t1)
        rss.append(_rss_mb())
    from vlm_jetracer.sim.isaac_bridge import _RENDER
    kids = [c.GetName() for c in stage.GetPrimAtPath(ib.ROOT).GetChildren()]
    n_cams = sum(1 for p in stage.Traverse() if p.GetTypeName() == "Camera" and str(p.GetPath()).startswith("/World/vlm_camera"))
    check("k.many_resets", len([k for k in kids if k == "ego"]) == 1 and n_cams == 1 and _RENDER.get("annot") is not None,
          f"{n_resets} resets, reset {np.mean(t_reset):.2f} s, render {np.mean(t_render):.2f} s (mean), "
          f"RSS {rss[0]:.0f} -> {rss[len(rss) // 2]:.0f} -> {rss[-1]:.0f} MB")
    return {"scene_seed": seed, "frames": sorted(os.listdir(os.path.join(out, "kinematic"))),
            "reset_s_mean": float(np.mean(t_reset)), "render_s_mean": float(np.mean(t_render)),
            "reset_s_max": float(np.max(t_reset)), "render_s_max": float(np.max(t_render)), "rss_mb": rss}


def run_physics(out, check):
    from vlm_jetracer.common.vehicle import VehicleParams
    from vlm_jetracer.planning.candidate_generator import make_stop_candidate
    from vlm_jetracer.sim import isaac_bridge as ib
    from isaacsim.core.simulation_manager import SimulationManager
    params = VehicleParams.from_yaml(os.path.join(REPO, "configs/vehicle.yaml"))
    sc = {"level": 0, "W": 10.0, "H": 6.0, "road_lo": 1.0, "road_hi": 5.0,
          "start": {"x": 0.6, "y": 2.0, "yaw": 0.0}, "goal": {"x": 9.3, "y": 2.0, "tol_xy": 0.3},
          "boxes": [], "actors": []}
    br = ib.IsaacBridge(params, os.path.join(out, "physics"), mode="physics")
    br.reset(sc, 0)
    info = {"engine": SimulationManager.get_active_physics_engine(), "physics_dt": br.physics_dt,
            "control_dt": br.control_dt, "signs": dict(br._signs)}
    check("p.spawn", math.hypot(br.ego.x - 0.6, br.ego.y - 2.0) < 0.05 and abs(br.ego.yaw) < 0.05,
          f"settled ego ({br.ego.x:.3f},{br.ego.y:.3f},{br.ego.yaw:.3f})")
    br.observe()
    segs = {}
    for name, cand, dur, tol in (("straight", _straight(br.ego, 2.0), 4.5, 0.05),
                                 ("arc", None, 3.6, 0.15)):
        if cand is None:
            cand = _arc(br.ego)
        n0 = len(br.trace)
        br.execute(cand, dur)
        t_last = cand.points[-1].t                  # past the path's end the tracker has nothing to follow
        xy = [(x, y) for (t, x, y, _, _) in br.trace[n0:] if t <= t_last + 1e-6]
        err = ib.lateral_errors(xy, [(p.x, p.y) for p in cand.points])
        segs[name] = {"max_lat_err_m": float(err.max()), "mean_lat_err_m": float(err.mean()),
                      "end": [round(v, 3) for v in br.trace[-1]]}
        check(f"p.{name}.tracking", err.max() < tol and not br.flipped,
              f"max {err.max():.3f} m mean {err.mean():.3f} m (tol {tol}) end {segs[name]['end']}")
        br.observe()
    stop = make_stop_candidate(br.ego, params.max_decel_mps2, 0.1)
    br.execute(stop, 2.0)
    x0, y0 = br.ego.x, br.ego.y
    br.execute(stop, 1.0)
    drift = math.hypot(br.ego.x - x0, br.ego.y - y0)
    segs["stop"] = {"v_after_2s": br.ego.v, "drift_next_1s_m": drift}
    check("p.stop", abs(br.ego.v) < 0.05 and drift < 0.02, f"v {br.ego.v:.3f} m/s, drift {drift:.3f} m")
    check("p.no_flip", not br.flipped, f"wall_contacts {br.wall_contacts}")
    obs, _ = br.observe()
    M = br.camera_extrinsics()
    rx, ry, ryaw = ib.root_pose_from_rear_axle(br.ego.x, br.ego.y, br.ego.yaw)
    c, s = math.cos(ryaw), math.sin(ryaw)
    cx, cy = rx + c * ib.CAM_POS_IN_ROOT[0] - s * ib.CAM_POS_IN_ROOT[1], ry + s * ib.CAM_POS_IN_ROOT[0] + c * ib.CAM_POS_IN_ROOT[1]
    check("p.camera_follows_physics", math.hypot(M[0, 3] - cx, M[1, 3] - cy) < 0.05,
          f"cam ({M[0, 3]:.3f},{M[1, 3]:.3f}) expected ({cx:.3f},{cy:.3f})")
    p = obs.rgb_paths[0]
    _, std = _image_stats(p)
    check("p.png", std > 5.0, f"{p} std {std:.1f}")
    with open(os.path.join(out, "physics_trace.json"), "w") as f:
        json.dump(br.trace, f)
    info["segments"] = segs
    return info


def main():
    out = os.environ.get("ISAAC_SMOKE_OUT", os.path.join(REPO, "results/isaac_bridge_smoke"))
    modes = os.environ.get("ISAAC_SMOKE_MODES", "kinematic,physics").split(",")
    seed = int(os.environ.get("ISAAC_SMOKE_SEED", "11"))
    os.makedirs(out, exist_ok=True)
    _fresh_import()
    check = Checker()
    summary = {}
    for mode, fn in (("kinematic", lambda: run_kinematic(out, seed, check)), ("physics", lambda: run_physics(out, check))):
        if mode not in modes:
            continue
        try:
            summary[mode] = fn()
        except Exception as exc:  # noqa: BLE001 - report and continue with the other part
            traceback.print_exc()
            check(f"{mode}.crashed", False, repr(exc))
    summary["checks"] = check.results
    summary["passed"] = all(r["ok"] for r in check.results)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print(f"isaac_bridge_smoke: {'ALL PASSED' if summary['passed'] else 'FAILURES'} -> {out}/summary.json")
    return summary


if not os.environ.get("ISAAC_BRIDGE_SMOKE_NO_RUN"):
    main()
