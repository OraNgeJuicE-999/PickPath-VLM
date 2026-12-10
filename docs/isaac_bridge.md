# Isaac bridge (`vlm_jetracer/sim/isaac_bridge.py` + `sim/isaac_scene_assets.py`)

Status 2026-12-09: **live-tested** in Isaac Sim 6.0.0 (PhysX, headless standalone). Kinematic mode passes
the smoke test and ran 24 + 28 random scenes (levels 0-3) through `data/collect.py` with `sim: isaac`
without errors. Physics mode drives the real Leatherback articulation (see below). History: the first
version (2026-12-07) was written offline; live testing found that the onboard `isaacsim.sensors.camera.Camera`
never delivered a frame with the timeline stopped, so rendering was rewritten (see "Camera").

## How to run

Only headless standalone is supported for rendering (`scripts/isaac_run.py`, one Isaac instance at a time):
```
cd ~/jetracer_nav/vlm_jetracer
python3 scripts/isaac_fetch_assets.py                       # once: textures -> ~/.cache/vlm_jetracer/textures
~/isaac_sim/bin/python3.12 -I scripts/isaac_run.py smoke --modes kinematic,physics
~/isaac_sim/bin/python3.12 -I scripts/isaac_run.py collect -- --config configs/data_isaac.yaml --n 100 --base-seed 300000 --out data/isaac_v0_parts/p0
~/isaac_sim/bin/python3.12 -I scripts/isaac_run.py script <any_script.py> [args]
```
Startup ~15 s (the very first start on a machine compiles shaders: ~6 min). Inside the Kit GUI
(Script Editor / MCP `execute_script`), Replicator refuses the synchronous `rep.orchestrator.step()`
("only in a standalone workflow") and annotators do not update with the timeline stopped, so the GUI
cannot render bridge frames (the bridge falls back to `app.update()` there and then raises "no frame").

## Modes

| | `mode="kinematic"` (default, data collection) | `mode="physics"` |
|---|---|---|
| ego motion | follows the candidate exactly (`KinematicSim.execute`) | pure pursuit (`control/path_tracker.py`) every `control_dt`=0.05 s, Ackermann joint drives (USD drive targets), PhysX |
| ego in USD | xformOps on a physics-stripped Leatherback | full PhysX articulation, pose read back every control step |
| semantics | identical to `KinematicSim` (same scene hashes, records and trajectories as the 2D run) | `self.ego` = where the car really is; adds `flipped`, `wall_contacts`, `trace` |
| actors | kinematic: people = Isaac characters, vehicles = stripped Leatherbacks; no colliders | same |
| camera | render camera `/World/vlm_camera`, 640x480 PNG (+ depth PNG) per `observe()` | same, placed from the read-back pose |

`observe()` sets `rgb_paths=[png]`, `rgb_times=[t]` (the decision time; the frame is rendered after
the ego / actors were moved to time t). Frames: `<out>/frames/<scene_hash>/s<seed>_t<t>.png`, depth
next to it as `s<seed>_t<t>.depth.png` (uint16, millimetres of distance to the image plane, 0 = no hit;
`isaac_bridge.load_depth_png16`).

## Camera
- A persistent `UsdGeom.Camera` at `/World/vlm_camera` (outside the per-scene root, never deleted) with
  the intrinsics of the Leatherback's `Camera_Left`: focal 18.1476 mm, horizontal aperture 20.955 mm,
  so 60.0 deg HFOV, ~47 deg VFOV, fx = fy = 554.26 px, cx = 320, cy = 240 (`camera_intrinsics()`).
- Pose: `camera_to_world(x, y, yaw, dz)` = rear axle + 0.17 m to the root + (0.1214, 0.04, 0.2128) in the
  root frame (the left stereo camera, 4 cm left of centre), level, looking along the heading; `dz` =
  the scene's camera-height jitter (+-2 cm). `camera_extrinsics()` reads it back from the stage (4x4
  camera-to-world, USD convention: looks along -Z, +Y up). The floor is visible from ~0.45 m ahead.
- One Replicator render product + `rgb` and `distance_to_image_plane` annotators, created once per
  process (`_RENDER`); scene resets never touch them, so nothing leaks (smoke test: RSS 5.56 -> 5.73 GB
  over 12 resets, flat after warm-up) and no `Camera.destroy()` is needed.
- Each frame: `rep.orchestrator.step(rt_subframes=8, delta_time=0)`. 8 subframes remove the
  teleport ghosting of the real-time renderer (residual vs a 32-subframe reference: 1 subframe 4.7,
  4 -> 2.7, 8 -> 1.8, mean abs grey levels) at ~0.21 s per frame. The smoke test checks that the
  first render after a move equals a second render at the same pose.

## 3D scenes (`sim/isaac_scene_assets.py`)
The VLM sees only pixels, so the scene is built to look like a place and to hide no answer:
- **Road** at z = 0 with a photo texture (asphalt, concrete, tiles, wood floors, ...), random tint,
  tile size, UV rotation and offset (so texture seams never line up with the driving direction).
- **The planner's walls (y < road_lo, y > road_hi) are raised sidewalks**: a kerb of 0.10-0.18 m
  (bumper height) with paver / brick / gravel / grass textures, and a **building wall** (0.8-2.5 m)
  1 m beyond the scene edge. Reason: `scene_generator` puts pedestrians on those bands (they start
  0.1-1.5 m off the road edge), so solid blocks there would swallow the people. End wall 2.5 m past
  x = W, back wall 2.5 m behind x = 0, so the view is closed.
- **Boxes**: exact 2D footprint, random height 0.3-0.95 m, wood / plastic / metal / stone / fabric
  textures or a plain colour of any hue (45 %).
- **People**: Isaac People characters (10 models: business, medical, police, construction), scaled to
  1.55-1.90 m, facing their walking direction, standing on the kerb height while on a sidewalk. The
  Isaac animation clips use another joint set (81 "Root/Pelvis/..." joints vs the characters' 101
  "RL_BoneRoot/..." joints) and only play through the retargeting Behavior-Agent stack (fragile, needs a
  playing timeline), so the bridge **poses the skeleton procedurally**: arms lowered from the T bind
  pose, then a walk cycle (thigh swing, knee bend, arm swing, 0.9 strides/s, random phase) while the
  actor's script moves, a relaxed standing pose while it is stopped. Capsule fallback if a character
  fails to load.
- **Vehicles**: physics-stripped Leatherbacks (same model as the ego).
- **Lights**: dome (400-1400, 4000-9000 K, sky tint from blue through grey to warm) + a sun
  (0-3500, 3200-6500 K, random azimuth, elevation 25-80 deg, soft-shadow angle 0.5-4 deg).
- **Domain randomisation is seeded**: `sample_style(seed, scene)` draws everything from its own RNG
  (`default_rng([seed, 0x15AAC])`), independent of the geometry RNG; stored on the bridge as `bridge.style`
  (JSON-able). Same seed -> same look. Nothing is colour-coded by safety; no markers or debug geometry.
- Textures: 50 photos from the Isaac asset server (`Isaac/Materials/Textures/Patterns/`), cached
  locally (1024 px) by `scripts/isaac_fetch_assets.py`; missing files fall back to the server URL.

## Frames and asset facts (read from Isaac 6.0 `leatherback.usd`)
- The ego state is at the rear axle. The Leatherback root is 0.17 m ahead of it (rear wheels at x=-0.17,
  front at +0.15). The root carries `translate / orient (quatd) / scale 0.01` ops.
- Body bbox x=[-0.222, 0.202], so the bbox centre is 0.16 m ahead of the rear axle (`vehicle.yaml`
  `rear_axle_to_center_m` set to 0.16 on 2026-12-09; data/v0, v1 used 0.15).
- Joints: steering = `Knuckle__Upright__Front_{Left,Right}` (position drive, stiffness 1000, neutral
  target -2.919 deg). Drive = `Wheel__Upright__Rear_*` and `Wheel__Knuckle__Front_*` (velocity drives,
  damping 1e8). All four wheels must be commanded: a front wheel left at 0 deg/s acts as a brake.
- Joint signs: physics mode finds them with a 1.4 s calibration drive on its first reset (live result:
  wheel +1, steer +1) and caches them per process. You can also pass `wheel_sign=` and `steer_sign=`.
- Physics settings: `physics_dt` 1/120 s (6 substeps per control step), steering rate-limited to
  `max_steer_rate_radps`. PhysX engine only. Timeline must not be playing.

## Smoke test (`scripts/isaac_bridge_smoke.py`, run via `isaac_run.py smoke`)
Writes `results/isaac_bridge_smoke/summary.json` (+ PNGs, `physics_trace.json`). Kinematic: prims and
sizes, ego / actor poses in USD = KinematicSim state, camera pose, PNGs non-blank and changing, fresh
frame after a move, reset cleanup, 12 resets over levels 0-3 (time, RSS, single camera). Physics: spawn,
straight / arc tracking (error measured while the path lasts), STOP, no flip, camera follows the physics
pose, PNG.

## Known limits
- Physics mode: USD drive targets DO reach PhysX (calibration drove 0.17 m). Past the end of a candidate
  that doesn't stop, pure pursuit has nothing left to follow and the car swerves (seen at the end of the
  smoke test's 2 m straight). Through `collect.py` (4 scenes, `isaac_mode: physics`) it runs without
  errors, but the car overshoots path ends (one scene stopped 0.43 m past the goal, beyond the 0.3 m
  tolerance, and timed out). Collection uses kinematic mode, so this is not on the data path.
- PhysX logs "Removing a CollisionGroup while the simulation is running" at scene resets (from the
  Leatherback asset's collision groups when the old scene is removed); harmless so far.
- Pedestrians are kinematic and don't react to the car; their walk cycle is procedural (no foot
  planting: feet can slide a little relative to the floor between frames).
- The camera does not see the first ~0.45 m in front of the car, nor anything outside +-30 deg.
- One frame per decision is rendered (every decision, recorded or not), no frame history in a record.
- Speed (kinematic, headless, RTX 5090 laptop): reset + first render of a scene ~1.6 s, later frames
  ~0.2-0.3 s; a whole decision ~2.3 s on average, dominated by candidate generation (the same seeds
  in the pure 2D simulator take about as long). See planC 4.9 for the measured numbers.
