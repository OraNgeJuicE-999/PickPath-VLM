"""Render-settings check (debug): time per frame and residual vs. a 32-subframe reference after a
teleport, for several rt_subframes values. Run via scripts/isaac_run.py script <this>."""
import os
import sys
import time

import numpy as np

REPO = "/home/itri/jetracer_nav/vlm_jetracer"
sys.path.insert(0, REPO)
import imageio  # noqa: E402
from vlm_jetracer.common.vehicle import VehicleParams  # noqa: E402
from vlm_jetracer.sim import isaac_bridge as ib  # noqa: E402
from vlm_jetracer.sim.scene_generator import sample_scene  # noqa: E402

OUT = os.path.join(REPO, "results/isaac_setup/debug_render")
params = VehicleParams.from_yaml(os.path.join(REPO, "configs/vehicle.yaml"))
br = ib.IsaacBridge(params, OUT, mode="kinematic", save_depth=False)
res = {}
for seed in (5, 6):
    sc = sample_scene(3, np.random.default_rng(seed))
    br.reset(sc, seed)
    for n in (1, 2, 4, 8, 32):
        ib.RENDER_SUBFRAMES = 32
        br.ego = br.ego.__class__(br.ego.x, br.ego.y, br.ego.yaw, 0.0, 0.0, br.ego.t)
        br._sync_usd()
        ref = np.asarray(imageio.imread(br.render_camera())).astype(float)
        # teleport 0.8 m forward, render with n subframes (fresh), then a 32-subframe reference there
        x0 = br.ego.x
        br.ego = br.ego.__class__(x0 + 0.8, br.ego.y, br.ego.yaw, 0.0, 0.0, br.ego.t)
        br._sync_usd()
        ib.RENDER_SUBFRAMES = n
        t0 = time.perf_counter()
        img = np.asarray(imageio.imread(br.render_camera())).astype(float)
        dt = time.perf_counter() - t0
        ib.RENDER_SUBFRAMES = 32
        ref2 = np.asarray(imageio.imread(br.render_camera())).astype(float)
        imageio.imwrite(os.path.join(OUT, f"seed{seed}_sub{n}.png"), img.astype(np.uint8))
        res.setdefault(n, []).append((dt, float(abs(img - ref2).mean()), float(abs(ref2 - ref).mean())))
        br.ego = br.ego.__class__(x0, br.ego.y, br.ego.yaw, 0.0, 0.0, br.ego.t)
for n, v in res.items():
    print(f"subframes {n:2d}: time {np.mean([a for a, _, _ in v]):.3f} s, residual vs ref {np.mean([b for _, b, _ in v]):.2f}, move diff {np.mean([c for _, _, c in v]):.2f}")
