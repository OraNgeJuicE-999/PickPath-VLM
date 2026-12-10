"""Check render_camera_overlay on real Isaac frames + field-of-view statistics (plain Python).

    python3 scripts/isaac_overlay_check.py --data results/isaac_setup/collect_try --n 8

For --n records it writes results/isaac_setup/overlay/<record>.png: the frame with the candidate
overlay (exactly as the VLM would get it) next to a DEBUG copy where the scene's ground truth is
projected with the same K / T (box footprints and kerb lines in yellow, actor footprints in cyan),
so you can see whether projected floor geometry lands on the rendered floor geometry.
Over ALL records it reports how many driving candidates are fully / partly / not visible in the
~60 deg camera view (a point counts as visible if it projects inside the image, >= 0.15 m ahead).
Writes results/isaac_setup/overlay/fov_stats.json.
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from vlm_jetracer.data.records import load_scenes, read_jsonl, record_candidates  # noqa: E402
from vlm_jetracer.vlm.rendering import assign_colors, assign_ids, render_camera_overlay  # noqa: E402
from vlm_jetracer.common.types import CandidateKind  # noqa: E402
from vlm_jetracer.sim.isaac_bridge import load_depth_png16  # noqa: E402


def project(K, T, pts_xyz, min_depth=0.15):
    P = np.c_[np.asarray(pts_xyz, float), np.ones(len(pts_xyz))].T
    c = np.linalg.inv(T) @ P
    x, y, z = c[0], -c[1], -c[2]
    ok = z > min_depth
    u = K[0, 0] * x / np.where(ok, z, 1) + K[0, 2]
    v = K[1, 1] * y / np.where(ok, z, 1) + K[1, 2]
    return u, v, ok


def visibility(K, T, cand, W=640, H=480):
    """(fraction of points in the image, fraction outside the field of view). Points straight ahead
    but closer than where the image bottom meets the floor (~0.45 m: the car's own blind zone, also
    the rear-axle start of every path) count as neither."""
    pts = [(p.x, p.y, 0.0) for p in cand.points]
    u, v, ok = project(K, T, pts)
    inside = ok & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    _, _, z_ok = project(K, T, pts, min_depth=-1e9)
    c = np.linalg.inv(T) @ np.c_[np.asarray(pts), np.ones(len(pts))].T
    z = -c[2]
    near = (~inside) & (z < 0.6) & (np.abs(c[0]) < 0.35)      # under / just in front of the car
    out = (~inside) & (~near)
    n = max(len(pts), 1)
    return float(inside.sum()) / n, float(out.sum()) / n


def debug_overlay(img, K, T, scene, rec, style_kerb=0.0):
    """Ground truth drawn with the same projection: boxes (footprint at z=0 and the top outline
    is unknown here, so only the footprint), road edges (kerb bottom lines), actor positions."""
    d = ImageDraw.Draw(img)

    def poly(pts, color, width=2):
        u, v, ok = project(K, T, pts)
        seg = []
        for i in range(len(u)):
            if ok[i]:
                seg.append((float(u[i]), float(v[i])))
            elif len(seg) > 1:
                d.line(seg, fill=color, width=width)
                seg = []
            else:
                seg = []
        if len(seg) > 1:
            d.line(seg, fill=color, width=width)

    def dense(a, b, n=40):
        return [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n, a[2] + (b[2] - a[2]) * k / n)
                for k in range(n + 1)]

    for b in scene["boxes"]:
        x0, y0, x1, y1 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
        ring = []
        for a, c in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
            ring += dense((*a, 0.0), (*c, 0.0))
        poly(ring, "yellow")
    for yy in (scene["road_lo"], scene["road_hi"]):
        poly(dense((-2.0, yy, 0.0), (scene["W"] + 2.0, yy, 0.0), 200), "yellow")
    for a in rec.get("actors", []):
        _, x, y, yaw = a["history"][-1]            # (t, x, y, yaw), last = now
        r = a["footprint"].get("radius") or 0.2
        poly([(x + r * math.cos(t), y + r * math.sin(t), 0.0) for t in np.linspace(0, 2 * math.pi, 40)], "cyan")
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "results/isaac_setup/collect_try"))
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(REPO, "results/isaac_setup/overlay"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    scenes = load_scenes(args.data)
    recs = [r for r in read_jsonl(os.path.join(args.data, "records.jsonl")) if r.get("camera")]
    rng = random.Random(args.seed)
    stats = {"records": len(recs), "driving_candidates": 0, "full": 0, "partial": 0, "none": 0,
             "records_with_any_hidden": 0, "records_all_full": 0, "visible_fraction_mean": 0.0,
             "by_kind": {}}
    fr = []
    for r in recs:
        K, T = np.array(r["camera"]["K"]), np.array(r["camera"]["T_cam_to_world"])
        any_hidden, all_full = False, True
        for c in record_candidates(r):
            if c.kind == CandidateKind.STOP or not c.valid:
                continue
            f, f_out = visibility(K, T, c)
            fr.append(f)
            stats["driving_candidates"] += 1
            cls = "full" if f_out <= 0.0 and f > 0 else ("none" if f <= 0.0 else "partial")
            stats[cls] += 1
            bk = stats["by_kind"].setdefault(c.kind.value, {"full": 0, "partial": 0, "none": 0})
            bk[cls] += 1
            any_hidden |= cls == "none"
            all_full &= cls == "full"
        stats["records_with_any_hidden"] += int(any_hidden)
        stats["records_all_full"] += int(all_full)
    stats["visible_fraction_mean"] = round(float(np.mean(fr)), 3) if fr else None
    # "partial" usually means the near part (first ~0.45 m, below the image bottom) is cut: also
    # report how many are visible beyond that.
    picks = sorted(rng.sample(range(len(recs)), min(args.n, len(recs))))
    for i in picks:
        r = recs[i]
        K, T = np.array(r["camera"]["K"]), np.array(r["camera"]["T_cam_to_world"])
        frame = Image.open(os.path.join(args.data, r["rgb_relpaths"][-1])).convert("RGB")
        cands = [c for c in record_candidates(r) if c.valid]
        rr = random.Random(hash(r["record_id"]) & 0xFFFF)
        ids = assign_ids(cands, rr)
        colors = assign_colors(ids, rr)
        dp = os.path.join(args.data, r["rgb_relpaths"][-1])[:-4] + ".depth.png"
        depth = load_depth_png16(dp) if os.path.isfile(dp) else None
        ov = render_camera_overlay(frame, ids, K, T, colors=colors, depth=depth)
        dbg = debug_overlay(ov.copy(), K, T, scenes[r["scene_hash"]], r)
        both = Image.new("RGB", (frame.width * 2, frame.height))
        both.paste(ov, (0, 0))
        both.paste(dbg, (frame.width, 0))
        both.save(os.path.join(args.out, f"{r['record_id']}.png"))
    with open(os.path.join(args.out, "fov_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))
    print(f"{len(picks)} overlay PNGs -> {args.out}")


if __name__ == "__main__":
    main()
