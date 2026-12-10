"""Build camera-only VLM samples from a labelled + split Isaac dataset (docs/planC.md 4.8, 4.10).

    PYTHONPATH=. python3 scripts/build_vlm_dataset.py --data data/isaac_v0
    PYTHONPATH=. python3 scripts/build_vlm_dataset.py --data data/isaac_v0 --n_shuffles 3 --splits train val

Input  <data>/records.jsonl (with rgb_relpaths / rgb_paths and camera {K, T_cam_to_world}),
       <data>/labels.jsonl (label.py), <data>/splits/<split>.txt (split.py).
Output <out>/<split>.jsonl          one line per (record, shuffle)
       <out>/images/<split>/<record_id>_s<k>.png   front frame + projected, lettered paths
       <out>/manifest.json          counts, visibility stats, settings
(<out> defaults to <data>/vlm.)

Per record: offered options = the valid driving candidates + STOP (the records already hold only
validated driving paths; STOP is always offered, as text: it has no path). Letters / colours come
from vlm/rendering.assign_ids + assign_colors with a per-(record, shuffle) seed, so the build is
reproducible and the letter carries no information.

Sample keys (only "inputs" + the image may go into a prompt; "target" and "meta" never do):
    inputs   options (letters + "STOP"), goal in the car frame (distance, bearing, in-view pixel),
             ego speed, visible flag + visible fraction per letter (observable: it follows from the
             geometry and the camera pose, not from the future)
    target   answer_letter (from label best_uid), acceptable_letters, answer_visible
    meta     id_map letter -> uid, colours, seed, source frame, K, T_cam_to_world (re-render later)

Candidates with no visible part are KEPT (flag visible[letter] = False, listed in hidden_letters);
the prompt code decides how to mention them. Records whose best is STOP get answer_letter "STOP".
Records without a camera frame / camera pose are counted and skipped (reported in the manifest).

Occlusion (2026-12-09): if the bridge saved a depth PNG next to the frame (record depth_relpaths),
it is passed to render_camera_overlay(depth=...), so path parts behind boxes / people are not drawn,
and the visible flags use the same test ("in_fov" ignores occlusion). --no_depth turns it off.

Tiers (2026-12-10, planC 4.10b): --tier easy|medium|hard adds meta fields (tier, category,
choice_matters, always_drive_safe, hazard_kind / hazard_actors / hazard_visible, sample_weight; from
labels + privileged true futures, so META ONLY); --keep STRATUM=P subsamples records by difficulty
stratum (easy / cm / stop / only_stop); --augment adds the meta fields to already-built samples
without re-rendering (used for isaac_v0); --report with --tier writes stats.md, baselines.md,
sample_grid.png and contact_sheet.png.
    PYTHONPATH=. python3 scripts/build_vlm_dataset.py --data data/isaac_hard_v0 --tier hard \
        --keep easy=0.12 stop=0.55 only_stop=0.1 --report results/isaac_tiers/hard
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlm_jetracer.common.types import Candidate, CandidateKind  # noqa: E402
from vlm_jetracer.data.records import load_by_id, record_candidates  # noqa: E402
from vlm_jetracer.vlm.rendering import assign_colors, assign_ids, render_camera_overlay  # noqa: E402

SPLITS = ("train", "val", "test", "final_test")
MIN_DEPTH_M = 0.15                      # same default as render_camera_overlay


def prompt_version() -> str:
    try:
        from vlm_jetracer.vlm.prompts import PROMPT_VERSION
        return str(PROMPT_VERSION)
    except Exception:                    # prompts.py is the user's; never block the build on it
        return "unknown"


def sample_seed(seed: int, record_id: str, k: int) -> int:
    """Stable per-(record, shuffle) seed (Python's hash() is salted per process)."""
    return int(hashlib.sha1(f"{seed}:{record_id}:{k}".encode()).hexdigest()[:12], 16)


def project_ground(xy: np.ndarray, K, T_cam_to_world, z_ground: float = 0.0,
                   min_depth_m: float = MIN_DEPTH_M) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World floor points (N, 2) -> pixels u, v and an in-front mask (same maths as
    render_camera_overlay: USD camera looks along -Z, +Y up)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    P = np.c_[xy, np.full(len(xy), z_ground), np.ones(len(xy))].T
    c = np.linalg.inv(np.asarray(T_cam_to_world, float)) @ P
    x, y, z = c[0], -c[1], -c[2]
    ok = z > min_depth_m
    K = np.asarray(K, float)
    zz = np.where(ok, z, 1.0)
    return K[0, 0] * x / zz + K[0, 2], K[1, 1] * y / zz + K[1, 2], ok


def visibility(cand: Candidate, K, T, W: int, H: int, depth=None,
               occlusion_tol_m: float = 0.08) -> Tuple[bool, float, bool]:
    """(any point drawn, fraction of points drawn, any point inside the field of view).
    "Drawn" = inside the image and, with a depth image, not behind nearer geometry (same test as
    render_camera_overlay, which draws a label exactly when some point is drawn)."""
    u, v, ok = project_ground([(p.x, p.y) for p in cand.points], K, T)
    inside = ok & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    drawn = inside
    if depth is not None and inside.any():
        P = np.array([[p.x, p.y, 0.0, 1.0] for p in cand.points]).T
        z = -(np.linalg.inv(np.asarray(T, float)) @ P)[2]            # USD camera: forward = -Z
        ui = np.clip(np.round(u).astype(int), 0, W - 1)
        vi = np.clip(np.round(v).astype(int), 0, H - 1)
        drawn = inside & ~(depth[vi, ui] < z - occlusion_tol_m - 0.03 * z)
    n = len(inside)
    return bool(drawn.any()), (float(drawn.mean()) if n else 0.0), bool(inside.any())


def goal_in_car_frame(ego: dict, goal: dict) -> dict:
    dx, dy = goal["x"] - ego["x"], goal["y"] - ego["y"]
    c, s = math.cos(ego["yaw"]), math.sin(ego["yaw"])
    fwd, left = dx * c + dy * s, -dx * s + dy * c
    return {"distance_m": round(math.hypot(dx, dy), 3), "bearing_deg": round(math.degrees(math.atan2(left, fwd)), 1),
            "forward_m": round(fwd, 3), "left_m": round(left, 3)}


def frame_path(rec: dict, data_dir: str) -> Optional[str]:
    """The decision's own (newest) frame: rgb_relpaths (relative to the dataset dir, survives a
    merge) first, else rgb_paths as stored."""
    rel = rec.get("rgb_relpaths") or []
    if rel:
        return os.path.join(data_dir, rel[-1])
    paths = rec.get("rgb_paths") or []
    if paths:
        p = paths[-1]
        return p if os.path.isabs(p) or os.path.exists(p) else os.path.join(data_dir, p)
    return None


def load_depth(rec: dict, src: str, data_dir: str):
    """The frame's depth image (metres, inf = no hit): the record's depth_relpaths, else the file
    next to the frame (isaac_bridge.depth_path_for); None if the bridge saved none."""
    from vlm_jetracer.sim.isaac_bridge import depth_path_for, load_depth_png16
    rel = (rec.get("depth_relpaths") or [None])[-1]
    p = os.path.join(data_dir, rel) if rel else depth_path_for(src)
    return load_depth_png16(p) if os.path.exists(p) else None


def render_overlay(img: Image.Image, id_map, K, T, colors, depth=None) -> Image.Image:
    kw = {} if depth is None else {"depth": depth}
    return render_camera_overlay(img, id_map, K, T, colors=colors, **kw)


def build_sample(rec: dict, lab: dict, data_dir: str, out_dir: str, split: str, k: int, seed: int,
                 write_image: bool = True, use_depth: bool = True) -> Tuple[Optional[dict], str]:
    """One VLM sample, or (None, reason) when the record cannot be used."""
    cam = rec.get("camera")
    src = frame_path(rec, data_dir)
    if not cam or src is None:
        return None, "no_camera"
    if not os.path.exists(src):
        return None, "frame_missing"
    cands = record_candidates(rec)
    offered = [c for c in cands if c.kind == CandidateKind.STOP or c.uid == "stop" or c.valid]
    uids = {c.uid for c in offered}
    best = lab["best_uid"]
    if best not in uids:
        return None, "best_not_offered"
    rng = random.Random(sample_seed(seed, rec["record_id"], k))
    ids = assign_ids(offered, rng)
    colors = assign_colors(ids, rng)
    K, T = cam["K"], cam["T_cam_to_world"]
    img = Image.open(src).convert("RGB")
    W, H = img.size
    depth = load_depth(rec, src, data_dir) if use_depth else None
    if depth is not None and depth.shape != (H, W):
        depth = None
    vis, frac, in_fov = {}, {}, {}
    for letter, c in ids.items():
        if letter == "STOP":
            continue
        vis[letter], f, in_fov[letter] = visibility(c, K, T, W, H, depth)
        frac[letter] = round(f, 3)
    uid_to_letter = {c.uid: letter for letter, c in ids.items()}
    answer = uid_to_letter[best]
    acceptable = [uid_to_letter[u] for u in lab.get("acceptable_uids", []) if u in uid_to_letter]
    gu, gv, gok = project_ground([(rec["goal"]["x"], rec["goal"]["y"])], K, T)
    goal_px = [round(float(gu[0]), 1), round(float(gv[0]), 1)] if (gok[0] and 0 <= gu[0] < W and 0 <= gv[0] < H) else None
    sid = f"{rec['record_id']}_s{k}"
    rel_img = os.path.join("images", split, f"{sid}.png")
    if write_image:
        os.makedirs(os.path.join(out_dir, "images", split), exist_ok=True)
        render_overlay(img, ids, K, T, colors, depth).save(os.path.join(out_dir, rel_img))
    letters = sorted(k_ for k_ in ids if k_ != "STOP")
    n_driving = len(letters)
    sample = {
        "sample_id": sid, "record_id": rec["record_id"], "scene_hash": rec["scene_hash"],
        "level": rec.get("level"), "split": split, "shuffle": k,
        "image": rel_img if write_image else None, "image_size": [W, H],
        "prompt_version": prompt_version(),
        "inputs": {
            "options": letters + (["STOP"] if "STOP" in ids else []),
            "goal": dict(goal_in_car_frame(rec["ego"], rec["goal"]), in_view_px=goal_px),
            "ego_speed_mps": round(float(rec["ego"].get("v", 0.0)), 3),
            "visible": vis, "visible_frac": frac, "in_fov": in_fov,
            "hidden_letters": [x for x in letters if not vis[x]],
        },
        "target": {"answer_letter": answer, "acceptable_letters": acceptable,
                   "answer_visible": True if answer == "STOP" else vis[answer]},
        "meta": {"id_map": {x: c.uid for x, c in ids.items()}, "colors": colors,
                 "seed": sample_seed(seed, rec["record_id"], k),
                 "source_frame": os.path.relpath(src, data_dir),
                 "source_depth": (rec.get("depth_relpaths") or [None])[-1], "rgb_times": rec.get("rgb_times", []),
                 "t": rec.get("t"), "K": K, "T_cam_to_world": T,
                 "depth_used": depth is not None, "n_driving": n_driving, "multi_option": n_driving + int("STOP" in ids) >= 2,
                 "is_hard": lab.get("is_hard")},
    }
    return sample, "ok"


# ---------------------------------------------------------------------------- difficulty meta (4.10b)
HAZARD_NEAR_M = 0.9            # actor centre within this of an unsafe path point at the same time = its hazard
CAM_IN_EGO = (0.2914, 0.04, 0.21)   # camera position in the ego (rear-axle) frame, measured on isaac_v0 records
_CAM_BASE = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # USD camera axes at yaw 0


def camera_from_ego(ego: dict) -> np.ndarray:
    """Approximate camera-to-world (USD convention) from the ego pose, for records without a camera
    (2D pilots). Matches IsaacBridge.camera_extrinsics() up to the +-2 cm height jitter."""
    c, s_ = math.cos(ego["yaw"]), math.sin(ego["yaw"])
    Rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = Rz @ _CAM_BASE
    T[:3, 3] = [ego["x"] + c * CAM_IN_EGO[0] - s_ * CAM_IN_EGO[1], ego["y"] + s_ * CAM_IN_EGO[0] + c * CAM_IN_EGO[1],
                CAM_IN_EGO[2]]
    return T


def actor_visible(x: float, y: float, kind: str, K, T, W: int, H: int, depth=None, tol_m: float = 0.35) -> bool:
    """Is any part of an actor standing at (x, y) in the image (and, with depth, not hidden behind
    something nearer)? Samples its vertical axis +-0.2 m (person 0.2-1.5 m high, vehicle 0.05-0.2 m)."""
    zs = (0.2, 0.6, 1.0, 1.4) if kind == "pedestrian" else (0.05, 0.15, 0.25)
    pts = np.array([[x + dx, y + dy, z, 1.0] for z in zs for dx, dy in ((0, 0), (0.2, 0), (-0.2, 0), (0, 0.2), (0, -0.2))]).T
    c = np.linalg.inv(np.asarray(T, float)) @ pts
    xx, yy, zz = c[0], -c[1], -c[2]
    ok = zz > 0.15
    K = np.asarray(K, float)
    u = K[0, 0] * xx / np.where(ok, zz, 1) + K[0, 2]
    v = K[1, 1] * yy / np.where(ok, zz, 1) + K[1, 2]
    inside = ok & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if depth is not None and inside.any():
        ui = np.clip(u.astype(int), 0, W - 1)
        vi = np.clip(v.astype(int), 0, H - 1)
        inside = inside & (depth[vi, ui] >= zz - tol_m)
    return bool(inside.any())


def difficulty(driving_uids: List[str], lab: dict) -> Tuple[bool, List[str], float]:
    """(choice_matters, unsafe driving uids, always-drive safe-pick). Unsafe = not in the expert's
    acceptable set (true-future collision, a too-close pass, or clearly worse cost). choice_matters =
    at least one offered DRIVING option is unsafe (so "any drive answer" is not automatically right).
    Always-drive safe-pick = chance that a uniformly random driving option is acceptable (STOP if
    there is no driving option)."""
    acc = set(lab.get("acceptable_uids", []))
    unsafe = [u for u in driving_uids if u not in acc]
    ad = (sum(u in acc for u in driving_uids) / len(driving_uids)) if driving_uids else float("stop" in acc)
    return bool(unsafe), unsafe, ad


def sample_weight(choice_matters: bool, best_stop: bool, n_driving: int) -> float:
    """Suggested training oversampling weight (documented in planC 4.10b):
    1 + 2 * choice_matters + 2 * (best is STOP while a driving option exists); 0.25 when STOP is the
    only option (nothing to choose)."""
    if n_driving == 0:
        return 0.25
    return 1.0 + 2.0 * float(choice_matters) + 2.0 * float(best_stop)


def difficulty_meta(rec: dict, lab: dict, priv: Optional[dict], tier: str, K=None, T=None, W: int = 640,
                    H: int = 480, depth=None) -> dict:
    """The tier / difficulty fields added to sample["meta"] (privileged: labels + true futures; never
    prompt input). hazard = actors whose TRUE future comes within HAZARD_NEAR_M of an unsafe path at the
    same time; hazard_visible = one of them is visible in the decision frame (current pose, depth
    occlusion if available). hazard_kind "static" = unsafe paths with no actor nearby (worse geometry /
    progress); then hazard_visible = some unsafe path is in the field of view. "none" = no unsafe path."""
    cands = {c.uid: c for c in record_candidates(rec)}
    driving = [u for u, c in cands.items() if c.kind != CandidateKind.STOP and u != "stop" and c.valid]
    cm, unsafe, ad = difficulty(driving, lab)
    best_stop = lab["best_uid"] == "stop"
    if K is None:
        K = rec.get("camera", {}).get("K")
        T = rec.get("camera", {}).get("T_cam_to_world")
    if K is None:
        from vlm_jetracer.sim.isaac_bridge import camera_intrinsics
        K, T = camera_intrinsics(), camera_from_ego(rec["ego"])
    hz = set()
    futures = (priv or {}).get("gt_actor_futures", [])
    for uid in unsafe:
        pts = cands[uid].points
        for f in futures:
            fut = f["future"]
            if not fut:
                continue
            t0 = fut[0][0]
            for p in pts[::2]:
                i = min(max(int(round((p.t - t0) / 0.1)), 0), len(fut) - 1)
                if math.hypot(fut[i][1] - p.x, fut[i][2] - p.y) < HAZARD_NEAR_M:
                    hz.add(f["actor_id"])
                    break
    kinds = {a["actor_id"]: a.get("kind", "unknown") for a in rec.get("actors", [])}
    now = {a["actor_id"]: a["history"][-1] for a in rec.get("actors", []) if a.get("history")}
    vis_actors = [a for a in sorted(hz) if a in now and
                  actor_visible(now[a][1], now[a][2], kinds.get(a, "pedestrian"), K, T, W, H, depth)]
    if not unsafe:
        kind, hv = "none", False
    elif hz:
        kind, hv = "actor", bool(vis_actors)
    else:
        kind = "static"
        hv = False
        for uid in unsafe:
            hv = hv or visibility(cands[uid], K, T, W, H)[2]
    any_actor_visible = any(actor_visible(p[1], p[2], kinds.get(a, "pedestrian"), K, T, W, H, depth)
                            for a, p in now.items())
    return {"tier": tier, "category": rec.get("category", "base"), "choice_matters": cm,
            "n_unsafe_driving": len(unsafe), "always_drive_safe": round(ad, 4),
            "hazard_kind": kind, "hazard_actors": sorted(hz), "hazard_visible": hv,
            "any_actor_visible": any_actor_visible,
            "sample_weight": sample_weight(cm, best_stop, len(driving))}


def add_difficulty_meta(sample: dict, rec: dict, lab: dict, priv: Optional[dict], data_dir: str, tier: str,
                        use_depth: bool = True) -> dict:
    src = frame_path(rec, data_dir)
    depth = load_depth(rec, src, data_dir) if (use_depth and src) else None
    W, H = sample.get("image_size") or (640, 480)
    if depth is not None and depth.shape != (H, W):
        depth = None
    sample["meta"].update(difficulty_meta(rec, lab, priv, tier, sample["meta"]["K"], sample["meta"]["T_cam_to_world"],
                                          W, H, depth))
    return sample


def augment(data_dir: str, out_dir: Optional[str] = None, tier: str = "easy", splits=SPLITS) -> dict:
    """Add the difficulty meta fields to already-built samples IN PLACE of the JSONL lines, without
    re-rendering any image and without changing any existing field (isaac_v0, 2026-12-10)."""
    out_dir = out_dir or os.path.join(data_dir, "vlm")
    recs = load_by_id(os.path.join(data_dir, "records.jsonl"))
    labels = {r: d["label"] for r, d in load_by_id(os.path.join(data_dir, "labels.jsonl")).items()}
    priv = load_by_id(os.path.join(data_dir, "privileged.jsonl"))
    n = collections.Counter()
    for split in splits:
        p = os.path.join(out_dir, f"{split}.jsonl")
        if not os.path.exists(p):
            continue
        tmp = p + ".tmp"
        with open(p) as fin, open(tmp, "w") as fout:
            for line in fin:
                s = json.loads(line)
                rid = s["record_id"]
                add_difficulty_meta(s, recs[rid], labels[rid], priv.get(rid), data_dir, tier,
                                    bool(s["meta"].get("depth_used", True)))
                fout.write(json.dumps(s, separators=(",", ":")) + "\n")
                n[split] += 1
        os.replace(tmp, p)
    m_path = os.path.join(out_dir, "manifest.json")
    if os.path.exists(m_path):
        m = json.load(open(m_path))
        m["tier"] = tier
        m["difficulty_meta_added"] = "2026-12-10 (augment: images and existing fields unchanged)"
        json.dump(m, open(m_path, "w"), indent=1)
    return dict(n)


def keep_stratum(meta: dict, lab: dict) -> str:
    """Difficulty stratum of a record for the tier filter: only_stop (no driving option), stop (best
    is STOP while a driving option exists), cm (some driving option unsafe), easy (any drive is fine)."""
    if meta["sample_weight"] == 0.25:
        return "only_stop"
    if lab["best_uid"] == "stop":
        return "stop"
    return "cm" if meta["choice_matters"] else "easy"


def keep_record(record_id: str, p: float, seed: int = 0) -> bool:
    """Deterministic keep with probability p (hash of the record id; same answer on every run)."""
    if p >= 1.0:
        return True
    u = int(hashlib.sha1(f"keep:{seed}:{record_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return u < p


def read_split(data_dir: str, split: str) -> List[str]:
    p = os.path.join(data_dir, "splits", f"{split}.txt")
    if not os.path.exists(p):
        return []
    return [line.strip() for line in open(p) if line.strip()]


def build(data_dir: str, out_dir: Optional[str] = None, n_shuffles: int = 1, seed: int = 0,
          splits=SPLITS, write_images: bool = True, use_depth: bool = True, limit: Optional[int] = None,
          tier: Optional[str] = None, keep: Optional[Dict[str, float]] = None) -> dict:
    out_dir = out_dir or os.path.join(data_dir, "vlm")
    os.makedirs(out_dir, exist_ok=True)
    recs = load_by_id(os.path.join(data_dir, "records.jsonl"))
    labels = {r: d["label"] for r, d in load_by_id(os.path.join(data_dir, "labels.jsonl")).items()}
    priv = load_by_id(os.path.join(data_dir, "privileged.jsonl"))
    manifest = {"data": data_dir, "n_shuffles": n_shuffles, "seed": seed, "use_depth": use_depth,
                "prompt_version": prompt_version(), "splits": {}}
    if tier:
        manifest["tier"] = tier
    if keep:
        manifest["keep"] = keep
    for split in splits:
        ids = read_split(data_dir, split)
        if limit is not None:
            ids = ids[:limit]
        st = collections.Counter()
        answers, n_driving, levels = collections.Counter(), collections.Counter(), collections.Counter()
        tmp = os.path.join(out_dir, f"{split}.jsonl.tmp")
        with open(tmp, "w") as f:
            for rid in ids:
                rec = recs.get(rid)
                if rec is None:
                    st["skip_record_missing"] += 1
                    continue
                if rid not in labels:
                    st["skip_unlabelled"] += 1
                    continue
                if keep:                                   # difficulty filter (medium / hard tiers)
                    src = frame_path(rec, data_dir)
                    dm = difficulty_meta(rec, labels[rid], priv.get(rid), tier or "",
                                         depth=load_depth(rec, src, data_dir) if (use_depth and src) else None)
                    stratum = keep_stratum(dm, labels[rid])
                    st[f"raw_{stratum}"] += 1
                    if not keep_record(rid, keep.get(stratum, 1.0), seed):
                        st[f"filtered_{stratum}"] += 1
                        continue
                for k in range(n_shuffles):
                    s, why = build_sample(rec, labels[rid], data_dir, out_dir, split, k, seed,
                                          write_images, use_depth)
                    if s is None:
                        st[f"skip_{why}"] += 1
                        break
                    if tier:
                        add_difficulty_meta(s, rec, labels[rid], priv.get(rid), data_dir, tier, use_depth)
                    f.write(json.dumps(s, separators=(",", ":")) + "\n")
                    st["samples"] += 1
                    if k == 0:
                        st["records"] += 1
                        st["multi_option"] += int(s["meta"]["multi_option"])
                        st["multi_driving"] += int(s["meta"]["n_driving"] >= 2)
                        st["answer_stop"] += int(s["target"]["answer_letter"] == "STOP")
                        st["answer_hidden"] += int(not s["target"]["answer_visible"])
                        st["has_hidden"] += int(bool(s["inputs"]["hidden_letters"]))
                        st["paths"] += s["meta"]["n_driving"]
                        st["paths_hidden"] += len(s["inputs"]["hidden_letters"])
                        st["goal_in_view"] += int(s["inputs"]["goal"]["in_view_px"] is not None)
                        answers["STOP" if s["target"]["answer_letter"] == "STOP" else "drive"] += 1
                        n_driving[s["meta"]["n_driving"]] += 1
                        levels[str(s["level"])] += 1
        os.replace(tmp, os.path.join(out_dir, f"{split}.jsonl"))
        manifest["splits"][split] = dict(st, answers=dict(answers),
                                         n_driving=dict(sorted(n_driving.items())), levels=dict(sorted(levels.items())))
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def write_report(out_dir: str, report_dir: str, n_grid: int = 12, seed: int = 0) -> str:
    """Sample-overlay grid PNG (+ per-sample answer captions, for humans only) and stats.md from the
    built samples and the manifest. Returns the stats text."""
    from PIL import ImageDraw
    os.makedirs(report_dir, exist_ok=True)
    m = json.load(open(os.path.join(out_dir, "manifest.json")))
    rows = []
    for split in m["splits"]:
        p = os.path.join(out_dir, f"{split}.jsonl")
        if os.path.exists(p):
            rows += [json.loads(x) for x in open(p)]
    rows = [r for r in rows if r["shuffle"] == 0 and r["image"]]
    rng = random.Random(seed)
    multi = [r for r in rows if r["meta"]["n_driving"] >= 2]
    pick = rng.sample(multi, min(len(multi), n_grid * 2 // 3))
    rest = [r for r in rows if r not in pick]
    pick += rng.sample(rest, min(len(rest), n_grid - len(pick)))
    if pick:
        cols = 3
        w, h = 640 // 2, 480 // 2
        grid = Image.new("RGB", (cols * w, ((len(pick) + cols - 1) // cols) * (h + 18)), "white")
        d = ImageDraw.Draw(grid)
        for i, r in enumerate(pick):
            im = Image.open(os.path.join(out_dir, r["image"])).convert("RGB").resize((w, h))
            x, y = (i % cols) * w, (i // cols) * (h + 18)
            grid.paste(im, (x, y))
            hid = ",".join(r["inputs"]["hidden_letters"]) or "-"
            d.text((x + 4, y + h + 3), f"{r['record_id']} L{r['level']} ans={r['target']['answer_letter']} "
                   f"ok={','.join(r['target']['acceptable_letters'])} hidden={hid}", fill="black")
        grid.save(os.path.join(report_dir, "sample_grid.png"))
    lines = ["# Isaac VLM dataset stats", "", f"source: `{m['data']}`, shuffles {m['n_shuffles']}, "
             f"depth occlusion {m.get('use_depth')}, prompt_version {m['prompt_version']}", "",
             "| split | records | multi-option (>=2 incl. STOP) | >=2 driving | best STOP | best drive | "
             "records with a hidden option | answer hidden | hidden paths / paths | goal in view | levels |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    tot = collections.Counter()
    for split, st in m["splits"].items():
        n = st.get("records", 0)
        for k in ("records", "multi_option", "multi_driving", "answer_stop", "has_hidden", "answer_hidden",
                  "paths_hidden", "paths", "goal_in_view"):
            tot[k] += st.get(k, 0)
        lines.append(f"| {split} | {n} | {st.get('multi_option', 0)} | {st.get('multi_driving', 0)} | "
                     f"{st.get('answer_stop', 0)} | {n - st.get('answer_stop', 0)} | {st.get('has_hidden', 0)} | "
                     f"{st.get('answer_hidden', 0)} | {st.get('paths_hidden', 0)}/{st.get('paths', 0)} | "
                     f"{st.get('goal_in_view', 0)} | {st.get('levels', {})} |")
    n = tot["records"]
    lines.append(f"| **all** | {n} | {tot['multi_option']} | {tot['multi_driving']} | {tot['answer_stop']} | "
                 f"{n - tot['answer_stop']} | {tot['has_hidden']} | {tot['answer_hidden']} | "
                 f"{tot['paths_hidden']}/{tot['paths']} | {tot['goal_in_view']} | |")
    skips = {s: {k: v for k, v in st.items() if k.startswith("skip_")} for s, st in m["splits"].items()}
    lines += ["", f"skipped: {skips}", "", "Driving options per record: " +
              ", ".join(f"{s}: {st.get('n_driving', {})}" for s, st in m["splits"].items())]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(report_dir, "stats.md"), "w") as f:
        f.write(text)
    return text


# ---------------------------------------------------------------------------- tier reports (4.10b)
def load_samples(out_dir: str, splits=SPLITS) -> Dict[str, List[dict]]:
    out = {}
    for split in splits:
        p = os.path.join(out_dir, f"{split}.jsonl")
        out[split] = [json.loads(x) for x in open(p)] if os.path.exists(p) else []
    return out


def baseline_picks(s: dict) -> Dict[str, Dict[str, float]]:
    """Expected pick distribution {option: prob} of each reference baseline for one sample."""
    opts = s["inputs"]["options"]
    letters = [o for o in opts if o != "STOP"]
    return {"always_drive": ({x: 1.0 / len(letters) for x in letters} if letters else {"STOP": 1.0}),
            "always_first_letter": ({min(letters): 1.0} if letters else {"STOP": 1.0}),
            "random_option": {x: 1.0 / len(opts) for x in opts},
            "always_stop": {"STOP": 1.0}}


def baseline_metrics(samples: List[dict]) -> Dict[str, dict]:
    """exact / safe-pick (all and choice_matters subset), STOP recall / precision / pick rate."""
    res = {}
    for name in ("always_drive", "always_first_letter", "random_option", "always_stop"):
        c = collections.Counter()
        for s in samples:
            pk = baseline_picks(s)[name]
            ans, acc = s["target"]["answer_letter"], set(s["target"]["acceptable_letters"])
            ex = pk.get(ans, 0.0)
            sf = sum(p for o, p in pk.items() if o in acc)
            cm = bool(s["meta"].get("choice_matters"))
            c["n"] += 1
            c["exact"] += ex
            c["safe"] += sf
            if cm:
                c["n_cm"] += 1
                c["exact_cm"] += ex
                c["safe_cm"] += sf
            if s["meta"]["n_driving"] >= 2:
                c["n_2d"] += 1
                c["safe_2d"] += sf
            ps = pk.get("STOP", 0.0)
            c["pick_stop"] += ps
            if ans == "STOP":
                c["n_stop"] += 1
                c["stop_hit"] += ps
        d = lambda a, b: round(c[a] / c[b], 3) if c[b] else None
        res[name] = {"n": c["n"], "exact": d("exact", "n"), "safe": d("safe", "n"), "n_cm": c["n_cm"],
                     "exact_cm": d("exact_cm", "n_cm"), "safe_cm": d("safe_cm", "n_cm"),
                     "safe_2drv": d("safe_2d", "n_2d"), "stop_recall": d("stop_hit", "n_stop"),
                     "stop_precision": d("stop_hit", "pick_stop"), "stop_pick": d("pick_stop", "n")}
    return res


def difficulty_stats(samples: List[dict]) -> dict:
    rows = [s for s in samples if s["shuffle"] == 0]
    n = len(rows)
    if not n:
        return {"records": 0}
    cm = [s for s in rows if s["meta"].get("choice_matters")]
    risky = [s for s in rows if s["meta"].get("hazard_kind") == "actor"]
    return {"records": n, "scenes": len({s["scene_hash"] for s in rows}),
            "choice_matters": round(len(cm) / n, 3),
            "always_drive_safe": round(sum(s["meta"]["always_drive_safe"] for s in rows) / n, 3),
            "best_stop": round(sum(s["target"]["answer_letter"] == "STOP" for s in rows) / n, 3),
            "best_stop_with_drive_option": round(sum(s["target"]["answer_letter"] == "STOP" and s["meta"]["n_driving"] > 0
                                                     for s in rows) / n, 3),
            "only_stop_offered": round(sum(s["meta"]["n_driving"] == 0 for s in rows) / n, 3),
            "ge2_driving": round(sum(s["meta"]["n_driving"] >= 2 for s in rows) / n, 3),
            "hazard_visible_of_cm": round(sum(bool(s["meta"]["hazard_visible"]) for s in cm) / len(cm), 3) if cm else None,
            "hazard_actor_visible_of_actor_hazard": round(sum(bool(s["meta"]["hazard_visible"]) for s in risky) / len(risky), 3) if risky else None,
            "answer_path_hidden": round(sum(not s["target"]["answer_visible"] for s in rows) / n, 3),
            "mean_sample_weight": round(sum(s["meta"]["sample_weight"] for s in rows) / n, 3)}


def _md_table(rows: List[dict], keys: List[str], first: str) -> List[str]:
    out = ["| " + first + " | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
    for name, r in rows:
        out.append(f"| {name} | " + " | ".join("" if r.get(k) is None else str(r.get(k)) for k in keys) + " |")
    return out


def contact_sheet(out_dir: str, samples: List[dict], path: str, per_cat: int = 4, seed: int = 0) -> None:
    """One row per category: per_cat overlays (choice-matters ones first), caption = answer, acceptable,
    hazard visible (human check only)."""
    from PIL import ImageDraw
    rng = random.Random(seed)
    by = collections.defaultdict(list)
    for s in samples:
        if s["shuffle"] == 0 and s["image"]:
            by[s["meta"].get("category", "base")].append(s)
    cats = sorted(by)
    if not cats:
        return
    w, h, cap = 320, 240, 26
    sheet = Image.new("RGB", (per_cat * w, len(cats) * (h + cap)), "white")
    d = ImageDraw.Draw(sheet)
    for r, cat in enumerate(cats):
        pool = by[cat]
        cm = [s for s in pool if s["meta"].get("choice_matters")]
        pick = rng.sample(cm, min(len(cm), per_cat - 1))
        rest = [s for s in pool if s not in pick]
        pick += rng.sample(rest, min(len(rest), per_cat - len(pick)))
        for i, s in enumerate(pick):
            im = Image.open(os.path.join(out_dir, s["image"])).convert("RGB").resize((w, h))
            x, y = i * w, r * (h + cap)
            sheet.paste(im, (x, y))
            d.text((x + 3, y + h + 1), f"{cat} {s['record_id'][-7:]} ans={s['target']['answer_letter']} "
                   f"ok={','.join(s['target']['acceptable_letters'])}", fill="black")
            d.text((x + 3, y + h + 13), f"cm={int(bool(s['meta'].get('choice_matters')))} hz={s['meta'].get('hazard_kind')}"
                   f"/{'vis' if s['meta'].get('hazard_visible') else 'not-vis'} n_drv={s['meta']['n_driving']}", fill="black")
    sheet.save(path)


def write_tier_report(out_dir: str, report_dir: str, tier: str, seed: int = 0) -> str:
    """stats.md (difficulty per split / category), baselines.md (val / test), sample_grid.png,
    contact_sheet.png for one tier."""
    os.makedirs(report_dir, exist_ok=True)
    by_split = load_samples(out_dir)
    allrows = [s for v in by_split.values() for s in v]
    keys = ["records", "scenes", "choice_matters", "always_drive_safe", "best_stop", "best_stop_with_drive_option",
            "only_stop_offered", "ge2_driving", "hazard_visible_of_cm", "hazard_actor_visible_of_actor_hazard",
            "answer_path_hidden", "mean_sample_weight"]
    lines = [f"# Tier `{tier}`: difficulty stats", "", f"samples: `{out_dir}`", "",
             "choice_matters = some offered driving option is not in the expert's acceptable set; always_drive_safe "
             "= expected safe-pick of a uniformly random driving option; hazard_visible_of_cm = share of "
             "choice-matters records whose hazard is visible in the frame (actor hazards: the actor; static: "
             "the unsafe path).", "", "## Per split", ""]
    lines += _md_table([(sp, difficulty_stats(v)) for sp, v in by_split.items()] + [("**all**", difficulty_stats(allrows))],
                       keys, "split")
    cats = sorted({s["meta"].get("category", "base") for s in allrows})
    lines += ["", "## Per category (all splits)", ""]
    lines += _md_table([(c, difficulty_stats([s for s in allrows if s["meta"].get("category", "base") == c])) for c in cats],
                       keys, "category")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(report_dir, "stats.md"), "w") as f:
        f.write(text)
    bkeys = ["n", "exact", "safe", "n_cm", "exact_cm", "safe_cm", "safe_2drv", "stop_recall", "stop_precision", "stop_pick"]
    bl = [f"# Tier `{tier}`: reference baselines (expected values, no model)", "",
          "exact = picks the expert's best; safe = pick in the acceptable set; *_cm = on choice-matters records; "
          "safe_2drv = records with >= 2 driving options; STOP recall / precision / pick rate.", ""]
    for sp in ("val", "test"):
        res = baseline_metrics(by_split.get(sp, []))
        bl += [f"## {sp}", ""] + _md_table(list(res.items()), bkeys, "baseline") + [""]
    vt = by_split.get("val", []) + by_split.get("test", [])
    bl += ["## val + test, per category (always_drive / always_first_letter)", ""]
    crow = []
    for c in cats:
        sub = [s for s in vt if s["meta"].get("category", "base") == c]
        if not sub:
            continue
        r = baseline_metrics(sub)
        crow.append((c, {"n": len(sub), "drive_safe": r["always_drive"]["safe"], "drive_safe_cm": r["always_drive"]["safe_cm"],
                         "first_safe": r["always_first_letter"]["safe"], "first_exact": r["always_first_letter"]["exact"],
                         "random_safe": r["random_option"]["safe"], "stop_safe": r["always_stop"]["safe"]}))
    bl += _md_table(crow, ["n", "drive_safe", "drive_safe_cm", "first_safe", "first_exact", "random_safe", "stop_safe"], "category")
    with open(os.path.join(report_dir, "baselines.md"), "w") as f:
        f.write("\n".join(bl) + "\n")
    m = os.path.join(out_dir, "manifest.json")
    if os.path.exists(m):                         # sample_grid.png via the old report
        write_report(out_dir, report_dir, seed=seed)
        with open(os.path.join(report_dir, "stats.md"), "w") as f:      # keep the tier stats as stats.md
            f.write(text)
    contact_sheet(out_dir, allrows, os.path.join(report_dir, "contact_sheet.png"), seed=seed)
    return text + "\n" + "\n".join(bl)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, help="labelled + split Isaac dataset dir")
    ap.add_argument("--out", help="output dir (default <data>/vlm)")
    ap.add_argument("--n_shuffles", type=int, default=1, help="letter / colour shuffles per record")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    ap.add_argument("--no_images", action="store_true", help="JSONL only (render on the fly later)")
    ap.add_argument("--no_depth", action="store_true", help="ignore depth images (no occlusion)")
    ap.add_argument("--limit", type=int, help="first N records per split (debugging)")
    ap.add_argument("--report", help="also write stats.md + sample_grid.png into this dir")
    ap.add_argument("--tier", help="add tier / difficulty meta fields (easy | medium | hard)")
    ap.add_argument("--keep", nargs="*", default=[], metavar="STRATUM=P",
                    help="difficulty filter: keep probability per stratum (easy, cm, stop, only_stop), "
                         "e.g. --keep easy=0.3 only_stop=0.2 (needs --tier)")
    ap.add_argument("--augment", action="store_true",
                    help="only ADD the --tier difficulty fields to already-built samples (no re-render)")
    a = ap.parse_args(argv)
    out_dir = a.out or os.path.join(a.data, "vlm")
    if a.augment:
        if not a.tier:
            raise SystemExit("--augment needs --tier")
        print(augment(a.data, a.out, a.tier, a.splits))
    else:
        keep = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.keep} or None
        m = build(a.data, a.out, a.n_shuffles, a.seed, a.splits, not a.no_images, not a.no_depth, a.limit, a.tier, keep)
        for split, st in m["splits"].items():
            print(f"{split:10s} {json.dumps(st)}")
    if a.report:
        if a.tier:
            print(write_tier_report(out_dir, a.report, a.tier, seed=a.seed))
        else:
            print(write_report(out_dir, a.report, seed=a.seed))


if __name__ == "__main__":
    main()
