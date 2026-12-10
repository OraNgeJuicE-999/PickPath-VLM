"""Render the candidate overlay image(s) the VLM sees.

Anti-shortcut rules: randomize ID<->candidate assignment and colors per sample, never encode
validity/score visually, keep line style identical across candidates, and draw the ego car,
goal and observed actors (with a short history trail, not predicted futures, unless that is
the ablation).

Three pieces, used together by the selector / dataset:
    ids    = assign_ids(candidates, rng)          {'A': cand, 'B': cand, ..., 'STOP': stop}
    colors = assign_colors(ids, rng)              {'A': '#d62728', ...}  (same colors in every view)
    bev    = render_bev(obs, ids, rng, colors=colors)                    top-down map, PIL.Image
    cam    = render_camera_overlay(rgb, ids, K, T_cam_to_world, colors)  optional, Isaac camera

BEV layout: car-centred and HEADING-UP (the car always points up, so "left" in the image is the
car's left), view_m x view_m metres, the car a bit below the centre. Everything is drawn from the
Observation only (what the car knows), never from privileged futures.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..common.types import Candidate, CandidateKind, Observation

LETTERS = "ABCDEFG"
# Path colors: clearly different from each other and from the fixed colors below.
PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#17becf", "#e377c2", "#8c564b"]
WALL, UNKNOWN, FREE = (140, 140, 140), (215, 215, 215), (255, 255, 255)
ACTOR, TRAIL, CAR, GOAL = "#3a3a3a", "#7a7a7a", "#000000", "#e0a800"
CAR_LEN_M, CAR_W_M = 0.50, 0.30          # Leatherback-sized marker (drawn from the rear axle)
TRAIL_S = 1.0                            # seconds of actor history drawn as a trail
LINE_W = 3                               # same width for every candidate


def _is_stop(c: Candidate) -> bool:
    return c.kind == CandidateKind.STOP or c.uid == "stop"


def assign_ids(candidates: List[Candidate], rng: random.Random) -> Dict[str, Candidate]:
    """Shuffle -> {'A': cand, 'B': ...}. STOP keeps the fixed ID 'STOP'. Store the mapping for labels.

    The letter must carry no information (the generator lists 'normal' first, and it is often
    right), so the driving candidates are shuffled with the caller's rng (same seed -> same
    mapping, so datasets are reproducible). STOP means the same in every scene, so it keeps a fixed,
    meaningful name. The caller's list is never reordered."""
    driving = [c for c in candidates if not _is_stop(c)]
    stop = [c for c in candidates if _is_stop(c)]
    if len(driving) > len(LETTERS):
        raise ValueError(f"{len(driving)} driving candidates, only {len(LETTERS)} letters")
    driving = list(driving)                    # own copy: never reorder the caller's list
    rng.shuffle(driving)
    ids = {LETTERS[i]: c for i, c in enumerate(driving)}
    for c in stop:
        ids["STOP"] = c
    return ids


def assign_colors(id_map: Dict[str, Candidate], rng: random.Random) -> Dict[str, str]:
    """A random, distinct color per driving letter (STOP has no path, so no color). Pass the result
    to every view of the same sample so path B has the same color in the BEV and the camera."""
    pal = list(PALETTE)
    rng.shuffle(pal)
    letters = [k for k in sorted(id_map) if k != "STOP"]
    if len(letters) > len(pal):
        raise ValueError("more candidates than colors")
    return {k: pal[i] for i, k in enumerate(letters)}


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                          # Pillow < 10.1: fixed-size bitmap font
        return ImageFont.load_default()


class _View:
    """World (x, y) <-> pixel (u, v) for a car-centred, heading-up window."""

    def __init__(self, ego, size_px: int, view_m: float, car_frac: float):
        self.ego, self.size = ego, size_px
        self.ppm = size_px / view_m                         # pixels per metre
        self.cu, self.cv = size_px / 2.0, car_frac * size_px   # where the rear axle is drawn
        self.c, self.s = math.cos(ego.yaw), math.sin(ego.yaw)

    def to_px(self, x: float, y: float) -> Tuple[float, float]:
        dx, dy = x - self.ego.x, y - self.ego.y
        fwd = dx * self.c + dy * self.s                     # metres ahead of the car
        left = -dx * self.s + dy * self.c                   # metres to the car's left
        return self.cu - left * self.ppm, self.cv - fwd * self.ppm

    def pixel_world(self) -> Tuple[np.ndarray, np.ndarray]:
        """World coordinates of every pixel centre: (H, W) arrays x, y."""
        v, u = np.mgrid[0:self.size, 0:self.size] + 0.5
        fwd = (self.cv - v) / self.ppm
        left = (self.cu - u) / self.ppm
        return (self.ego.x + fwd * self.c - left * self.s,
                self.ego.y + fwd * self.s + left * self.c)

    def inside(self, u: float, v: float, margin: float = 0.0) -> bool:
        return margin <= u <= self.size - margin and margin <= v <= self.size - margin


def _draw_grid(img: Image.Image, view: _View, grid) -> None:
    """Walls / unknown cells, by sampling the grid at every pixel (exact and fast)."""
    if grid is None:
        return
    wx, wy = view.pixel_world()
    c, s = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
    lx = c * (wx - grid.origin_x) + s * (wy - grid.origin_y)
    ly = -s * (wx - grid.origin_x) + c * (wy - grid.origin_y)
    ix = np.floor(lx / grid.resolution).astype(int)
    iy = np.floor(ly / grid.resolution).astype(int)
    H, W = grid.data.shape
    inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    rgb = np.empty((view.size, view.size, 3), dtype=np.uint8)
    rgb[:] = UNKNOWN                                        # off the map: unknown
    occ = np.zeros_like(inside)
    occ[inside] = grid.data[iy[inside], ix[inside]]
    rgb[inside & ~occ] = FREE
    rgb[occ] = WALL
    img.paste(Image.fromarray(rgb))


def _draw_goal(draw: ImageDraw.ImageDraw, view: _View, goal, font, placed) -> None:
    """A star at the goal, or (if it is off the image) an arrow on the border pointing to it."""
    u, v = view.to_px(goal.x, goal.y)
    r = 9
    if view.inside(u, v, margin=r):
        pts = []
        for k in range(10):
            a = -math.pi / 2 + k * math.pi / 5
            rr = r if k % 2 == 0 else r * 0.45
            pts.append((u + rr * math.cos(a), v + rr * math.sin(a)))
        draw.polygon(pts, fill=GOAL, outline=CAR)
        placed.append((u - r, v - r, u + r, v + r))
        _label_box(draw, (u + r + 24, v), "GOAL", font, CAR, placed, view.size)
        return
    # clamp the direction car -> goal to the border
    du, dv = u - view.cu, v - view.cv
    m = 14
    t = min(((view.size - m - view.cu) / du) if du > 0 else ((m - view.cu) / du) if du < 0 else math.inf,
            ((view.size - m - view.cv) / dv) if dv > 0 else ((m - view.cv) / dv) if dv < 0 else math.inf)
    bu, bv = view.cu + du * t, view.cv + dv * t
    a = math.atan2(dv, du)
    tip = (bu + 10 * math.cos(a), bv + 10 * math.sin(a))
    left = (bu + 8 * math.cos(a + 2.5), bv + 8 * math.sin(a + 2.5))
    right = (bu + 8 * math.cos(a - 2.5), bv + 8 * math.sin(a - 2.5))
    draw.polygon([tip, left, right], fill=GOAL, outline=CAR)
    placed.append((bu - 10, bv - 10, bu + 10, bv + 10))
    _label_box(draw, (bu - 30 * math.cos(a), bv - 30 * math.sin(a)), "GOAL", font, CAR, placed, view.size)


def _draw_actors(draw: ImageDraw.ImageDraw, view: _View, actors) -> None:
    """Observed actors only: a trail through the last TRAIL_S seconds of history + the body now."""
    for a in actors:
        if not a.history:
            continue
        t_now = a.history[-1][0]
        trail = [view.to_px(x, y) for (t, x, y, _) in a.history if t >= t_now - TRAIL_S]
        if len(trail) >= 2:
            draw.line(trail, fill=TRAIL, width=2)
        _, x, y, yaw = a.history[-1]
        fp = a.footprint
        if fp.radius > 0 or (fp.length <= 0 and fp.width <= 0):
            r = max(fp.radius, 0.2) * view.ppm
            u, v = view.to_px(x, y)
            draw.ellipse([u - r, v - r, u + r, v + r], fill=ACTOR)
        else:                                               # vehicle-like actor: oriented rectangle
            hl, hw = fp.length / 2, fp.width / 2
            c, s = math.cos(yaw), math.sin(yaw)
            corners = [(x + c * dl - s * dw, y + s * dl + c * dw)
                       for dl, dw in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))]
            draw.polygon([view.to_px(*p) for p in corners], fill=ACTOR)


def _label_box(draw, xy, text, font, color, placed: List[Tuple[float, float, float, float]], size: int):
    """Write text in a white box with a colored border; nudge it so boxes don't overlap."""
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    w, h = r - l + 8, b - t + 6
    u0, v0 = xy[0] - w / 2, xy[1] - h / 2
    for k in range(12):                                     # try the spot, then small offsets
        du, dv = [(0, 0), (0, -h), (0, h), (w, 0), (-w, 0), (w, -h), (-w, -h), (w, h), (-w, h),
                  (0, -2 * h), (0, 2 * h), (2 * w, 0)][k]
        u = min(max(u0 + du, 1), size - w - 1)
        v = min(max(v0 + dv, 1), size - h - 1)
        box = (u, v, u + w, v + h)
        if all(box[2] < p[0] or box[0] > p[2] or box[3] < p[1] or box[1] > p[3] for p in placed):
            break
    placed.append(box)
    draw.rectangle(box, fill="white", outline=color, width=2)
    draw.text((box[0] + 4 - l, box[1] + 3 - t), text, fill=color, font=font)


def _label_point(px: List[Tuple[float, float]], view: _View) -> Tuple[float, float]:
    """Where to put a path's letter: about 2/3 along (path ends cluster at the goal), inside the image."""
    for f in (0.7, 0.55, 0.85, 0.4, 1.0, 0.25):
        u, v = px[min(len(px) - 1, int(round(f * (len(px) - 1))))]
        if view.inside(u, v, margin=12):
            return u, v
    return px[-1]


def _draw_car(draw: ImageDraw.ImageDraw, view: _View) -> None:
    """Triangle pointing up (the heading), from the rear axle forward."""
    u, v = view.cu, view.cv
    L, W = CAR_LEN_M * view.ppm, CAR_W_M * view.ppm
    draw.polygon([(u, v - L), (u - W / 2, v), (u + W / 2, v)], fill=CAR, outline="white")


def render_bev(obs: Observation, id_map: Dict[str, Candidate], rng: random.Random, size_px: int = 448,
               colors: Optional[Dict[str, str]] = None, view_m: float = 8.0, car_frac: float = 0.65):
    """Top-down local map: grid, ego, goal arrow, actors with trails, labelled candidate polylines -> PIL.Image.

    Layers, back to front: walls / unknown -> actors (+ trails) -> candidate paths (same width,
    colors from `colors` or drawn with rng) -> goal -> letters -> STOP box -> the car on top."""
    if colors is None:
        colors = assign_colors(id_map, rng)
    view = _View(obs.ego, size_px, view_m, car_frac)
    img = Image.new("RGB", (size_px, size_px), FREE)
    _draw_grid(img, view, obs.grid)
    draw = ImageDraw.Draw(img)
    font = _font(max(12, size_px // 28))
    _draw_actors(draw, view, obs.actors)

    letters = [k for k in sorted(id_map) if k != "STOP"]
    paths = {}
    for k in letters:
        pts = id_map[k].points
        px = [view.to_px(p.x, p.y) for p in pts]
        if len(px) == 1:
            px = px * 2
        paths[k] = px
        draw.line(px, fill=colors[k], width=LINE_W, joint="curve")
    placed: List[Tuple[float, float, float, float]] = []
    car_box = (view.cu - 12, view.cv - CAR_LEN_M * view.ppm - 4, view.cu + 12, view.cv + 4)
    placed.append(car_box)                                  # keep letters off the car
    _draw_goal(draw, view, obs.goal, font, placed)          # after the paths, so it stays visible
    for k in letters:
        _label_box(draw, _label_point(paths[k], view), k, font, colors[k], placed, size_px)
    if "STOP" in id_map:
        _label_box(draw, (view.cu + 48, view.cv + 22), "STOP", font, CAR, placed, size_px)
    _draw_car(draw, view)
    return img


def render_camera_overlay(rgb, id_map: Dict[str, Candidate], camera_intrinsics, camera_extrinsics,
                          colors: Optional[Dict[str, str]] = None, rng: Optional[random.Random] = None,
                          z_ground: float = 0.0, min_depth_m: float = 0.15, depth=None,
                          occlusion_tol_m: float = 0.08):
    """Optional: project candidates into the front camera image.

    rgb: PIL.Image or (H, W, 3/4) array. camera_intrinsics: 3x3 K (sim/isaac_bridge.camera_intrinsics).
    camera_extrinsics: 4x4 camera-to-world in the USD camera convention (looks along -Z, +Y up), as
    IsaacBridge.camera_extrinsics() returns. Paths are drawn on the floor (z = z_ground); points
    behind or too close to the camera are dropped, so a path may be cut where it leaves the view.
    Use the SAME colors as the BEV of this sample (assign_colors once, pass to both).

    depth (optional, added 2026-12-09): (H, W) distance to the image plane [m] of the same frame
    (IsaacBridge saves it as <frame>.depth.png; isaac_bridge.load_depth_png16). Path points hidden
    behind something nearer than the floor (a box, a person) by more than occlusion_tol_m (+ 3 %)
    are not drawn, so a path passing behind a box is not painted over the box.
    Labels are kept inside the image on both axes (W and H separately)."""
    img = rgb.copy() if isinstance(rgb, Image.Image) else Image.fromarray(np.asarray(rgb)[..., :3].astype(np.uint8))
    img = img.convert("RGB")
    if colors is None:
        colors = assign_colors(id_map, rng or random.Random(0))
    K = np.asarray(camera_intrinsics, float)
    world_to_cam = np.linalg.inv(np.asarray(camera_extrinsics, float))
    draw = ImageDraw.Draw(img)
    font = _font(max(12, img.width // 32))
    W, H = img.size
    D = None if depth is None else np.asarray(depth, float)
    if D is not None and D.shape[:2] != (H, W):
        raise ValueError(f"render_camera_overlay: depth {D.shape} does not match the image {(H, W)}")
    placed: List[Tuple[float, float, float, float]] = []

    def label(xy, text, color):
        """_label_box with the box clamped to W and H separately (_label_box clamps both to one size)."""
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        w, h = r - l + 8, b - t + 6
        u0, v0 = xy[0] - w / 2, xy[1] - h / 2
        for k in range(12):                                 # try the spot, then small offsets
            du, dv = [(0, 0), (0, -h), (0, h), (w, 0), (-w, 0), (w, -h), (-w, -h), (w, h), (-w, h),
                      (0, -2 * h), (0, 2 * h), (2 * w, 0)][k]
            u = min(max(u0 + du, 1), W - w - 1)
            v = min(max(v0 + dv, 1), H - h - 1)
            box = (u, v, u + w, v + h)
            if all(box[2] < p[0] or box[0] > p[2] or box[3] < p[1] or box[1] > p[3] for p in placed):
                break
        placed.append(box)
        draw.rectangle(box, fill="white", outline=color, width=2)
        draw.text((box[0] + 4 - l, box[1] + 3 - t), text, fill=color, font=font)

    for k in [k for k in sorted(id_map) if k != "STOP"]:
        P = np.array([[p.x, p.y, z_ground, 1.0] for p in id_map[k].points]).T     # (4, N)
        c = world_to_cam @ P
        x, y, z = c[0], -c[1], -c[2]                       # USD camera -> OpenCV (x right, y down, z fwd)
        ok = z > min_depth_m
        u = K[0, 0] * x / np.where(ok, z, 1) + K[0, 2]
        v = K[1, 1] * y / np.where(ok, z, 1) + K[1, 2]
        if D is not None:                                  # hide points behind nearer geometry
            ui = np.clip(np.round(u).astype(int), 0, W - 1)
            vi = np.clip(np.round(v).astype(int), 0, H - 1)
            in_img = ok & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            hidden = in_img & (D[vi, ui] < z - occlusion_tol_m - 0.03 * z)
            ok = ok & ~hidden
        seg: List[Tuple[float, float]] = []
        visible = []
        runs: List[List[Tuple[float, float]]] = [[]]       # in-image runs, split where the path is hidden
        for i in range(len(u)):
            if ok[i] and -W <= u[i] <= 2 * W and -H <= v[i] <= 2 * H:
                seg.append((float(u[i]), float(v[i])))
                if 0 <= u[i] < W and 0 <= v[i] < H:
                    visible.append((float(u[i]), float(v[i])))
                    runs[-1].append(visible[-1])
                elif runs[-1]:
                    runs.append([])
            else:
                if runs[-1]:
                    runs.append([])
                if len(seg) >= 2:
                    draw.line(seg, fill=colors[k], width=LINE_W + 1, joint="curve")
                seg = []
        if len(seg) >= 2:
            draw.line(seg, fill=colors[k], width=LINE_W + 1, joint="curve")
        if visible:
            # Letter at the end of the first visible run (with depth: where the path disappears behind
            # something, which is where it shows its side), else at the last visible point.
            first = next((r for r in runs if len(r) >= 2), None)
            label(first[-1] if first else visible[-1], k, colors[k])
    return img
