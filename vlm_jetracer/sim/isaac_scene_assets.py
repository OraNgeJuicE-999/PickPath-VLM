"""3D look of an Isaac scene for the camera-only VLM: geometry, materials, people, lights, and the
per-scene domain randomisation (DR). Used by sim/isaac_bridge.py.

Two parts:
  * `sample_style(seed, scene)`: PURE Python. Draws every visual choice of a scene (textures, tints,
    heights, lights, which person model, camera-height jitter) from its own RNG seeded by the scene
    seed, so a scene always looks the same and the style never depends on the geometry RNG.
    JSON-serialisable (the bridge stores it as `bridge.style`).
  * `build_visual_scene(stage, root, scene, style, ...)`: authors the USD prims (needs pxr only;
    character references need the Isaac asset root).

Layout (2D scene coordinates; the planner's walls are y < road_lo and y > road_hi):
  - road floor at z = 0, textured;
  - the 2D "wall" bands are drawn as RAISED SIDEWALKS (a kerb of 0.10-0.18 m, as high as the car's
    bumper) with a building wall behind them at |y| 1.0 m beyond the scene edge. Reason: the scene
    generator lets pedestrians stand / walk on those bands (they start 0.1-1.5 m off the road edge),
    so a solid block there would swallow the people. The kerb is the visible "can't drive here" edge;
  - boxes: textured / coloured blocks with the exact 2D footprint and a random height;
  - an end wall 2.5 m past the scene end and one behind the start, so the view is closed;
  - pedestrians: Isaac People characters (skinned), posed procedurally (walk cycle while their
    script moves, standing while it is stopped; see _joint_deltas), moved kinematically.
  - vehicles: physics-stripped Leatherbacks (built by the bridge).
Nothing encodes the answer: colours / textures are random and independent of safety; no markers.
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Optional

import numpy as np

TEXTURE_URL = ("https://omniverse-content-staging.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/"
               "Isaac/Materials/Textures/Patterns/")
TEXTURE_CACHE = os.path.expanduser("~/.cache/vlm_jetracer/textures")

# Curated photo textures (Isaac 6.0 asset server). Values = real-world size of one texture tile [m].
ROAD_TEXTURES = {
    "nv_asphalt_yellow_weathered.jpg": 2.0, "nv_concrete_aged_with_lines.jpg": 2.0,
    "nv_concrete_cutlined_weathered.jpg": 2.0, "nv_concrete_moldspots.jpg": 2.0,
    "nv_granite_tile.jpg": 1.2, "nv_stone_painted_grey.jpg": 1.5, "nv_wood_laminate_tile_light.jpg": 1.5,
    "nv_wood_laminate_tile_dark.jpg": 1.5, "nv_wood_oak_flooring_stained.jpg": 1.5,
    "nv_rubber_woven_charcoal.jpg": 1.0, "nv_concrete_sidewalk_new.jpg": 2.0, "nv_marble.jpg": 1.5,
    "nv_stone_granite_mixed_grey.jpg": 1.5, "nv_tile_square_green.jpg": 1.0,
}
SIDEWALK_TEXTURES = {
    "nv_bricks_pavers_grey.jpg": 1.2, "nv_concrete_sidewalk_new.jpg": 2.0, "nv_brick_tile.jpg": 1.2,
    "nv_tile_hexagonal_various.jpg": 1.0, "nv_granite_tile.jpg": 1.2, "nv_stone_round_various.jpg": 1.0,
    "nv_gravel_grey_leaves.jpg": 1.5, "nv_grass.jpg": 1.5, "nv_artificialgrass_green.jpg": 1.5,
    "nv_tile_hexagonal_green_white.jpg": 1.0,
}
WALL_TEXTURES = {
    "nv_brick_grey.jpg": 1.5, "nv_brick_reclaimed.jpg": 1.5, "nv_brick_red_stacked.jpg": 1.5,
    "nv_stucco_cream.jpg": 2.0, "nv_stucco_red_painted.jpg": 2.0, "nv_stucco_smooth_blue.jpg": 2.0,
    "nv_drywall_painted_aqua.jpg": 2.0, "nv_concrete_painted_red.jpg": 2.0,
    "nv_conctrete_painted_blue_weathered.jpg": 2.0, "nv_wood_siding_black.jpg": 1.5,
    "nv_wood_siding_painted_blue.jpg": 1.5, "nv_wood_siding_weathered_green.jpg": 1.5,
    "nv_wooden_wall.jpg": 1.5, "nv_steel_corrogated_weatered.jpg": 1.5, "nv_wood_fence_distressed.jpg": 1.5,
    "nv_concrete_mosscovered.jpg": 2.0, "nv_foam_geometric_soundproofing.jpg": 1.0,
}
BOX_TEXTURES = {
    "nv_wood_boards_brown.jpg": 0.8, "nv_wood_fence_nonuniform.jpg": 0.8, "nv_wood_ipe_sunbleached.jpg": 0.8,
    "nv_plastic_blue.jpg": 0.6, "nv_steel_corrogated_weatered.jpg": 0.8, "nv_metal_grate_square.jpg": 0.5,
    "nv_concrete_red_weathered.jpg": 1.0, "nv_stone.jpg": 0.8, "nv_fabric_square_grid.jpg": 0.5,
    "nv_weave_distressed.jpg": 0.6, "nv_wood_siding_paintpeeling.jpg": 0.8, "nv_plastic_foam.jpg": 0.6,
}
ALL_TEXTURES = set(ROAD_TEXTURES) | set(SIDEWALK_TEXTURES) | set(WALL_TEXTURES) | set(BOX_TEXTURES)

# Isaac People characters (Reallusion rig, same skeleton as the Isaac People animations).
CHARACTERS = [
    "F_Business_02/F_Business_02.usd", "F_Medical_01/F_Medical_01.usd", "M_Medical_01/M_Medical_01.usd",
    "female_adult_police_01_new/female_adult_police_01_new.usd", "female_adult_police_02/female_adult_police_02.usd",
    "female_adult_police_03_new/female_adult_police_03_new.usd",
    "male_adult_construction_01_new/male_adult_construction_01_new.usd",
    "male_adult_construction_03/male_adult_construction_03.usd",
    "male_adult_construction_05_new/male_adult_construction_05_new.usd",
    "male_adult_police_04/male_adult_police_04.usd",
]
CHARACTER_DIR = "/Isaac/People/Characters/"

# Layout constants [m]
BUILDING_GAP = 1.0        # building wall inner face this far beyond y = 0 and y = H
WALL_T = 0.3
END_GAP = 2.5             # end wall this far past x = W; back wall this far behind x = 0
FLOOR_MARGIN = 4.0


def texture_path(name: str) -> str:
    """Local cached copy if present (scripts/isaac_fetch_assets.py), else the asset-server URL."""
    p = os.path.join(TEXTURE_CACHE, name)
    return p if os.path.isfile(p) else TEXTURE_URL + name


# ---------------------------------------------------------------------------- DR (pure Python)
def _tint(rng, sat_max=0.25, v_lo=0.75, v_hi=1.15):
    """Mild random colour multiplier for a photo texture (keeps it photographic)."""
    h = rng.uniform(0, 1)
    s = rng.uniform(0, sat_max)
    v = rng.uniform(v_lo, v_hi)
    return [round(float(c), 3) for c in _hsv(h, s, v)]


def _hsv(h, s, v):
    i = int(h * 6) % 6
    f = h * 6 - int(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    return [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]


def _surface(rng, table: Dict[str, float], p_plain: float, sat_max=0.25, horizontal: bool = False):
    """A surface material: a tinted photo texture, or (prob p_plain) a plain colour."""
    if rng.random() < p_plain:
        return {"texture": None, "color": [round(float(c), 3) for c in _hsv(rng.uniform(0, 1), rng.uniform(0, 0.6),
                                                                         rng.uniform(0.25, 0.9))],
                "tile_m": 1.0, "roughness": round(float(rng.uniform(0.4, 0.95)), 3), "metallic": 0.0}
    names = sorted(table)
    name = names[int(rng.integers(len(names)))]
    return {"texture": name, "color": _tint(rng, sat_max), "tile_m": round(float(table[name] * rng.uniform(0.7, 1.4)), 3),
            "roughness": round(float(rng.uniform(0.5, 0.95)), 3), "metallic": 0.0,
            "uv_rot": round(float(rng.uniform(0, 2 * math.pi)) if horizontal else 0.0, 3),
            "uv_off": [round(float(rng.uniform(0, 1)), 3), round(float(rng.uniform(0, 1)), 3)]}


def sample_style(seed: int, scene: dict) -> dict:
    """Every visual choice of a scene, from its own RNG (scene seed + a fixed salt)."""
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 0x15AAC])
    style = {
        "road": _surface(rng, ROAD_TEXTURES, p_plain=0.1, horizontal=True),
        "sidewalk": _surface(rng, SIDEWALK_TEXTURES, p_plain=0.1, horizontal=True),
        "wall": _surface(rng, WALL_TEXTURES, p_plain=0.1),
        "end_wall": _surface(rng, WALL_TEXTURES, p_plain=0.1),
        "kerb_h": round(float(rng.uniform(0.10, 0.18)), 3),
        "wall_h": round(float(rng.uniform(0.8, 2.5)), 3),
        "boxes": [],
        "people": {},
        "light": {
            "dome_intensity": round(float(rng.uniform(400, 1400)), 1),
            "dome_temp_k": round(float(rng.uniform(4000, 9000)), 0),
            "sun_intensity": round(float(rng.uniform(0, 3500)), 1),
            "sun_temp_k": round(float(rng.uniform(3200, 6500)), 0),
            "sun_elev_deg": round(float(rng.uniform(25, 80)), 1),
            "sun_azim_deg": round(float(rng.uniform(0, 360)), 1),
            "sun_angle_deg": round(float(rng.uniform(0.5, 4.0)), 2),     # softness of shadows
        },
        "camera_dz": round(float(rng.uniform(-0.02, 0.02)), 4),          # camera height jitter [m]
    }
    # sky / ambient tint: from clear blue through overcast grey to warm haze
    style["light"]["dome_color"] = [round(float(c), 3) for c in _hsv(rng.uniform(0.05, 0.62), rng.uniform(0.0, 0.45), 1.0)]
    for _ in scene.get("boxes", []):
        surf = _surface(rng, BOX_TEXTURES, p_plain=0.45, sat_max=0.5)
        surf["height"] = round(float(rng.uniform(0.3, 0.95)), 3)
        style["boxes"].append(surf)
    chars = list(range(len(CHARACTERS)))
    rng.shuffle(chars)
    for k, a in enumerate(scene.get("actors", [])):
        if a["kind"] == "pedestrian":
            style["people"][a["id"]] = {"character": CHARACTERS[chars[k % len(chars)]],
                                        "height_m": round(float(rng.uniform(1.55, 1.90)), 3),
                                        "anim_phase": round(float(rng.uniform(0, 1)), 3)}
    return style


# ---------------------------------------------------------------------------- USD authoring
def box_mesh(stage, path: str, x0, x1, y0, y1, z0, z1, tile_m: float = 1.0, faces: str = "+x-x+y-y+z",
             uv_rot: float = 0.0, uv_off=(0.0, 0.0)):
    """Axis-aligned box as a Mesh with world-scaled UVs (texture tile = tile_m metres), rotated by
    uv_rot [rad] and shifted by uv_off [tiles] so texture seams don't line up with the road.
    `faces` lists the faces to emit (the bottom is never visible)."""
    from pxr import Gf, Sdf, UsdGeom, Vt
    pts, idx, cnt, st = [], [], [], []
    cr, sr = math.cos(uv_rot), math.sin(uv_rot)

    def quad(corners, uv):
        base = len(pts)
        pts.extend(corners)
        st.extend([(cr * u - sr * v + uv_off[0], sr * u + cr * v + uv_off[1]) for u, v in uv])
        idx.extend([base, base + 1, base + 2, base + 3])
        cnt.append(4)

    s = 1.0 / max(tile_m, 1e-6)
    if "+z" in faces:
        quad([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
             [(x0 * s, y0 * s), (x1 * s, y0 * s), (x1 * s, y1 * s), (x0 * s, y1 * s)])
    if "-y" in faces:
        quad([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
             [(x0 * s, z0 * s), (x1 * s, z0 * s), (x1 * s, z1 * s), (x0 * s, z1 * s)])
    if "+y" in faces:
        quad([(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)],
             [(-x1 * s, z0 * s), (-x0 * s, z0 * s), (-x0 * s, z1 * s), (-x1 * s, z1 * s)])
    if "+x" in faces:
        quad([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
             [(y0 * s, z0 * s), (y1 * s, z0 * s), (y1 * s, z1 * s), (y0 * s, z1 * s)])
    if "-x" in faces:
        quad([(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)],
             [(-y1 * s, z0 * s), (-y0 * s, z0 * s), (-y0 * s, z1 * s), (-y1 * s, z1 * s)])
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(cnt))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(idx))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr([Gf.Vec3f(x0, y0, z0), Gf.Vec3f(x1, y1, z1)])
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    fv = []
    for c in range(len(cnt)):
        fv.extend(st[4 * c: 4 * c + 4])
    pv.Set(Vt.Vec2fArray([Gf.Vec2f(*u) for u in fv]))
    return mesh


def make_material(stage, path: str, surf: dict):
    """UsdPreviewSurface: photo texture x tint (or a plain colour), roughness, metallic."""
    from pxr import Gf, Sdf, UsdShade
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(surf.get("roughness", 0.8)))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(surf.get("metallic", 0.0)))
    color = Gf.Vec3f(*surf["color"])
    if surf.get("texture"):
        reader = UsdShade.Shader.Define(stage, path + "/ST")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/Tex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture_path(surf["texture"]))
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(color[0], color[1], color[2], 1.0))
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    else:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _bind(prim, mat):
    from pxr import UsdShade
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def _collider(prim, on: bool):
    if on:
        from pxr import UsdPhysics
        UsdPhysics.CollisionAPI.Apply(prim)


def build_static(stage, root: str, scene: dict, style: dict, collide: bool = False) -> Dict[str, str]:
    """Road, sidewalks + kerbs, building / end walls, boxes, lights. Returns {name: prim path}."""
    from pxr import UsdGeom
    W, H, lo, hi = scene["W"], scene["H"], scene["road_lo"], scene["road_hi"]
    looks = f"{root}/Looks"
    UsdGeom.Scope.Define(stage, looks)
    mats = {k: make_material(stage, f"{looks}/{k}", style[k]) for k in ("road", "sidewalk", "wall", "end_wall")}
    paths = {}
    xa, xb = -END_GAP, W + END_GAP
    ylo_wall, yhi_wall = -BUILDING_GAP, H + BUILDING_GAP
    kh, wh = style["kerb_h"], style["wall_h"]

    def add(name, mat, *box, tile, faces="+x-x+y-y+z", surf=None):
        surf = surf or {}
        m = box_mesh(stage, f"{root}/{name}", *box, tile_m=tile, faces=faces,
                     uv_rot=surf.get("uv_rot", 0.0), uv_off=surf.get("uv_off", (0.0, 0.0)))
        _bind(m.GetPrim(), mat)
        _collider(m.GetPrim(), collide)
        paths[name] = m.GetPath().pathString

    add("floor", mats["road"], xa - FLOOR_MARGIN, xb + FLOOR_MARGIN, ylo_wall - FLOOR_MARGIN, yhi_wall + FLOOR_MARGIN,
        -0.1, 0.0, tile=style["road"]["tile_m"], faces="+z", surf=style["road"])
    add("wall_lo", mats["sidewalk"], xa, xb, ylo_wall, lo, 0.0, kh, tile=style["sidewalk"]["tile_m"], faces="+z+y", surf=style["sidewalk"])
    add("wall_hi", mats["sidewalk"], xa, xb, hi, yhi_wall, 0.0, kh, tile=style["sidewalk"]["tile_m"], faces="+z-y", surf=style["sidewalk"])
    add("building_lo", mats["wall"], xa, xb, ylo_wall - WALL_T, ylo_wall, 0.0, wh, tile=style["wall"]["tile_m"], surf=style["wall"])
    add("building_hi", mats["wall"], xa, xb, yhi_wall, yhi_wall + WALL_T, 0.0, wh, tile=style["wall"]["tile_m"], surf=style["wall"])
    add("end_wall", mats["end_wall"], xb, xb + WALL_T, ylo_wall - WALL_T, yhi_wall + WALL_T, 0.0, max(wh, 1.2),
        tile=style["end_wall"]["tile_m"], surf=style["end_wall"])
    add("back_wall", mats["end_wall"], xa - WALL_T, xa, ylo_wall - WALL_T, yhi_wall + WALL_T, 0.0, max(wh, 1.2),
        tile=style["end_wall"]["tile_m"], surf=style["end_wall"])
    for k, (b, bs) in enumerate(zip(scene["boxes"], style["boxes"])):
        mat = make_material(stage, f"{looks}/box_{k}", bs)
        add(f"box_{k}", mat, b["x"], b["x"] + b["w"], b["y"], b["y"] + b["h"], 0.0, bs["height"], tile=bs["tile_m"], surf=bs)
    build_lights(stage, root, style["light"])
    return paths


def build_lights(stage, root: str, light: dict) -> None:
    from pxr import Gf, UsdLux
    dome = UsdLux.DomeLight.Define(stage, f"{root}/DomeLight")
    dome.CreateIntensityAttr(light["dome_intensity"])
    dome.CreateEnableColorTemperatureAttr(True)
    dome.CreateColorTemperatureAttr(light["dome_temp_k"])
    if "dome_color" in light:
        dome.CreateColorAttr(Gf.Vec3f(*light["dome_color"]))
    sun = UsdLux.DistantLight.Define(stage, f"{root}/Sun")
    sun.CreateIntensityAttr(light["sun_intensity"])
    sun.CreateEnableColorTemperatureAttr(True)
    sun.CreateColorTemperatureAttr(light["sun_temp_k"])
    sun.CreateAngleAttr(light["sun_angle_deg"])
    # DistantLight shines along its local -Z. Rotate so it comes from (azimuth, elevation).
    from pxr import UsdGeom
    xf = UsdGeom.Xformable(sun)
    xf.AddRotateZOp().Set(float(light["sun_azim_deg"]))
    xf.AddRotateYOp().Set(float(90.0 - light["sun_elev_deg"]))


def find_skeleton(stage, prim_path: str):
    from pxr import Usd, UsdSkel
    for p in Usd.PrimRange(stage.GetPrimAtPath(prim_path)):
        if p.IsA(UsdSkel.Skeleton):
            return p
    return None


# Procedural pose for the Isaac People rig (Reallusion "RL_BoneRoot": skeleton space Z up, the
# character faces -Y, its left is +X). The Isaac People animation clips use a DIFFERENT joint set
# ("Root/Pelvis/R_UpLeg", 81 joints vs 101) and only play through the retargeting Behavior-Agent
# stack (fragile here, see the Isaac gotchas memory), so the bridge poses the skeleton itself:
# arms lowered from the T bind pose, then a simple walk cycle (thigh swing, knee bend, arm swing,
# elbow bend) or a relaxed standing pose. Angles in degrees, rotations about skeleton-space axes.
WALK_CADENCE_HZ = 0.9          # strides per second (one left + one right step)
ARM_DOWN_DEG = 76.0


def _joint_deltas(walking: bool, phase: float) -> Dict[str, list]:
    """{joint short name: [(axis, deg), ...]} applied in order (first item first)."""
    s, c = math.sin(phase), math.cos(phase)
    if walking:
        thigh, knee, swing, elbow = 24.0, 42.0, 18.0, 22.0
    else:
        thigh, knee, swing, elbow = 0.0, 0.0, 0.0, 10.0
        s, c = 0.0, 0.0
    X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    kl = 4.0 + knee * max(0.0, c) ** 1.5
    kr = 4.0 + knee * max(0.0, -c) ** 1.5
    return {
        "L_Thigh": [(X, -thigh * s)], "R_Thigh": [(X, thigh * s)],
        "L_Calf": [(X, kl)], "R_Calf": [(X, kr)],
        "L_Upperarm": [(Y, ARM_DOWN_DEG), (X, swing * s)],
        "R_Upperarm": [(Y, -ARM_DOWN_DEG), (X, -swing * s)],
        "L_Forearm": [(Z, -elbow - 6.0 * max(0.0, -s))], "R_Forearm": [(Z, elbow + 6.0 * max(0.0, s))],
    }


def build_person(stage, path: str, person: dict, assets_root: str) -> dict:
    """Parent Xform at `path` (the bridge moves it), character referenced into an untouched child
    (`path/body/char`, height scaled on `path/body`), skeleton bound to a local `path/anim_pose`
    SkelAnimation that set_person_pose rewrites (default values, no time samples) before each
    render, so the pose never depends on the (stopped) timeline."""
    from pxr import Gf, Usd, UsdGeom, UsdSkel
    UsdGeom.Xform.Define(stage, path)
    holder = UsdGeom.Xform.Define(stage, f"{path}/body")      # height scale lives here
    char = stage.DefinePrim(f"{path}/body/char", "Xform")
    char.GetReferences().AddReference(assets_root + CHARACTER_DIR + person["character"])
    info = {"skeleton": None, "pose": None, "phase": float(person.get("anim_phase", 0.0))}
    skel_prim = find_skeleton(stage, f"{path}/body/char")
    h = 0.0
    if skel_prim is not None:
        skel = UsdSkel.Skeleton(skel_prim)
        q = UsdSkel.Cache().GetSkelQuery(skel)
        rest_skel = q.ComputeJointSkelTransforms(Usd.TimeCode.Default(), atRest=True)
        rest_local = q.ComputeJointLocalTransforms(Usd.TimeCode.Default(), atRest=True)
        joints = list(skel.GetJointsAttr().Get())
        h = max(float(m.ExtractTranslation()[2]) for m in rest_skel) + 0.10     # head joint + crown
        tr, rot, sc = UsdSkel.DecomposeTransforms(rest_local)
        info.update(joints=joints, rest_t=tr, rest_r=[Gf.Quatd(r) for r in rot], rest_s=sc,
                    rest_world_r=[m.ExtractRotationQuat() for m in rest_skel],
                    index={j.split("/")[-1]: i for i, j in enumerate(joints)})
        pose = UsdSkel.Animation.Define(stage, f"{path}/anim_pose")
        pose.CreateJointsAttr().Set(skel.GetJointsAttr().Get())
        pose.CreateTranslationsAttr().Set(tr)
        pose.CreateScalesAttr().Set(sc)
        info["pose"] = pose.GetPath().pathString
        info["skeleton"] = skel_prim.GetPath().pathString
        UsdSkel.BindingAPI.Apply(skel_prim).CreateAnimationSourceRel().SetTargets([pose.GetPath()])
    if h <= 0.2:                                              # no skeleton: fall back to the bbox
        bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=False)
        r = bbox.ComputeWorldBound(char).ComputeAlignedRange()
        h = float(r.GetMax()[2] - r.GetMin()[2]) if not r.IsEmpty() else 0.0
    sc_h = person["height_m"] / h if h > 0.2 else 1.0
    holder.AddScaleOp().Set(Gf.Vec3f(sc_h, sc_h, sc_h))
    info.update(raw_height=h, scale=sc_h)
    set_person_pose(stage, info, walking=False, t=0.0)
    return info


def set_person_pose(stage, info: dict, walking: bool, t: float) -> None:
    """Write the procedural pose for sim time t (walk-cycle phase = t * cadence + the person's
    random phase) into the person's anim_pose."""
    from pxr import Gf, UsdSkel, Vt
    if not info.get("pose"):
        return
    phase = 2.0 * math.pi * (t * WALK_CADENCE_HZ + info.get("phase", 0.0))
    deltas = _joint_deltas(walking, phase)
    rots = list(info["rest_r"])
    for name, steps in deltas.items():
        i = info["index"].get(name)
        if i is None:
            continue
        R = Gf.Quatd(1.0)
        for axis, deg in steps:
            R = Gf.Rotation(Gf.Vec3d(*axis), deg).GetQuat() * R
        W = info["rest_world_r"][i]
        rots[i] = rots[i] * (W.GetInverse() * R * W)
    dst = UsdSkel.Animation(stage.GetPrimAtPath(info["pose"]))
    dst.GetRotationsAttr().Set(Vt.QuatfArray([Gf.Quatf(q.GetNormalized()) for q in rots]))
