"""Inspect a People character's skeleton (debug): joint names and rest positions."""
import numpy as np
from pxr import Usd, UsdSkel, Gf
from isaacsim.storage.native import get_assets_root_path
root = get_assets_root_path()
for ch in ("male_adult_construction_03/male_adult_construction_03.usd", "F_Business_02/F_Business_02.usd"):
    c = Usd.Stage.Open(root + "/Isaac/People/Characters/" + ch)
    sk = next(UsdSkel.Skeleton(p) for p in c.Traverse() if p.IsA(UsdSkel.Skeleton))
    q = UsdSkel.Cache().GetSkelQuery(sk)
    j = sk.GetJointsAttr().Get()
    wt = q.ComputeJointSkelTransforms(Usd.TimeCode.Default(), atRest=True)
    print(ch, len(j), "upaxis", Usd.Stage.Open(root + "/Isaac/People/Characters/" + ch).GetMetadata("upAxis"))
    xf = sk.GetPrim().GetParent()
    print("skel local-to-world", Gf.Matrix4d(sk.ComputeLocalToWorldTransform(0)))
    for i, name in enumerate(j):
        short = name.split("/")[-1]
        if any(k in short for k in ("Thigh", "Calf", "Upperarm", "Forearm", "Head", "Pelvis", "Foot", "Hand", "Spine", "Clavicle", "Hip", "Root", "Toe")) and "Finger" not in short:
            print(i, short, [round(v, 3) for v in wt[i].ExtractTranslation()])
