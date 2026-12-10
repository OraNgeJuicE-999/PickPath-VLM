"""Download the photo textures used by sim/isaac_scene_assets.py into a local cache (once).

    python3 scripts/isaac_fetch_assets.py            # -> ~/.cache/vlm_jetracer/textures/*.jpg

Plain Python (no Isaac). Textures come from the Isaac 6.0 asset server and are downscaled to
1024 px to save GPU memory. The scene code falls back to the server URL for any missing file, so
this step only makes renders faster and independent of the network.
"""
import io
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlm_jetracer.sim.isaac_scene_assets import ALL_TEXTURES, TEXTURE_CACHE, TEXTURE_URL  # noqa: E402


def main():
    from PIL import Image
    os.makedirs(TEXTURE_CACHE, exist_ok=True)
    for name in sorted(ALL_TEXTURES):
        dst = os.path.join(TEXTURE_CACHE, name)
        if os.path.isfile(dst):
            continue
        with urllib.request.urlopen(TEXTURE_URL + name, timeout=60) as r:
            img = Image.open(io.BytesIO(r.read())).convert("RGB")
        img.thumbnail((1024, 1024))
        img.save(dst, quality=90)
        print("fetched", name, img.size)
    print(f"{len(ALL_TEXTURES)} textures in {TEXTURE_CACHE}")


if __name__ == "__main__":
    main()
