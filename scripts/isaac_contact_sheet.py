"""Contact sheet of collected Isaac frames (plain Python): one frame per scene (the k-th decision).

    python3 scripts/isaac_contact_sheet.py --data results/isaac_setup/collect_try --out results/isaac_setup/contact_sheet.png
"""
import argparse
import glob
import os

from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=2, help="which decision of each scene (clamped)")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--max", type=int, default=36)
    a = ap.parse_args()
    tiles = []
    for d in sorted(glob.glob(os.path.join(a.data, "frames", "*")))[: a.max]:
        fs = sorted(f for f in glob.glob(os.path.join(d, "*.png")) if not f.endswith(".depth.png"))
        if fs:
            f = fs[min(a.k, len(fs) - 1)]
            im = Image.open(f).convert("RGB").resize((320, 240))
            ImageDraw.Draw(im).text((4, 4), os.path.basename(d)[:6] + " " + os.path.basename(f), fill="yellow")
            tiles.append(im)
    rows = (len(tiles) + a.cols - 1) // a.cols
    sheet = Image.new("RGB", (320 * a.cols, 240 * rows))
    for i, im in enumerate(tiles):
        sheet.paste(im, ((i % a.cols) * 320, (i // a.cols) * 240))
    sheet.save(a.out)
    print(f"{len(tiles)} tiles -> {a.out}")


if __name__ == "__main__":
    main()
