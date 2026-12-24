"""
Compare runs of the same scene that differ in one setting (e.g. surface-tension
contrast): a contact sheet of previews plus two numbers per state.

    python swirl_study.py out/study_s0 out/study_s1 out/study_s3 out/study_s6 \
        --labels "x0,x1,x3,x6" --times 2,5,12 --out out/study_sheet.jpg

  boundary   length of colour boundaries in the top layer per unit area (1/mm):
             stretching and folding (swirls) make it grow; smoothing and
             veiling make it shrink.
  veiled     fraction of the surface where the ink on top differs from the
             ink that dominates the column beneath it.
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def metrics(path):
    st = np.load(path)
    c = st["c"].astype(np.float64)
    dx = float(st["dx"])
    top = c[:, -1]
    gy, gx = np.gradient(top, dx, axis=(1, 2))
    tv = 0.5 * np.sqrt(gx ** 2 + gy ** 2).sum(0)          # each boundary counted once
    N = top.shape[1]
    m = N // 8                                            # ignore the walls
    boundary = float(tv[m:-m, m:-m].mean() * 1e-3)        # 1/mm
    col = c.mean(1)
    veiled = float((top.argmax(0) != col.argmax(0))[m:-m, m:-m].mean())
    return dict(boundary_per_mm=round(boundary, 3), veiled=round(veiled, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--labels", default="")
    ap.add_argument("--times", default="2,5,12")
    ap.add_argument("--tile", type=int, default=360)
    ap.add_argument("--out", default="out/study_sheet.jpg")
    args = ap.parse_args()
    labels = args.labels.split(",") if args.labels else [os.path.basename(r) for r in args.runs]
    times = [float(t) for t in args.times.split(",")]
    T = args.tile
    pad, head = 8, 34
    W = len(times) * (T + pad) + pad + 70
    H = len(args.runs) * (T + pad) + pad + head
    sheet = Image.new("RGB", (W, H), (250, 249, 246))
    dr = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    for j, t in enumerate(times):
        dr.text((70 + pad + j * (T + pad) + T // 2 - 20, 8), f"{t:g} s", fill=(30, 30, 30), font=font)
    table = {}
    for i, (run, lab) in enumerate(zip(args.runs, labels)):
        y = head + pad + i * (T + pad)
        dr.text((8, y + T // 2 - 10), lab, fill=(30, 30, 30), font=font)
        table[lab] = {}
        for j, t in enumerate(times):
            tag = f"t{t:05.2f}"
            pv = os.path.join(run, f"preview_{tag}.jpg")
            if os.path.exists(pv):
                sheet.paste(Image.open(pv).resize((T, T), Image.LANCZOS), (70 + pad + j * (T + pad), y))
            stp = os.path.join(run, f"state_{tag}.npz")
            if os.path.exists(stp):
                table[lab][f"{t:g}"] = metrics(stp)
    sheet.save(args.out, quality=90)
    with open(os.path.splitext(args.out)[0] + ".json", "w") as fh:
        json.dump(table, fh, indent=1)
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
