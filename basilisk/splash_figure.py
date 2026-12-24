"""Cross-sections of splash-back runs: one row per run, one column per time.

    python splash_figure.py sb-thin sb-x10 sb-x30 --labels "1.5 mPa s,15 mPa s,45 mPa s" \
        --times 1,3,5,8,14,30 --out splash.png

Each cell is a vertical slice through the axis at true scale (no stretching):
drop ink blue, the ink already on the card yellow, air white.  Snapshot
window 6 x 6 mm (see splashback.c); the slice shows `--height` mm of it.
Also prints, per run, the separate pieces of liquid that pieces.txt logged.
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIN = 6.0                                              # snapshot window, mm
DROP_RGB = np.array([0x1f, 0x4f, 0xa8]) / 255.0
FILM_RGB = np.array([0xf2, 0xbe, 0x16]) / 255.0
FONT = "/usr/share/fonts/opentype/inter/Inter-Regular.otf"


def load(fn):
    with open(fn, "rb") as fh:
        nx, ny = np.frombuffer(fh.read(8), dtype=np.int32)
        a = np.frombuffer(fh.read(), dtype=np.float32).reshape(ny, nx, 2)
    return a[..., 0].astype(float), np.clip(a[..., 1].astype(float), 0, 1)   # [radius, height]


def section(f, phi, height, radius, px_mm):
    n = f.shape[1]
    k, m = int(round(height / WIN * n)), int(round(radius / WIN * n))
    ff, pp = f[:m, :k].T[::-1], phi[:m, :k].T[::-1]                # rows: height, top first
    ff = np.concatenate([ff[:, ::-1], ff], 1)
    pp = np.concatenate([pp[:, ::-1], pp], 1)
    col = pp[..., None] * DROP_RGB + (1 - pp[..., None]) * FILM_RGB
    rgb = ff[..., None] * col + (1 - ff[..., None]) * 1.0
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8))
    return im.resize((int(2 * radius * px_mm), int(height * px_mm)), Image.LANCZOS)


def pieces(run):
    """Largest drop thrown clear of the rest (above the undisturbed puddle
    surface), and when, from pieces.txt."""
    depth = 0.0
    for line in open(os.path.join(run, "log.txt")):
        if line.startswith("# level"):
            w = line.split()
            depth = float(w[w.index("depth") + 1])
            break
    best = None
    for line in open(os.path.join(run, "pieces.txt")):
        if "|" not in line:
            continue
        t = float(line.split()[1])
        if t < 0.5:                                    # the falling drop itself, before contact
            continue
        for part in line.split("|")[1:]:
            w = part.split()
            d, x = float(w[1]), float(w[3])
            if x > depth and (best is None or d > best[1]):
                best = (t, d, x)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--labels", default="", help='comma-separated; "/" breaks a line')
    ap.add_argument("--times", default="1,3,5,8,14,30")
    ap.add_argument("--height", type=float, default=2.6, help="mm of height shown")
    ap.add_argument("--radius", type=float, default=3.2, help="mm of radius shown each side")
    ap.add_argument("--px-mm", type=float, default=56.0)
    ap.add_argument("--font", type=int, default=20, help="label size, px")
    ap.add_argument("--out", default="splash.png")
    args = ap.parse_args()
    labels = args.labels.split(",") if args.labels else args.runs
    times = [float(t) for t in args.times.split(",")]
    cw, ch = int(2 * args.radius * args.px_mm), int(args.height * args.px_mm)
    gap, left, top = 8, int(7.5 * args.font), int(1.7 * args.font)
    W = left + len(times) * (cw + gap)
    H = top + len(args.runs) * (ch + gap)
    sheet = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(sheet)
    f1 = ImageFont.truetype(FONT, args.font) if os.path.exists(FONT) else ImageFont.load_default(args.font)
    for i, t in enumerate(times):
        dr.text((left + i * (cw + gap) + cw // 2, top // 2), f"{t:g} ms", fill=(60, 60, 60), font=f1, anchor="mm")
    for r, (run, lab) in enumerate(zip(args.runs, labels)):
        y0 = top + r * (ch + gap)
        lines = lab.split("/")                         # "/" starts a new line in a label
        for j, ln in enumerate(lines):
            dy = (j - (len(lines) - 1) / 2) * 1.25 * args.font
            dr.text((10, y0 + ch // 2 + dy), ln.strip(), fill=(40, 40, 40), font=f1, anchor="lm")
        for i, t in enumerate(times):
            fn = os.path.join(run, f"snap-{t:05.1f}.bin")
            if not os.path.exists(fn):
                continue
            f, phi = load(fn)
            sheet.paste(section(f, phi, args.height, args.radius, args.px_mm), (left + i * (cw + gap), y0))
        b = pieces(run)
        print(run, "no drop thrown clear" if b is None else
              f"largest separate piece d = {b[1]:.3f} mm at t = {b[0]:g} ms, height {b[2]:.2f} mm")
    sheet.save(args.out)
    print(args.out, sheet.size)


if __name__ == "__main__":
    main()
