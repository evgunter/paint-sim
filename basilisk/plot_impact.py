"""Render Basilisk snapshot files (snap-*.bin) as cross-sections + synthetic top views.

Usage: python plot_impact.py run-marangoni [run-control] --out impact.png
Each snapshot holds, on a uniform (x = height, y = radius) grid, the liquid
fraction f and the drop-ink fraction phiA.  Drop ink = magenta, film ink = blue.
"""
import sys, glob, os, argparse
import numpy as np
from PIL import Image, ImageDraw

def load(fn):
    with open(fn, "rb") as fh:
        nx, ny = np.frombuffer(fh.read(8), dtype=np.int32)
        a = np.frombuffer(fh.read(), dtype=np.float32).reshape(ny, nx, 2)
    return a[..., 0], a[..., 1]          # [radius j, height i]

DROP = np.array([0.78, 0.10, 0.45])
FILM = np.array([0.05, 0.35, 0.62])
AIR = np.array([0.96, 0.96, 0.95])

def section(f, phi, XS=3.0, YS=8.0, scale=2):
    # image: rows = height (top = high), cols = radius mirrored to [-YS, YS]
    col = phi[..., None] * DROP + (1 - phi[..., None]) * FILM
    rgb = f[..., None] * col + (1 - f[..., None]) * AIR          # (ny, nx, 3)
    half = np.transpose(rgb, (1, 0, 2))[::-1]                     # (nx height, ny radius)
    full = np.concatenate([half[:, ::-1], half], axis=1)
    im = Image.fromarray((np.clip(full, 0, 1) * 255).astype(np.uint8))
    return im.resize((im.width * scale // 2, im.height * scale // 2 * 2), Image.LANCZOS)

def topview(f, phi, XS=3.0, YS=8.0, n=240):
    # column-integrated ink amounts -> Beer-Lambert-ish colour, revolved around the axis
    dz = XS / f.shape[1]
    hA = (f * phi).sum(1) * dz; hB = (f * (1 - phi)).sum(1) * dz      # per radius, mm
    r = np.linspace(-YS, YS, n)
    R = np.sqrt(r[None] ** 2 + r[:, None] ** 2)
    idx = np.clip((R / YS * f.shape[0]).astype(int), 0, f.shape[0] - 1)
    A = hA[idx]; Bm = hB[idx]
    tA = np.exp(-6.0 * A[..., None] * (1 - DROP)); tB = np.exp(-6.0 * Bm[..., None] * (1 - FILM))
    img = 0.92 * tA * tB
    return Image.fromarray((np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8))

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--times", default="0,1,2,4,7,12,18,25")
ap.add_argument("--out", default="impact.png")
a = ap.parse_args()
times = [float(t) for t in a.times.split(",")]
rows = []
for run in a.runs:
    secs, tops = [], []
    for t in times:
        fn = os.path.join(run, f"snap-{t:05.1f}.bin")
        if not os.path.exists(fn):
            continue
        f, phi = load(fn)
        s = section(f, phi)
        d = ImageDraw.Draw(s); d.text((6, 4), f"{os.path.basename(run)}  t = {t:g} ms", fill=(0, 0, 0))
        secs.append(s); tops.append(topview(f, phi))
    rows.append((secs, tops))
W = max(s.width for secs, _ in rows for s in secs)
H = sum(sum(s.height for s in secs) for secs, _ in rows)
sheet = Image.new("RGB", (W + 250, H), (255, 255, 255))
y = 0
for secs, tops in rows:
    for s, tv in zip(secs, tops):
        sheet.paste(s, (0, y)); sheet.paste(tv.resize((s.height, s.height)), (W + 5, y)); y += s.height
sheet.save(a.out)
print("wrote", a.out, sheet.size)
