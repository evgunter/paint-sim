"""Figures comparing two Basilisk impact runs (control vs Marangoni).

    python figures.py run-control run-marangoni --times 1,3,6,12,25 --out fig

Writes, for each time:
  section_tXX.png  split cross-section, left half = first run, right half = second,
                   true horizontal scale, vertical scale x2, transparent air
  top_tXX.png      split top view rendered with the macro renderer (inksim.render),
                   circular field of view of radius 8 mm (the snapshot window)
Colours only tell the two liquids apart: drop ink is shown as phthalo blue and the
film as hansa yellow; in the simulation they differ only in surface tension.
"""
import argparse
import os
import sys
import types

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from inksim.materials import INKS                      # noqa: E402
from inksim.render import MacroRenderer                # noqa: E402

XS, YS = 3.0, 8.0                                      # snapshot window, mm
DROP_RGB = np.array([0x1f, 0x4f, 0xa8]) / 255.0
FILM_RGB = np.array([0xf2, 0xbe, 0x16]) / 255.0
INK_ORDER = ["phthalo_blue", "quin_magenta", "hansa_yellow", "titanium_white", "carbon_black"]
DROP_INK, FILM_INK = 0, 2


def load(fn):
    with open(fn, "rb") as fh:
        nx, ny = np.frombuffer(fh.read(8), dtype=np.int32)
        a = np.frombuffer(fh.read(), dtype=np.float32).reshape(ny, nx, 2)
    return a[..., 0].astype(float), np.clip(a[..., 1].astype(float), 0, 1)   # [radius, height]


def half_section(f, phi, ztop, vexag=2):
    """RGBA half image: rows = height (top first), cols = radius 0..YS."""
    nx = f.shape[1]
    k = int(np.ceil(ztop / XS * nx))
    ff, pp = f[:, :k].T[::-1], phi[:, :k].T[::-1]                  # (height, radius)
    rgb = pp[..., None] * DROP_RGB + (1 - pp[..., None]) * FILM_RGB
    rgba = np.concatenate([rgb, ff[..., None]], axis=-1)
    im = Image.fromarray((np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")
    return im.resize((im.width, im.height * vexag), Image.BICUBIC)


def split_section(fa, pa, fb, pb, vexag=2):
    hmax = max(z_top(fa), z_top(fb))
    ztop = min(XS, hmax + 0.12)
    left = half_section(fa, pa, ztop, vexag).transpose(Image.FLIP_LEFT_RIGHT)
    right = half_section(fb, pb, ztop, vexag)
    out = Image.new("RGBA", (left.width + right.width, left.height), (0, 0, 0, 0))
    out.paste(left, (0, 0))
    out.paste(right, (left.width, 0))
    return out


def z_top(f):
    nz = f.shape[1]
    wet = np.nonzero(f.max(0) > 0.02)[0]
    return (wet[-1] + 1) * XS / nz if wet.size else 0.0


def layered_profile(f, phi, Lz=6):
    """Per radius: liquid thickness h (mm) and drop-ink fraction in Lz layers
    of equal liquid thickness, bottom to top."""
    ny, nx = f.shape
    dz = XS / nx
    Lc = np.cumsum(f, 1) * dz                                      # cumulative liquid
    Ac = np.cumsum(f * phi, 1) * dz                                # cumulative drop ink
    h = Lc[:, -1]
    frac = np.zeros((Lz, ny))
    z = np.arange(1, nx + 1) * 1e-9                                # strictly increasing
    for j in range(ny):
        if h[j] < 1e-6:
            continue
        lev = np.linspace(0, h[j], Lz + 1)
        A = np.interp(lev, Lc[j] + z, Ac[j])
        A[0] = 0.0
        frac[:, j] = np.clip(np.diff(A) / (h[j] / Lz), 0, 1)
    return h, frac


def top_view(f, phi, ren, N=560):
    h_r, fr_r = layered_profile(f, phi)
    ny = f.shape[0]
    r_c = (np.arange(ny) + 0.5) * YS / ny
    x = (np.arange(N) + 0.5) / N * 2 * YS - YS
    R = np.hypot(x[None, :], x[:, None])
    h = np.interp(R, r_c, h_r, right=h_r[-1]) * 1e-3               # metres
    Lz = fr_r.shape[0]
    c = np.zeros((5, Lz, N, N))
    for l in range(Lz):
        a = np.interp(R, r_c, fr_r[l], right=fr_r[l, -1])
        c[DROP_INK, l] = a
        c[FILM_INK, l] = 1 - a
    dx = 2 * YS / N * 1e-3
    sim = types.SimpleNamespace(h=np.maximum(h, 1e-6), c=c, dx=dx)
    img = ren.render(sim, window=(0, N * dx, 0, N * dx)).astype(float)
    alpha = np.clip((YS - R) / (2 * YS / N) + 0.5, 0, 1)           # antialiased disc
    a = np.asarray(Image.fromarray(alpha.astype(np.float32)).resize(img.shape[1::-1]))
    return np.concatenate([img, (a * 255)[..., None]], axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("left")
    ap.add_argument("right")
    ap.add_argument("--times", default="1,3,6,12,25")
    ap.add_argument("--out", default="fig")
    ap.add_argument("--no-top", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    inks = [INKS[n] for n in INK_ORDER]
    ren = MacroRenderer(inks, upsample=2, f_number=None, vignette=0.0)
    for t in [float(v) for v in a.times.split(",")]:
        name = f"snap-{t:05.1f}.bin"
        fa, pa = load(os.path.join(a.left, name))
        fb, pb = load(os.path.join(a.right, name))
        tag = f"t{t:04.1f}".replace(".", "p")
        sec = split_section(fa, pa, fb, pb)
        sec.save(os.path.join(a.out, f"section_{tag}.png"), optimize=True)
        msg = f"{tag}: section {sec.size}"
        if not a.no_top:
            ta, tb = top_view(fa, pa, ren), top_view(fb, pb, ren)
            w = ta.shape[1] // 2
            top = np.concatenate([ta[:, :w], tb[:, w:]], axis=1)
            Image.fromarray((top + 0.5).astype(np.uint8), "RGBA").save(
                os.path.join(a.out, f"top_{tag}.png"), optimize=True)
            msg += f", top {top.shape[:2]}"
        print(msg)


if __name__ == "__main__":
    main()
