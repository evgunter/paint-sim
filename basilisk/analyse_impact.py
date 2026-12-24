"""Spreading metrics from Basilisk snapshots (snap-*.bin).

    python analyse_impact.py run-marangoni run-control --out spreading.json

Per snapshot: drop-ink column thickness hA(r) and film-ink thickness hB(r)
(radius 0..8 mm), r50 / r90 (radii enclosing 50 / 90 % of the drop-ink volume
inside the window), r_vis (outermost radius where at least 5 um of drop ink
covers the surface), and the drop-ink volume seen inside the window.
"""
import argparse
import glob
import json
import os

import numpy as np

XS, YS = 3.0, 8.0          # snapshot window: height 0..3 mm, radius 0..8 mm


def load(fn):
    with open(fn, "rb") as fh:
        nx, ny = np.frombuffer(fh.read(8), dtype=np.int32)
        a = np.frombuffer(fh.read(), dtype=np.float32).reshape(ny, nx, 2)
    return a[..., 0].astype(float), a[..., 1].astype(float)     # [radius, height]


def metrics(fn):
    f, phi = load(fn)
    ny, nx = f.shape
    dz, dr = XS / nx, YS / ny
    r = (np.arange(ny) + 0.5) * dr
    hA = (f * phi).sum(1) * dz
    hB = (f * (1 - phi)).sum(1) * dz
    w = 2 * np.pi * r * dr
    vA = hA * w
    cum = np.cumsum(vA) / max(vA.sum(), 1e-12)
    r50 = float(np.interp(0.5, cum, r))
    r90 = float(np.interp(0.9, cum, r))
    vis = np.nonzero(hA > 0.005)[0]
    r_vis = float(r[vis[-1]]) if vis.size else 0.0
    return dict(r50=r50, r90=r90, r_vis=r_vis, volA=float(vA.sum()),
                hmax=float((hA + hB).max()), hA_centre=float(hA[:ny // 40].mean()),
                profile_r=r[::8].round(3).tolist(), hA=hA[::8].round(5).tolist(),
                hB=hB[::8].round(5).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="spreading.json")
    a = ap.parse_args()
    res = {}
    for run in a.runs:
        rows = []
        for fn in sorted(glob.glob(os.path.join(run, "snap-*.bin"))):
            t = float(os.path.basename(fn)[5:-4])
            m = metrics(fn)
            m["t"] = t
            rows.append(m)
        res[os.path.basename(run.rstrip("/"))] = rows
        print(run)
        for m in rows:
            print(f"  t={m['t']:5.1f} ms  r50={m['r50']:.2f}  r90={m['r90']:.2f}  "
                  f"r_vis={m['r_vis']:.2f} mm  volA={m['volA']:.3f}  hmax={m['hmax']:.3f}  "
                  f"hA(0)={m['hA_centre'] * 1e3:.0f} um")
    with open(a.out, "w") as fh:
        json.dump(res, fh)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
