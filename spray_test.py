"""
Try sprayed flow aid on a small square of a finished piece, in minutes.

    python spray_test.py out/hover_nospray --at 9.5,9.0 --spray 14.5 --sizes 0.04,0.12 --drops 10
    python spray_test.py out/hover_nospray --at 9.5,9.0 --spray 5 --sizes 0.12,0.4 --drops 3 --until 14

Takes the piece's saved state at or before --spray, cuts out a square of
--cells cells (256 by default: 5.1 mm at 20 um cells) centred at --at (mm),
sprays --drops drops of the scene's diluted flow aid on it within 0.05 s (sizes
log-uniform in --sizes, mm), runs it on to --until and renders the square with
the scene's look.  A 256-cell square takes 3-6 minutes, against an hour or more
for the whole piece.  It also prints how runny the ink still is where the drops
land: the drying viscosity factor (1 = wet, 1e5 = set).  That, more than the
drops' size, sets how big the cells get: drops on runny ink spread wide, drops
on nearly set ink open small cells.

The square's edges are walls, so keep the drops away from them (they land in
the middle 76 %).  Drops from a different --seed land elsewhere.
"""
import argparse
import glob
import os
import sys
import time
import tomllib

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

from make_art import make_inks
from inksim.materials import GLOBAL
from inksim.render import MacroRenderer, Studio
from inksim.scene import SolidDrop, deposit_drop, impact_spread
from inksim.solver import ThinFilmSim

MM = 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="a make_art.py output folder with saved states")
    ap.add_argument("--at", required=True, help="x,y of the square's centre, mm")
    ap.add_argument("--spray", type=float, required=True, help="when the drops land, s")
    ap.add_argument("--sizes", default="0.04,0.12", help="smallest,largest drop diameter, mm")
    ap.add_argument("--drops", type=int, default=10)
    ap.add_argument("--cells", type=int, default=256, help="side of the square, cells")
    ap.add_argument("--until", type=float, default=None, help="end time, s (default spray + 5.5)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-crater-cap", action="store_true",
                    help="let small drops dig out more than their own volume (as before round 4)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    with open(os.path.join(args.run, "scene.toml"), "rb") as fh:
        cfg = tomllib.load(fh)
    names, inks, opac, fa = make_inks(cfg)
    if fa is None:
        sys.exit("this scene has no [flow_aid] ink to spray")
    states = sorted(glob.glob(os.path.join(args.run, "state_t*.npz")),
                    key=lambda p: float(os.path.basename(p)[7:-4]))
    states = [p for p in states if float(os.path.basename(p)[7:-4]) <= args.spray + 1e-9]
    if not states:
        sys.exit(f"no saved state at or before {args.spray} s in {args.run}")
    st = np.load(states[-1])
    H, C, Z = (st[k].astype(np.float64) for k in ("h", "c", "z"))
    dx = float(st["dx"])
    med = float(np.median(H))
    n = args.cells
    X, Y = (float(v) for v in args.at.split(","))
    ci, cj = int(X * MM / dx), int(Y * MM / dx)
    if not (n // 2 <= ci <= H.shape[1] - n // 2 and n // 2 <= cj <= H.shape[0] - n // 2):
        sys.exit("the square must lie inside the canvas")
    sl = (slice(cj - n // 2, cj + n // 2), slice(ci - n // 2, ci + n // 2))

    class Square(ThinFilmSim):
        def _filter_density(self):        # filter width from the whole piece's typical thickness
            sig_cells = max(1.0, self.rt_filter * med / self.dx)
            w = max(3, int(round(sig_cells * np.sqrt(6.0))) | 1)
            rf = uniform_filter(self.rhoL, size=(1, w, w), mode="nearest")
            rf = uniform_filter(rf, size=(1, w, w), mode="nearest")
            dz = 1.0 / self.Lz
            above = np.flip(np.cumsum(np.flip(rf, 0), 0), 0)
            self.hR = self.h[None] * dz * (above - 0.5 * rf)
            self.rhoF = rf

    phys = cfg.get("physics", {})
    sim = Square(inks, N=n, L=n * dx, Lz=GLOBAL["layers"].value,
                 marangoni_cap=phys.get("marangoni_cap", GLOBAL["marangoni_speed_cap"].value),
                 A_dis=GLOBAL["disjoining_A"].value, rt_filter=GLOBAL["rt_filter"].value,
                 dt_max=phys.get("dt_max", 0.02))
    if "drying" in cfg:
        h0 = phys.get("film_mm", GLOBAL["base_film_thickness"].value / MM) * MM
        s_set = GLOBAL["drying_solids_set"].value
        s_ink = float(np.mean([ink.solids.value for ink in inks if ink.pigment != "none"]))
        rate = h0 * (1.0 - s_ink / s_set) / cfg["drying"]["set_time_s"]
        sim.enable_drying(rate, s_set=s_set, exponent=GLOBAL["drying_viscosity_exponent"].value,
                          cap=GLOBAL["drying_viscosity_cap"].value, start=cfg["drying"].get("start_s", 0.0))
    sim.h = H[sl].copy()
    sim.z = Z[sl].copy()
    c = C[(slice(None), slice(None)) + sl].copy()
    sim.c = c / np.maximum(c.sum(0, keepdims=True), 1e-12)
    sim.t = float(st["t"])
    sim.dt = float(st["dt"]) if "dt" in st else 1e-3

    rng = np.random.default_rng(args.seed)
    Lc = n * dx
    m = 0.12 * Lc
    dmin, dmax = (float(v) for v in args.sizes.split(","))
    ev = [dict(t=args.spray + float(rng.uniform(0, 0.05)), x=float(rng.uniform(m, Lc - m)),
               y=float(rng.uniform(m, Lc - m)),
               D=float(np.exp(rng.uniform(np.log(dmin), np.log(dmax)))) * MM) for _ in range(args.drops)]
    ev.sort(key=lambda e: e["t"])
    t_end = args.until if args.until is not None else args.spray + 5.5
    spd = cfg.get("flow_aid", {}).get("speed_m_s", GLOBAL["spray_impact_speed"].value)
    f = inks[fa]
    t0 = time.time()
    print(f"from {os.path.basename(states[-1])}; {n} cells = {Lc / MM:.2f} mm square at ({X}, {Y}) mm", flush=True)
    sim.advance_to(min(e["t"] for e in ev) if ev else sim.t)
    if ev and sim.dry is not None:
        sim._viscosity_factor()
        vf = np.exp(sim.lnf)
        print(f"at {sim.t:.2f} s the ink is {np.median(vf):.0f}x thicker than wet (median; 10th percentile "
              f"{np.percentile(vf, 10):.0f}); median thickness {np.median(sim.h) / 1e-6:.0f} um", flush=True)
    for e in ev:
        sim.advance_to(e["t"])
        sp = impact_spread(e["D"], spd, f.density.value, f.viscosity.value, f.surface_tension.value,
                           ref_spread=GLOBAL["post_impact_spread_factor"].value)
        deposit_drop(sim, e["x"], e["y"], e["D"], SolidDrop(len(inks), fa), spread=sp,
                     push=GLOBAL["post_impact_push_fraction"].value,
                     residual=GLOBAL["post_impact_residual_film"].value,
                     crown=GLOBAL["impact_crown_lobes"].value, rng=rng,
                     max_crater=None if args.no_crater_cap else GLOBAL["spray_crater_max"].value)
        sim.dt = 1e-5
    for tm in (args.spray + 0.5, args.spray + 2.0, t_end):
        if tm > t_end + 1e-9 or tm <= sim.t:
            continue
        sim.advance_to(tm)
        set_frac = f", set {float(sim.set_fraction().mean()):.2f}" if sim.dry is not None else ""
        print(f"t {sim.t:.2f} s, {sim.steps} steps, {time.time() - t0:.0f} s{set_frac}", flush=True)
    rc = cfg.get("render", {})
    ren = MacroRenderer(inks, upsample=rc.get("upsample", 4),
                        studio=Studio(key_azimuth_deg=rc.get("key_azimuth_deg", 225.0)),
                        f_number=rc.get("f_number", 8.0), exposure=rc.get("exposure", 1.0),
                        substrate=rc.get("substrate", "white"), opacity=opac,
                        brush_deg=rc.get("brush_deg", 20.0), vignette=0.0)
    img = ren.render(sim, window=(0, Lc, 0, Lc))
    out = args.out or os.path.join(args.run, f"spray_t{args.spray:g}_{dmin:g}-{dmax:g}mm_x{args.drops}.png")
    Image.fromarray(img).save(out)
    print("drops, mm:", " ".join(f"{e['D'] / MM:.3f}" for e in ev))
    print(out, img.shape[:2], f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
