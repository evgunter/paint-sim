"""
Demo: knife-dragged acrylic inks, then drips falling back off the knife.

    python run_demo.py --N 512 --tend 2.4 --fps 48 --play-fps 24 --out out/demo

Writes rendered frames (PNG), an MP4, and a few state snapshots (.npz) that
can be re-rendered later with different lighting/camera settings.
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
from PIL import Image

from inksim.materials import INKS, GLOBAL
from inksim.solver import ThinFilmSim
from inksim.scene import Puddles, KnifeStroke, build_base_film, StripedDrop, deposit_drop
from inksim.render import MacroRenderer

INK_ORDER = ["phthalo_blue", "quin_magenta", "hansa_yellow", "titanium_white", "carbon_black"]
B, M, Y, W, K = range(5)
MM = 1e-3

# drips: (time s, x mm, y mm, diameter mm, stripe inks, stripe widths, angle deg, swirl)
DRIPS = [
    (0.00, 7.6, 8.6, 2.5, [B, W, M, B], [0.9, 0.35, 0.8, 0.5], 25.0, 1.4),
    (0.20, 12.4, 9.6, 2.3, [M, Y, M, Y], [0.8, 0.6, 0.3, 0.4], -40.0, -1.0),
    (0.45, 13.4, 13.9, 2.6, [B, K, B, W], [0.9, 0.25, 0.6, 0.3], 70.0, 1.8),
    (0.80, 8.6, 13.2, 2.2, [Y, M, Y, B], [0.7, 0.5, 0.4, 0.4], 10.0, -1.3),
]


def build(args, rng):
    inks = [INKS[n] for n in INK_ORDER]
    L = args.L * MM
    sim = ThinFilmSim(inks, N=args.N, L=L, Lz=GLOBAL["layers"].value,
                      marangoni_cap=GLOBAL["marangoni_speed_cap"].value,
                      A_dis=GLOBAL["disjoining_A"].value, rt_filter=GLOBAL["rt_filter"].value)
    seeds = rng.uniform(0.0, L, size=(18, 2))
    ids = rng.choice(5, size=18, p=[0.3, 0.24, 0.12, 0.2, 0.14])
    puddles = Puddles(5, L, seeds, ids, softness=0.45 * MM, rng=rng, warp_amp=1.0 * MM,
                      warp_scale=1.5 * MM)
    strokes = [KnifeStroke(12.0, 7.0 * MM, 0.5 * MM, L, rng, alpha=1.5, lane_contrast=0.7),
               KnifeStroke(195.0, 2.0 * MM, 0.25 * MM, L, rng, alpha=1.0, lane_contrast=0.8)]
    build_base_film(sim, puddles, strokes, GLOBAL["base_film_thickness"].value, rng)
    return sim, inks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=256)
    ap.add_argument("--L", type=float, default=20.0, help="domain size, mm")
    ap.add_argument("--view", type=float, default=15.0, help="field of view, mm")
    ap.add_argument("--tend", type=float, default=2.4)
    ap.add_argument("--fps", type=float, default=24.0, help="frames per simulated second")
    ap.add_argument("--play-fps", type=float, default=None,
                    help="frame rate of the MP4 (default --fps; half of it gives 2x slow motion)")
    ap.add_argument("--upsample", type=int, default=2)
    ap.add_argument("--snap-times", type=str, default="0.05,0.3,0.9,1.5,2.4")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=str, default="out/demo")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, "frames"), exist_ok=True)
    rng = np.random.default_rng(args.seed)
    sim, inks = build(args, rng)
    ren = MacroRenderer(inks, upsample=args.upsample)
    c0 = (args.L - args.view) / 2 * MM
    window = (c0, c0 + args.view * MM, c0, c0 + args.view * MM)

    drips = sorted(DRIPS)
    snaps = [float(s) for s in args.snap_times.split(",") if s]
    frame_dt = 1.0 / args.fps
    n_frames = int(round(args.tend * args.fps)) + 1
    t_wall = time.time()
    log = []
    di = 0
    for f in range(n_frames):
        t_frame = f * frame_dt
        # advance, depositing drips exactly at their landing times
        while True:
            t_next = drips[di][0] if di < len(drips) else np.inf
            if t_next <= t_frame + 1e-12:
                sim.advance_to(t_next)
                t, x, y, D, seq, widths, ang, swirl = drips[di]
                comp = StripedDrop(5, seq, widths, ang, GLOBAL["post_impact_spread_factor"].value * D * MM,
                                   rng, swirl=swirl)
                deposit_drop(sim, x * MM, y * MM, D * MM, comp,
                             spread=GLOBAL["post_impact_spread_factor"].value,
                             push=GLOBAL["post_impact_push_fraction"].value,
                             residual=GLOBAL["post_impact_residual_film"].value,
                             crown=GLOBAL["impact_crown_lobes"].value, rng=rng)
                sim.dt = 1e-5
                di += 1
            else:
                break
        sim.advance_to(t_frame)
        img = ren.render(sim, window=window)
        Image.fromarray(img).save(os.path.join(args.out, "frames", f"f{f:04d}.png"))
        for s in snaps:
            if abs(s - t_frame) < 0.5 * frame_dt:
                np.savez_compressed(os.path.join(args.out, f"state_t{t_frame:.2f}.npz"),
                                    h=sim.h.astype(np.float32), c=sim.c.astype(np.float16),
                                    t=sim.t, dx=sim.dx)
        rec = dict(frame=f, t=round(sim.t, 4), steps=sim.steps, dt=sim.dt,
                   hmax_mm=float(sim.h.max() * 1e3), hmin_um=float(sim.h.min() * 1e6),
                   mg=list(sim.last_mg), wall_s=round(time.time() - t_wall, 1))
        log.append(rec)
        print(json.dumps(rec), flush=True)
    with open(os.path.join(args.out, "log.json"), "w") as fh:
        json.dump(log, fh, indent=1)
    mp4 = os.path.join(args.out, "demo.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.play_fps or args.fps),
                    "-i", os.path.join(args.out, "frames", "f%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", mp4], check=False)
    print("done", mp4)


if __name__ == "__main__":
    main()
