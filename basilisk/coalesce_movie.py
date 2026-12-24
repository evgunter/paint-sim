"""Side-view movie of one or more splash-back / coalescence runs, side by side.

    python coalesce_movie.py pc-1.8 pc-5.4 --labels "1.8 mPa·s,5.4 mPa·s" \
        --dt 0.2 --t1 20 --slow 250 --out coalesce.mp4

Each panel is a vertical slice through the axis at true scale, as in
splash_figure.py: drop ink blue, the ink already on the card yellow, air white.
`--slow 250` plays 1 ms of the run in a quarter of a second of video.
"""
import argparse
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from splash_figure import load, section, FONT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--labels", default="", help='comma- or (if any) semicolon-separated')
    ap.add_argument("--dt", type=float, default=0.2, help="snapshot interval of the runs, ms")
    ap.add_argument("--t1", type=float, default=20.0, help="last time, ms")
    ap.add_argument("--height", type=float, default=3.6, help="slice height shown, mm")
    ap.add_argument("--radius", type=float, default=2.4, help="slice half-width shown, mm")
    ap.add_argument("--px", type=float, default=110.0, help="pixels per mm")
    ap.add_argument("--slow", type=float, default=250.0, help="slow-motion factor")
    ap.add_argument("--hold", type=float, default=1.0, help="seconds to hold the last frame")
    ap.add_argument("--out", default="coalesce.mp4")
    args = ap.parse_args()
    labels = (args.labels.split(";") if ";" in args.labels else args.labels.split(",")) \
        if args.labels else args.runs
    font = ImageFont.truetype(FONT, 22) if os.path.exists(FONT) else ImageFont.load_default()
    small = ImageFont.truetype(FONT, 18) if os.path.exists(FONT) else ImageFont.load_default()
    pw, ph = int(2 * args.radius * args.px), int(args.height * args.px)
    gap, top = 16, 40
    W = len(args.runs) * pw + (len(args.runs) - 1) * gap
    W += W % 2
    H = ph + top + 30
    H += H % 2
    times = np.round(np.arange(0.0, args.t1 + 1e-9, args.dt), 3)
    last = {}
    with tempfile.TemporaryDirectory() as tmp:
        n = 0
        for t in times:
            frame = Image.new("RGB", (W, H), "white")
            d = ImageDraw.Draw(frame)
            for i, run in enumerate(args.runs):
                fn = os.path.join(run, f"snap-{t:05.1f}.bin")
                if os.path.exists(fn):
                    f, phi = load(fn)
                    last[run] = section(f, phi, args.height, args.radius, args.px)
                if run in last:
                    frame.paste(last[run], (i * (pw + gap), top))
                d.text((i * (pw + gap) + 4, 8), labels[i], fill=(30, 30, 30), font=font)
            d.text((4, H - 26), f"{t:4.1f} ms    shown {args.slow:.0f} times slower than real time",
                   fill=(90, 90, 90), font=small)
            x1 = W - 8                                     # 1 mm scale bar, bottom right
            d.line([(x1 - args.px, H - 14), (x1, H - 14)], fill=(60, 60, 60), width=3)
            d.text((x1 - args.px - 52, H - 26), "1 mm", fill=(90, 90, 90), font=small)
            frame.save(os.path.join(tmp, f"f{n:05d}.png"))
            n += 1
        fps = 1000.0 / (args.dt * args.slow)
        for _ in range(int(round(args.hold * fps))):      # a pause before the loop starts again
            frame.save(os.path.join(tmp, f"f{n:05d}.png"))
            n += 1
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:g}",
                        "-i", os.path.join(tmp, "f%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "18", "-movflags", "+faststart", args.out], check=True)
    print(args.out, n, "frames at", round(fps, 2), "fps")


if __name__ == "__main__":
    main()
