"""
One finished piece in several colour sets, side by side, without re-running it.

    python palette_sheet.py out/flow_aid scenes/palettes.toml
    python palette_sheet.py out/flow_aid scenes/palettes.toml --only earth,ocean --size 1536
    python palette_sheet.py out/hover_nospray scenes/palettes.toml --only midnight,ember --out dark.jpg

Renders the piece's saved state once per palette (plus "as made") with
render_stills.py --ink, then lays the results out with each ink's swatch.
A 768 px tile takes about 15 s.  A ranked set (`ranked = [...]`) gives its
colours to the inks in order of how much of the piece each covers.  To print
one set full size: render_stills.py --palette scenes/palettes.toml:NAME with
the scene's upsample.
"""
import argparse
import os
import subprocess
import sys
import tomllib

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from make_art import make_inks, view_size
from inksim.recolor import ink_swatch, rgb_to_hex, coverage, palette_colors

FONT = "/usr/share/fonts/opentype/inter/Inter-Regular.otf"
FONT_B = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"


def font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="a make_art.py output folder")
    ap.add_argument("palettes", help="TOML file of colour sets (see scenes/palettes.toml)")
    ap.add_argument("--time", type=float, default=None, help="state time (default: the last)")
    ap.add_argument("--only", default="", help="comma-separated palette names")
    ap.add_argument("--size", type=int, default=768, help="approximate tile size, px")
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--out", default="", help="sheet file (default: <run>/palettes.jpg)")
    args = ap.parse_args()

    with open(os.path.join(args.run, "scene.toml"), "rb") as fh:
        cfg = tomllib.load(fh)
    with open(args.palettes, "rb") as fh:
        pals = tomllib.load(fh)
    if args.only:
        pals = {k: pals[k] for k in args.only.split(",")}
    pals = {"as made": {}, **pals}
    canvas = cfg["canvas"]
    view = view_size(canvas, canvas["size_mm"])
    view_cells = canvas["cells"] * view[0] / canvas["size_mm"]
    up = max(1, round(args.size / view_cells))
    times = sorted(float(f[7:-4]) for f in os.listdir(args.run)
                   if f.startswith("state_t") and f.endswith(".npz"))
    t = times[-1] if args.time is None else args.time
    tile_dir = os.path.join(args.run, "palettes")
    os.makedirs(tile_dir, exist_ok=True)

    st = np.load(os.path.join(args.run, f"state_t{t:05.2f}.npz"))
    names = [str(n) for n in st["inks"]]
    cov = coverage(st["c"], [v / canvas["size_mm"] for v in view])
    print("coverage:", ", ".join(f"{n} {v:.2f}" for n, v in sorted(zip(names, cov), key=lambda r: -r[1])
                                 if n in cfg["inks"]))
    tiles = []
    for name, pal in pals.items():
        tag = "pal-" + name.replace(" ", "_")
        pal = palette_colors(pal, names, cfg["inks"], cov)
        cmd = [sys.executable, "render_stills.py", args.run, "--times", f"{t:g}",
               "--upsample", str(up), "--out", tile_dir, "--tag", tag]
        if view[0] == view[1]:
            cmd += ["--view", str(canvas.get("view_mm", 15.0))]
        for ink, col in pal.items():
            cmd += ["--ink", f"{ink}={col}"]
        subprocess.run(cmd, check=True, cwd=os.path.dirname(os.path.abspath(__file__)))
        img = Image.open(os.path.join(tile_dir, f"state_t{t:05.2f}_full_{tag}.jpg"))
        c2 = {**cfg, "inks": {k: {**v, **({"color": pal[k]} if k in pal else {})}
                              for k, v in cfg["inks"].items()}}
        names, inks, opac, _ = make_inks(c2)
        sw = [(n, rgb_to_hex(ink_swatch(i, o))) for n, i, o in zip(names, inks, opac)
              if i.pigment != "none"]
        tiles.append((name, img, sw))
        print(name, " ".join(f"{n} {h}" for n, h in sw), flush=True)

    # lay out: tile, then palette name and swatches beneath
    W = tiles[0][1].width
    pad, cap = W // 32, W // 6
    f1, f2 = font(FONT_B, W // 26), font(FONT, W // 44)
    cols = min(args.cols, len(tiles))
    rows = -(-len(tiles) // cols)
    sheet = Image.new("RGB", (cols * W + (cols + 1) * pad, rows * (W + cap) + (rows + 1) * pad), "white")
    dr = ImageDraw.Draw(sheet)
    for i, (name, img, sw) in enumerate(tiles):
        x0 = pad + (i % cols) * (W + pad)
        y0 = pad + (i // cols) * (W + cap + pad)
        sheet.paste(img.resize((W, W)), (x0, y0))
        dr.text((x0, y0 + W + pad // 2), name, fill=(30, 30, 30), font=f1)
        sx, sy, ss = x0, y0 + W + pad // 2 + int(W / 26 * 1.6), W // 18
        step = W // len(sw)
        for n, hx in sw:
            rgb = tuple(int(hx[j:j + 2], 16) for j in (1, 3, 5))
            dr.rectangle([sx, sy, sx + ss, sy + ss], fill=rgb, outline=(200, 200, 200))
            dr.text((sx + ss + 6, sy - 2), n, fill=(60, 60, 60), font=f2)
            dr.text((sx + ss + 6, sy + ss // 2), hx, fill=(120, 120, 120), font=f2)
            sx += step
    out = args.out or os.path.join(args.run, "palettes.jpg")
    sheet.save(out, quality=90)
    print(out, sheet.size)


if __name__ == "__main__":
    main()
