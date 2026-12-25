"""
Quick look at a scene's base film (the inks laid down and knifed, before any drip),
in seconds instead of a run: the pattern is evaluated straight from the scene, and
the inks' colours are mixed simply (in linear light, as seen from above through a
semi-opaque film), not with the print renderer's pigment optics.

    python base_preview.py scenes/forest.toml
    python base_preview.py scenes/forest.toml --set base.band_mm=1.6 --set base.blend_mm=[0.4,1.2]
    python base_preview.py scenes/forest.toml --vary base.blend_mm "[0.1,0.3]" "[0.4,1.2]" "[0.8,2.0]"

Writes out/<scene name>_base.png (or --out); --vary makes one tile per
value, side by side.
"""
import argparse
import os
import tomllib

import numpy as np
from PIL import Image, ImageDraw

from make_art import (make_base, set_path, plan_drips, make_inks, drip_mix, speckle_spec, view_box, view_size,
                      FLOW_AID, MM)
from inksim.scene import impact_spread, fall_speed, FanDrop
from inksim.materials import GLOBAL
from inksim.paint import load_set, paint_ground, recipe_table, use_set
from inksim.recolor import hex_to_rgb


def srgb_to_lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def ink_rgb(name, spec):
    if "color" in spec and str(spec["color"]).startswith("#"):
        return srgb_to_lin(np.array(hex_to_rgb(spec["color"])))
    defaults = dict(carbon_black="#161616", titanium_white="#efede6", phthalo_blue="#1d3f8a",
                    quin_magenta="#b8326b", hansa_yellow="#e8c22a")
    return srgb_to_lin(np.array(hex_to_rgb(defaults.get(spec.get("base", name), "#808080"))))


def render_base(cfg, px=768, crop=None):
    canvas = cfg.get("canvas", {})
    seed = canvas.get("seed", 1)
    rng = np.random.default_rng(seed)
    L = canvas.get("size_mm", 20.0) * MM
    view, high = (v * MM for v in view_size(canvas))
    names = list(cfg["inks"])
    K = len(names)
    if cfg.get("paint"):           # painted with a set (round 13): the ground is made of its paints
        pn, recipes = recipe_table(cfg["paint"]["paints"], names)
        pattern, strokes = make_base(cfg, pn, len(pn), L, rng, seed)
        pattern = paint_ground(pattern, cfg["base"], pn, recipes, L, seed)
    else:
        pattern, strokes = make_base(cfg, names, K, L, rng, seed)
    x0, _, y0, _ = view_box(canvas, L)
    if crop:                       # (x, y, size) in mm, in the view's own frame
        x0, y0, view = x0 + (crop[0] - crop[2] / 2) * MM, y0 + (crop[1] - crop[2] / 2) * MM, crop[2] * MM
        high = view
    ny = max(int(round(px * high / view)), 1)                             # px: the picture's width
    x = x0 + (np.arange(px) + 0.5) * view / px
    y = y0 + (np.arange(ny) + 0.5) * view / px
    X, Y = np.meshgrid(x, y)
    cols = np.array([ink_rgb(n, cfg["inks"][n]) for n in names])          # (K, 3)
    op = cfg.get("render", {}).get("opacity", 0.85)
    img = np.zeros((ny, px, 3))
    seen = np.zeros((ny, px))
    # top layer first: each layer hides what is under it by about the ink's opacity
    for zeta in (0.92, 0.75, 0.58, 0.42, 0.25, 0.08):
        Xs, Ys = X, Y
        for st in reversed(strokes):
            Xs, Ys = st.inverse(Xs, Ys, zeta)
        comp = pattern(Xs, Ys)                                            # (K, ny, px)
        rgb = np.einsum("kij,kc->ijc", comp, cols)
        a = (1 - seen) * (1 - (1 - op) ** 2)
        img += a[..., None] * rgb
        seen += a
    img += (1 - seen)[..., None] * 0.9
    out = (lin_to_srgb(img) * 255).astype(np.uint8)
    return out, (x0, y0, view)


def drip_rings(cfg):
    """(x, y, radius, time) of each drip's puddle just after landing, in metres."""
    names, inks, _, _ = make_inks(cfg)
    V0 = fall_speed(cfg.get("drips", {}).get("height_mm", GLOBAL["drip_height"].value / MM) * MM)
    rings = []
    for e in plan_drips(cfg):
        if e.get("kind") != "drip":
            continue
        seq, w = drip_mix(e)
        mu = float(np.exp(sum(wi * np.log(inks[k].viscosity.value) for wi, k in zip(w, seq))))
        rho = float(sum(wi * inks[k].density.value for wi, k in zip(w, seq)))
        sig = float(sum(wi * inks[k].surface_tension.value for wi, k in zip(w, seq)))
        sp = impact_spread(e["D"], e.get("V", V0), rho, mu, sig,
                           ref_spread=GLOBAL["post_impact_spread_factor"].value)
        rings.append((e["x"], e["y"], sp * e["D"], e["t"], e))
    return rings


def paint_fans(img, cfg, x0, y0, view, grow=1.25):
    """Paint each fanned drip's stripes over the preview where it lands, as a flat
    disc `grow` times its post-impact puddle (it goes on spreading for a while):
    no flow, no push, no relief; later drips on top."""
    names = list(cfg["inks"])
    cols = np.array([ink_rgb(n, cfg["inks"][n]) for n in names])
    ny, px = img.shape[:2]
    x = x0 + (np.arange(px) + 0.5) * view / px
    y = y0 + (np.arange(ny) + 0.5) * view / px
    X, Y = np.meshgrid(x, y)
    lin = srgb_to_lin(img / 255.0)
    for xd, yd, r, t, e in sorted(drip_rings(cfg), key=lambda q: q[3]):
        if e.get("pattern") != "fan":
            continue
        R = grow * r
        xr, yr = X - xd, Y - yd
        inside = xr ** 2 + yr ** 2 < R ** 2
        if not inside.any():
            continue
        sp = speckle_spec(cfg, names, int(np.random.default_rng(e["fan_seed"]).integers(2 ** 31))) \
            if cfg.get("speckle", {}).get("drips", True) else None
        comp = FanDrop(len(names), e["seq"], e["widths"], R, np.random.default_rng(e["fan_seed"]),
                       apex=e["apex"], apex_deg=e["apex_deg"], twist=e["twist"], repeats=e["repeats"],
                       phase=e["phase"], streaks=e.get("streaks", 0.0), blend=e.get("blend", 0.0),
                       blend_width=tuple(e.get("blend_width", (0.15, 0.45))), load=e.get("load"), speckle=sp)
        c = comp(xr[inside], yr[inside], np.full(int(inside.sum()), 0.9))
        lin[inside] = np.einsum("kn,kc->nc", c, cols)
    return (lin_to_srgb(lin) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--paint", default="", metavar="SET",
                    help="in the paints of this set (scenes/paints/*.toml; default: the one the scene names)")
    ap.add_argument("--vary", nargs="+", default=None, metavar=("KEY", "VALUE"),
                    help="one tile per value of this setting")
    ap.add_argument("--px", type=int, default=512)
    ap.add_argument("--crop", default="", help="x,y,size in mm (view frame): a close-up")
    ap.add_argument("--drips", action="store_true",
                    help="outline where the drips land (scenes with same_drips_any_grid, e.g. kind = \"bands\")")
    ap.add_argument("--fans", action="store_true",
                    help="paint the fanned drips' stripes where they land (flat, no flow): the layout in seconds")
    ap.add_argument("--out", default="", help="image file (default out/<scene>_base.png)")
    args = ap.parse_args()
    with open(args.scene, "rb") as fh:
        cfg0 = tomllib.load(fh)
    named = cfg0.get("paint", {}).get("set")
    if args.paint or named:
        args.paint = args.paint or os.path.join(os.path.dirname(args.scene), named)
        use_set(cfg0, load_set(args.paint), args.paint)
    for kv in args.set:
        k, v = kv.split("=", 1)
        set_path(cfg0, k.strip(), v.strip())
    variants = [(None, cfg0)]
    if args.vary:
        key, vals = args.vary[0], args.vary[1:]
        variants = []
        for v in vals:
            c = _deepcopy(cfg0)
            set_path(c, key, v)
            variants.append((f"{key}={v}", c))
    tiles = []
    for label, c in variants:
        crop = [float(v) for v in args.crop.split(",")] if args.crop else None
        arr, (x0, y0, view) = render_base(c, args.px, crop)
        if args.fans:
            arr = paint_fans(arr, c, x0, y0, view)
        im = Image.fromarray(arr)
        if args.drips:
            d = ImageDraw.Draw(im)
            f = args.px / view
            for x, y, r, t, _ in drip_rings(c):
                cx, cy, rr = (x - x0) * f, (y - y0) * f, r * f
                d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(255, 255, 255), width=2)
                d.ellipse([cx - rr - 2, cy - rr - 2, cx + rr + 2, cy + rr + 2], outline=(0, 0, 0), width=1)
        if label:
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, 8 + 7 * len(label), 18], fill=(255, 255, 255))
            d.text((4, 3), label, fill=(0, 0, 0))
        tiles.append(im)
    W = sum(t.width for t in tiles) + 8 * (len(tiles) - 1)
    sheet = Image.new("RGB", (W, tiles[0].height), (255, 255, 255))
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width + 8
    out = args.out or os.path.join("out", os.path.splitext(os.path.basename(args.scene))[0] + "_base.png")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    sheet.save(out)
    print(out)


def _deepcopy(d):
    import copy
    return copy.deepcopy(d)


if __name__ == "__main__":
    main()
