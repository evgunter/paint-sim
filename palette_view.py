"""
Draw a scene's palette: the dabs of paint partly mixed by the knife that its formed
blobs are made from (scenes/README.md, "Blobs that form themselves").

    python palette_view.py scenes/wine_marble.toml                    # with a grid in mm
    python palette_view.py scenes/wine_marble.toml --seeds 6,7,8      # other arrangements
    python palette_view.py scenes/wine_marble.toml --stages 0,2,5,8   # after so many strokes
    python palette_view.py scenes/wine_marble.toml --plain --px 1500 --out palette.png
    python palette_view.py scenes/ribbons.toml --drip 1               # a painted scene: this drip's paints
    python palette_view.py scenes/ribbons.toml --drip 1 --paint scenes/paints/ember.toml

Painted scenes (round 13) are shown as mixed, before the pigment strays and without
particles; each drip has its own arrangement of the paints.  The grid gives the positions to use for load_mm.  Takes about a minute the first time
(the strokes' maps are then kept in out/_palettes).
"""
import argparse
import os
import tomllib
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from inksim.formation import _unstir_many, make_palette
from inksim.materials import GLOBAL
from inksim.paint import load_set, recipe_table, use_set
from inksim.recolor import ink_swatch
from inksim.render import ink_optics, swatch_rgb
from make_art import make_inks, painted_blob, palette_spec, pigment_light


def view(look, size, px, strokes=None, sub=3):
    """The palette from above, `px` pixels wide, `sub` x `sub` samples per pixel.
    look(x, y, strokes): the colours there (sRGB)."""
    n = px * sub
    x = ((np.arange(n) + 0.5) / n - 0.5) * size
    out = np.empty((px, px, 3))
    for a in range(0, px, 64):                         # in bands, to save memory
        b = min(a + 64, px)
        c = look(*np.meshgrid(x, x[a * sub:b * sub]), strokes)
        out[a:b] = (c ** 2.2).reshape(b - a, sub, px, sub, 3).mean((1, 3))
    return Image.fromarray((255 * out ** (1 / 2.2) + 0.5).astype(np.uint8))


def painted(pal, dabs, inks, opac, steps=24):
    """The colours of a painted palette: every dab from its own recipe to the one it drifts to."""
    K, S = (np.array(v) for v in zip(*(ink_optics(np.asarray(i.K.value, float), np.asarray(i.S.value, float), o)
                                       for i, o in zip(inks, opac))))
    t, d = np.linspace(0, 1, steps + 1)[:, None], GLOBAL["recolor_reference_thickness"].value
    mix = (1 - t) * dabs.A[:, None] + t * dabs.B[:, None]
    table = swatch_rgb(mix @ K, mix @ S, d)
    w = 1.25 * pal.lim

    def look(x, y, strokes):
        X, Y = np.array(x, float).ravel(), np.array(y, float).ravel()
        _unstir_many(X, Y, pal.S[:strokes], pal.lim, pal.cell)
        i, j = (np.clip((v + w) / (2 * w) * 65535, 0, 65534).astype(np.uint32) for v in (X, Y))
        dab, lev = dabs.codes((j << 16) | i)
        return table[dab, (lev * (steps / 255) + 0.5).astype(int)].reshape(np.shape(x) + (3,))
    return look


def grid(im, size, text):
    d = ImageDraw.Draw(im)
    n, half = im.width, 500 * size
    for m in range(-5 * int(half // 5), int(half) + 1, 5):
        p = (m / (2 * half) + 0.5) * n
        d.line([(p, 0), (p, n)], fill=(255, 255, 255))
        d.line([(0, p), (n, p)], fill=(255, 255, 255))
        d.text((p + 3, 2), str(m), fill=(255, 255, 0))
        d.text((3, p + 2), str(m), fill=(255, 255, 0))
    d.text((n - 8 * len(text), n - 14), text, fill=(255, 255, 0))
    return im


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene")
    ap.add_argument("--drip", type=int, help="the palette of this [[drip]] (0: the first), if it has its own")
    ap.add_argument("--seeds", help="other seeds, e.g. 6,7,8")
    ap.add_argument("--stages", help="after so many strokes, e.g. 0,2,5,8")
    ap.add_argument("--px", type=int, default=800, help="width of each picture")
    ap.add_argument("--plain", action="store_true", help="no grid")
    ap.add_argument("--paint", default="", metavar="SET", help="show it in this paint set (scenes/paints/*.toml)")
    ap.add_argument("--out", help="[out/palette_<scene>.png]")
    a = ap.parse_args()
    cfg = tomllib.load(open(a.scene, "rb"))
    named = cfg.get("paint", {}).get("set")
    if a.paint or named:
        a.paint = a.paint or os.path.join(os.path.dirname(a.scene), named)
        use_set(cfg, load_set(a.paint), a.paint)
    names, inks, opac, _ = make_inks(cfg)
    colours = np.array([ink_swatch(i, o) for i, o in zip(inks, opac)])
    drip = cfg["drip"][a.drip] if a.drip is not None else {}
    spec = palette_spec(cfg, drip, names)
    if cfg.get("paint"):                               # its place in the landing order seeds its paints
        landed = sorted(cfg.get("drip", []), key=lambda d: d.get("t", 0.0))
        label = 0 if a.drip is None else 1 + [d is drip for d in landed].index(True)
        pn, recipes = recipe_table(cfg["paint"]["paints"], names)
    ids = [names.index(n) for n in spec["inks"]]
    pics = []
    for sd in [int(v) for v in a.seeds.split(",")] if a.seeds else [spec.get("seed", 1)]:
        pal = make_palette(dict(spec, seed=sd), ids, spec["weights"], cache="out/_palettes")
        if cfg.get("paint"):
            b = painted_blob(SimpleNamespace(lim=pal.lim, size=pal.size), cfg, drip, pn, recipes,
                             pigment_light(inks, opac), label)
            look = painted(pal, b.paint.dabs, inks, opac)
        else:
            look = lambda x, y, st, pal=pal: colours[pal.ink(x, y, strokes=st)]
        for st in [int(v) for v in a.stages.split(",")] if a.stages else [None]:
            im = view(look, pal.size, a.px, st)
            pics.append(im if a.plain else grid(im, pal.size, f"seed {sd}" + (f", {st} strokes" if st is not None else "")))
    gap = 8
    sheet = Image.new("RGB", (len(pics) * (a.px + gap) - gap, a.px), (255, 255, 255))
    for i, im in enumerate(pics):
        sheet.paste(im, (i * (a.px + gap), 0))
    out = a.out or f"out/palette_{os.path.splitext(os.path.basename(a.scene))[0]}.png"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    sheet.save(out)
    print(out, sheet.size)
