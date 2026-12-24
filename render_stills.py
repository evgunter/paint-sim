"""
Re-render saved simulation states as high-resolution stills.

    python render_stills.py out/demo --upsample 3 --view 15
    python render_stills.py out/demo --crop 9.5,9.0,5 --upsample 6     # 5 mm detail at (9.5, 9.0) mm
    python render_stills.py out/paper --substrate metal --opacity 0.1  # same ink, other look
    python render_stills.py out/flow_aid --colors                      # each ink's colour now
    python render_stills.py out/flow_aid --times 14 --upsample 1 \
        --ink blue=#1d3f9a --ink yellow=#f2a20f                          # quick recoloured look
    python render_stills.py out/hover_nospray --times 14 --upsample 4 --format png \
        --palette scenes/palettes.toml:midnight                          # a colour set, print size
    python render_stills.py out/tideline --times 2.9 --upsample 4 \
        --paint scenes/paints/moss.toml --format png                     # the same flow, other paints
    python render_stills.py out/match1_thick --times 19.95 --upsample 4 \
        --looks scenes/match1_particles.toml --add-clouds                # its light, cloud and particles

The simulation saves its state (film height h, layered ink fractions c and, when
drying, the concentration factor z) at a few times; lighting, camera, substrate
and crop can be changed here without re-running it.  For runs made with
make_art.py the scene's own render settings are the defaults.

Runs made with [canvas] fine_lines carry material maps: the colour is then drawn
from the inks' original patterns at print resolution (--coarse draws it from the
flow grid instead, as before).  --hairlines scales the knife's hairlines in that
colour (0.3: a third as strong); they leave no relief, so the flow is the same.

Ink colours can be changed too, since colour never enters the flow: --ink takes
an ink's name in the scene and either a library pigment or #rrggbb, the colour a
0.1 mm layer of that ink shows on white card (see inksim/recolor.py).  --colors
lists each ink's current #rrggbb to start from.  --palette FILE:NAME takes a
colour set from a palettes file; a ranked set gives its colours to the inks in
order of how much of the piece each covers.  An upsample of 1 gives a quick
look (a few seconds); the scene's own upsample gives the print.
"""
import argparse
import copy
import glob
import json
import os
import pickle
import sys
import tomllib
import types

if any(a.split("=")[0] == "--jobs" for a in sys.argv):    # several processes: one thread each, and a threading
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")    # layer that survives a fork (before numpy and numba load)
    os.environ.setdefault("NUMBA_THREADING_LAYER", "forksafe")

import numpy as np
from PIL import Image

from inksim.materials import GLOBAL, INKS
from inksim.render import MacroRenderer, Studio
from inksim.maps import MaterialMaps
from inksim.paint import ColourInMaps, Grains, dressed, load_set, use_set
from inksim.scene import Beads, bead_footprint

INK_ORDER = ["phthalo_blue", "quin_magenta", "hansa_yellow", "titanium_white", "carbon_black"]
MM = 1e-3


def with_listed_beads(beads, scene, K, t):
    """The state's ink beads, with the clear beads that the scene file lists up to time t."""
    with open(scene, "rb") as fh:
        listed = tomllib.load(fh).get("bead", [])
    out = Beads(K)
    if beads is not None:
        for row, comp in zip(beads.rows, beads.comp):
            if comp.sum() > 1e-6:
                out.add(*row[:5], comp, row[5])
    th = np.deg2rad(GLOBAL["bead_contact_angle_water"].value)
    for b in listed:
        if t is None or b.get("t", 0.0) <= t + 1e-6:
            x, y = (float(v) * MM for v in b["at_mm"])
            out.add(x, y, bead_footprint(b["diameter_mm"] * MM, th), th, -1, None, b.get("t", 0.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="folder holding state_t*.npz")
    ap.add_argument("--upsample", type=int, default=3)
    ap.add_argument("--view", type=float, default=None,
                    help="field of view, mm, centred (default: the view of the piece's own prints)")
    ap.add_argument("--crop", type=str, default="",
                    help="x,y,size in mm: render a square detail instead of the centred view")
    ap.add_argument("--times", type=str, default="", help="only these state times, e.g. 2.5,14")
    ap.add_argument("--f-number", type=float, default=None)
    ap.add_argument("--focus-stack", type=int, default=None,
                    help="frames of a focus stack, from the ground up to the tallest ink (1: one shot)")
    ap.add_argument("--beads-from", metavar="SCENE", default=None,
                    help="draw the clear beads this scene file lists ([[bead]]) in place of the run's own: "
                         "they are drawn, not simulated, so they can still be moved or added")
    ap.add_argument("--bead-light", action=argparse.BooleanOptionalAction, default=None,
                    help="beads gather the lamp's light on the paint under them and cast shadows (default: as the scene says)")
    ap.add_argument("--exposure", type=float, default=None)
    ap.add_argument("--key-azimuth", type=float, default=None)
    ap.add_argument("--substrate", type=str, default=None,
                    help="white | paper | metal | a flat reflectance, e.g. 0.05 for black card")
    ap.add_argument("--opacity", type=float, default=None, help="one value for all pigmented inks")
    ap.add_argument("--brush-deg", type=float, default=None)
    ap.add_argument("--vignette", type=float, default=None)
    ap.add_argument("--format", type=str, default="jpg", help="jpg or png")
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--ink", action="append", default=[], metavar="NAME=COLOUR",
                    help="recolour an ink: a library pigment or #rrggbb (repeatable)")
    ap.add_argument("--palette", type=str, default="",
                    help="FILE:NAME, a colour set from a palettes file (see scenes/palettes.toml)")
    ap.add_argument("--colors", action="store_true", help="list each ink's colour and stop")
    ap.add_argument("--paint", metavar="SET", default="",
                    help="paint the finished piece again with a paint set, e.g. scenes/paints/moss.toml: the same "
                         "flow, other paints (pieces whose blobs were formed on a palette, rounds 10 on)")
    ap.add_argument("--picture", metavar="FILE", default="",
                    help="a photo laid out in the piece's paints, as if it had been the starting configuration: on the "
                         "palette the knife worked through, and as the wet film on the canvas (see [paint.picture])")
    ap.add_argument("--picture-on", metavar="WHERE", default="palette,ground", help="palette, ground or both (default)")
    ap.add_argument("--tag", type=str, default="", help="added to output file names")
    ap.add_argument("--jobs", type=int, default=1, metavar="N",
                    help="share the picture among N processes, e.g. one per core: the same picture, sooner "
                         "(each needs a good part of a GB more for a painted piece)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a render-time scene setting, e.g. inks.white.pearl=0.5")
    ap.add_argument("--sharpen", type=float, default=None,
                    help="how crisp edges between ink bodies are with material maps (default 16, fine_lines_sharpen)")
    ap.add_argument("--smooth", type=float, default=None, metavar="CELLS",
                    help="average the material maps over this many cells before drawing (default 0; 1 turns the "
                         "row of beads that a sheet of paint thinner than a cell leaves into an even line)")
    ap.add_argument("--coarse", action="store_true",
                    help="colour from the flow grid even if the run carries material maps")
    ap.add_argument("--looks", type=str, default="", metavar="SCENE",
                    help="take [render] (light, grains ...) and [[base.clouds]] from this scene file "
                         "instead of the run's own (same inks), e.g. scenes/match1_particles.toml")
    ap.add_argument("--add-clouds", action="store_true",
                    help="lay the scene's [[base.clouds]] into the saved ground (a run made before "
                         "them: their colour shows, but the flow did not feel them)")
    ap.add_argument("--hairlines", type=float, default=None, metavar="FACTOR",
                    help="scale the knife strokes' hairline contrast in the drawn colour, e.g. 0.3 (fine "
                         "lines only; hairlines leave no relief, so the flow is unchanged)")
    args = ap.parse_args()

    # defaults: the scene's render settings (make_art.py runs) or the demo's
    rc, opac, names = {}, None, None
    scene = os.path.join(args.run, "scene.toml")
    if os.path.exists(scene):
        from make_art import make_inks
        if os.path.exists(os.path.join(args.run, "scene.json")):    # with the run's overrides
            with open(os.path.join(args.run, "scene.json")) as fh:
                cfg = json.load(fh)
        else:
            with open(scene, "rb") as fh:
                cfg = tomllib.load(fh)
        from make_art import set_path, grain_specs
        if args.looks:                                   # another scene's render settings and clouds
            with open(args.looks, "rb") as fh:
                other = tomllib.load(fh)
            cfg["render"] = other.get("render", {})
            if cfg.get("paint"):                         # (what the paint set says about the light stays)
                cfg["paint"]["scene_render"] = cfg["render"]
                cfg["render"] = dressed(cfg["render"], cfg["paint"].get("look", {"exposure_times": 1.0}))
            if "clouds" in other.get("base", {}):
                cfg.setdefault("base", {})["clouds"] = other["base"]["clouds"]
        own = copy.deepcopy(cfg)
        if args.paint:
            use_set(cfg, load_set(args.paint), args.paint)
            args.tag = args.tag or cfg["paint"]["set"]
        if args.picture:
            if not cfg.get("paint"):
                raise SystemExit("--picture needs a paint set to mix it from (--paint)")
            cfg["paint"]["picture"] = dict(cfg["paint"].get("picture") or {}, file=os.path.abspath(args.picture),
                                           on=args.picture_on.split(","))
            args.tag = args.tag or os.path.splitext(os.path.basename(args.picture))[0]
        for kv in args.set:
            k, v = kv.split("=", 1)
            set_path(cfg, k.strip(), v.strip())
        from inksim.materials import override
        changed = override(cfg.get("materials"))         # e.g. --set materials.pearl_tint_white=0.35
        if changed:
            print("materials:", " ".join(f"{k}={v}" for k, v in changed.items()))
        rc = cfg.get("render", {})
        if args.opacity is not None:                     # one opacity for all, as below
            rc["opacity"] = args.opacity
            for spec in cfg["inks"].values():
                spec.pop("opacity", None)
        if args.palette:                                 # a named or ranked colour set
            from inksim.recolor import coverage, palette_colors
            pfile, _, pname = args.palette.rpartition(":")
            with open(pfile, "rb") as fh:
                pal = tomllib.load(fh)[pname]
            states = sorted(glob.glob(os.path.join(args.run, "state_t*.npz")))
            want = [float(t) for t in args.times.split(",") if t]
            if want:
                states = [p for p in states if min(abs(float(os.path.basename(p)[7:-4]) - w)
                                                   for w in want) < 0.02] or states
            st = np.load(states[-1])
            cov = coverage(st["c"], cfg["canvas"].get("view_mm", cfg["canvas"]["size_mm"])
                           / cfg["canvas"]["size_mm"])
            mapped = palette_colors(pal, [str(n) for n in st["inks"]], cfg["inks"], cov)
            args.ink = [f"{k}={v}" for k, v in mapped.items()] + args.ink
            if not args.tag:
                args.tag = pname
            print("palette", pname + ":", " ".join(args.ink))
        for item in args.ink:
            ink_name, _, colour = item.partition("=")
            if ink_name not in cfg["inks"]:
                raise SystemExit(f"no ink {ink_name!r} in this scene: {', '.join(cfg['inks'])}")
            cfg["inks"][ink_name]["color"] = colour.strip()
        names, inks, opac, _ = make_inks(cfg)
    elif args.ink or args.colors or args.set or args.paint or args.picture:
        raise SystemExit("--ink, --set, --paint, --picture and --colors need a run made with make_art.py (scene.toml)")
    painted = names is not None and cfg.get("paint")
    if args.colors:
        from inksim.recolor import ink_swatch, rgb_to_hex
        for n, ink, op in zip(names, inks, opac):
            if ink.pigment != "none":
                print(f"{n:12s} {rgb_to_hex(ink_swatch(ink, op))}   ({ink.name}, opacity {op:g})")
        return
    if args.ink and not args.tag:
        args.tag = "_".join(i.replace("=", "-").replace("#", "") for i in args.ink)
    pick = lambda a, key, dflt: a if a is not None else rc.get(key, dflt)

    def as_number(v):                                    # "0.05" on the command line = a flat reflectance
        try:
            return float(v)
        except (TypeError, ValueError):
            return v
    out = args.out or os.path.join(args.run, "stills")
    os.makedirs(out, exist_ok=True)
    want = [float(t) for t in args.times.split(",") if t]
    for path in sorted(glob.glob(os.path.join(args.run, "state_t*.npz"))):
        st = np.load(path)
        tt = float(st["t"]) if "t" in st else None
        if want and (tt is None or min(abs(tt - w) for w in want) > 0.02):
            continue
        h = st["h"].astype(np.float64)
        c = st["c"].astype(np.float64)
        z = st["z"].astype(np.float64) if "z" in st else None
        dx = float(st["dx"])
        if names is None:
            ink_names = [str(n) for n in st["bases"]] if "bases" in st else INK_ORDER
            inks = [INKS[n] for n in ink_names]
        op = args.opacity if args.opacity is not None else (opac if opac is not None else 0.0)
        L = h.shape[0] * dx
        as_paint = {}
        if painted:
            as_paint = dict(particles=Grains(painted["particles"], names, L, seed=cfg.get("canvas", {}).get("seed", 1)),
                            lens=rc.get("lens_um", GLOBAL["lens_blur"].value / 1e-6) * 1e-6)
        ren = MacroRenderer(inks, studio=Studio(**{**rc.get("studio", {}),
                                                   "key_azimuth_deg": pick(args.key_azimuth, "key_azimuth_deg", 225.0)}),
                            shading=pick(None, "shading", 0.38), black_point=rc.get("black_point", 0.0),
                            grains=grain_specs(rc, names) if names is not None else None,
                            bead_light=pick(args.bead_light, "bead_light", False),
                            upsample=args.upsample, f_number=pick(args.f_number, "f_number", 5.6),
                            focus_stack=pick(args.focus_stack, "focus_stack", 1),
                            exposure=pick(args.exposure, "exposure", 1.0),
                            substrate=as_number(pick(args.substrate, "substrate", "white")), opacity=op,
                            brush_deg=pick(args.brush_deg, "brush_deg", 20.0),
                            vignette=pick(args.vignette, "vignette", 0.12 if not rc else 0.0),
                            fine_sharpen=pick(args.sharpen, "fine_sharpen", None),
                            fine_smooth=pick(args.smooth, "fine_smooth", 0.0), jobs=args.jobs, **as_paint)
        if args.crop:
            x, y, s = (float(v) * MM for v in args.crop.split(","))
            window = (x - s / 2, x + s / 2, y - s / 2, y + s / 2)
            tag = "crop_{:.1f}_{:.1f}_{:.1f}".format(*(v / MM for v in (x, y, s)))
        else:
            canvas = cfg.get("canvas", {})
            view = (args.view or canvas.get("view_mm", 15.0)) * MM
            ox, oy = (0.0, 0.0) if args.view else canvas.get("view_offset_mm", [0.0, 0.0])
            window = tuple((L - view) / 2 + v for v in (ox * MM, ox * MM + view, oy * MM, oy * MM + view))
            tag = "full"
        sim = types.SimpleNamespace(h=h, c=c, z=z, dx=dx)
        maps = None
        pp = os.path.join(args.run, "patterns.pkl")
        if "maps_base" in st and os.path.exists(pp) and not args.coarse:
            with open(pp, "rb") as fh:
                pk = pickle.load(fh)
            if args.hairlines is not None:      # the knife's hairlines, toned up or down
                for pat in pk["patterns"].values():
                    for stroke in getattr(pat, "strokes", []):
                        if getattr(stroke, "hairline_contrast", 0.0) > 0:
                            stroke.hairline_contrast *= args.hairlines
            if args.add_clouds and names is not None:
                from make_art import cloud_list
                ground = pk["patterns"][0].puddles
                ground.clouds = cloud_list(cfg["base"], names, L,
                                           cfg["base"].get("seed", cfg.get("canvas", {}).get("seed", 1)))
            if painted:
                if args.paint or args.picture or not own.get("paint") or args.set:      # other paints than it was printed with
                    from make_art import repaint
                    pk["patterns"] = repaint(pk["patterns"], pk["info"], cfg, own, args.run, L)
                aid = pk.get("fa")
                if aid is not None:
                    aid = c[-1]
                    pk["fa"] = len(names) - 1
                sim.c = c = ColourInMaps(len(names), c.shape[1:], aid)
            maps = MaterialMaps.from_state(st, pk["patterns"], fa=pk.get("fa"), info=pk.get("info"))
        elif painted:
            raise SystemExit("a painted piece needs its material maps (patterns.pkl)")
        beads = Beads.from_state(st, c.shape[0]) if "beads" in st else None
        if args.beads_from:
            beads = with_listed_beads(beads, args.beads_from, c.shape[0], tt)
        img = ren.render(sim, window=window, maps=maps, beads=beads)
        name = os.path.splitext(os.path.basename(path))[0] + f"_{tag}" \
            + (f"_{args.tag}" if args.tag else "") + f".{args.format}"
        if args.format == "png":
            Image.fromarray(img).save(os.path.join(out, name))
        else:
            Image.fromarray(img).save(os.path.join(out, name), quality=args.quality)
        print(name, img.shape)


if __name__ == "__main__":
    main()
