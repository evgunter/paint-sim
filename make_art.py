"""
Make a piece from a scene file.

    python make_art.py scenes/paper.toml                  # as written
    python make_art.py scenes/paper.toml --cells 256      # quick look at lower resolution
    python make_art.py scenes/paper.toml --out out/try2 --set physics.sigma_contrast=3
    python make_art.py scenes/paper.toml --checkpoint-min 10   # long run, saving its state
    python make_art.py scenes/paper.toml --resume out/paper/checkpoint.npz
    python make_art.py scenes/paper.toml --resume out/paper/state_t14.00.npz \
                       --out out/paper_spritz --spritz 14.5          # a late spritz, added later
    python make_art.py scenes/paper.toml --resume out/paper/state_t14.00.npz \
                       --out out/paper_beads --beads 14.0            # late clear drops that bead up

A scene file (TOML) holds every artistic and physical choice: the palette and
its tweaks (viscosity, surface tension, opacity), the puddles and knife strokes
that make the base film, drips (placed by hand or scattered at random), flow-aid
drops, tools dragged through the wet ink later, drying, the substrate, lighting
and the print size.  See scenes/README.md for the full list of settings.

Writes to out/<scene name>/ (or --out):
  print_t<time>.png      full-resolution stills (prints)
  preview_t<time>.jpg    small previews
  state_t<time>.npz      simulation states, re-renderable with render_stills.py
  video.mp4              when [output] video_fps > 0
  scene.toml, log.json   the settings used and a progress log
  scene.json             the settings with command-line overrides applied (read by
                         render_stills.py)
  checkpoint.npz         the latest full state, with --checkpoint-min
  patterns.pkl           with [canvas] fine_lines: the inks' original patterns, which
                         the saved material maps refer to (see inksim/maps.py)
"""
import pickle
import argparse
import copy
import dataclasses
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import time
import tomllib

import numpy as np
from PIL import Image

from inksim.materials import INKS, GLOBAL, Param, override
from inksim.solver import ThinFilmSim
from inksim.scene import (Puddles, GradedBands, ToneBands, Clouds, KnifeStroke, CombStroke, Swirl, Stir, Slide,
                          apply_specks,
                          slide_distance, build_base_film, StripedDrop, FanDrop,
                          SolidDrop, deposit_drop, apply_tool, impact_spread, fall_speed,
                          Beads, bead_footprint)
from inksim.render import MacroRenderer, Studio
from inksim.recolor import recolor, ink_swatch, srgb_to_lab
from inksim.maps import MaterialMaps, BasePattern
from inksim import formation
from inksim.formation import METHODS, blob_volume, form_blob, make_palette
from inksim.gesture import Pull, TRAIL_KEYS, trailed
from inksim.packed import Folded, fold, pack
from inksim.picture import Picture, PictureDabs, PictureGround
from inksim.paint import (ColourInMaps, Grains, load_set, merged, one_ink, paint_blob, paint_ground,
                          recipe_table, toned, use_set)

MM = 1e-3
FLOW_AID = "flow_aid"
formation.pack, formation.unpack = pack, Folded      # a blob's places stay squeezed until they are needed (see packed.py)


# ----------------------------------------------------------------------------
# scene file helpers
# ----------------------------------------------------------------------------


NAMED = ("paints", "weights", "accents", "accent_weights")      # what a drip's `paint` says about paints by name


def set_path(cfg, dotted, value):
    """--set a.b.c=value (value parsed as TOML); a number picks from a list of
    tables, e.g. stroke.0.travel_mm=3 for the first [[stroke]].  Paints named for a drip
    this way (drip.0.paint.paints=...) are the ones of the set in use."""
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d[int(k)] if isinstance(d, list) else d.setdefault(k, {})
    v = tomllib.loads(f"v = {value}")["v"]
    if isinstance(d, list):
        d[int(keys[-1])] = v
    else:
        d[keys[-1]] = v
    if keys[0] == "drip" and keys[2:3] == ["paint"] and cfg.get("paint", {}).get("set"):
        own = cfg["drip"][int(keys[1])]["paint"]
        for k in (keys[3:] or list(v)):
            if k in NAMED:
                own.setdefault("named_in", {})[k] = cfg["paint"]["set"]


def make_inks(cfg):
    """Palette inks with the scene's viscosity / surface-tension tweaks.

    Returns (names, inks, opacity per ink, flow-aid index or None)."""
    phys = cfg.get("physics", {})
    vscale = phys.get("viscosity_scale", 1.0)
    contrast = phys.get("sigma_contrast", 1.0)
    palette = cfg["inks"]
    base = {name: INKS[spec.get("base", name)] for name, spec in palette.items()}
    sig_mean = float(np.mean([b.surface_tension.value for b in base.values()]))
    names, inks, opac = [], [], []
    op_all = cfg.get("render", {}).get("opacity", 0.0)
    paint = cfg.get("paint") or {}
    keep = (paint.get("picture") or {}).get("sheen", 1.0)     # with a photo: how much of the pearl stays,
    dust = {n for n, v in (paint.get("particles") or {}).items()     # except in what only comes as dust
            if isinstance(v, dict) and v.get("coarse") == 1.0}
    for name, spec in palette.items():
        b = base[name]
        mu = b.viscosity.value * vscale * spec.get("viscosity_scale", 1.0)
        sig = sig_mean + contrast * (b.surface_tension.value - sig_mean) \
            + 1e-3 * spec.get("sigma_offset_mN", 0.0)
        ink = dataclasses.replace(
            b,
            viscosity=Param(mu, "Pa s", "scene",
                            f"{b.viscosity.value * 1e3:.3g} mPa s ({b.viscosity.source}) x {vscale:g}"
                            f" x {spec.get('viscosity_scale', 1.0):g}"),
            surface_tension=Param(sig, "N/m", "scene",
                                  f"palette mean + {contrast:g} x offset"
                                  f" + {spec.get('sigma_offset_mN', 0.0):g} mN/m"))
        pearl = spec.get("pearl", 0.0) * (1.0 if name in dust else keep)
        if pearl > 0:                    # pearl (mica) flakes mixed in: renderer only
            ink = dataclasses.replace(ink, flakes=Param(
                dict(size_um=GLOBAL["pearl_flake_size"].value, tilt_deg=15.0,
                     density_per_um=GLOBAL["pearl_density"].value * pearl,
                     peak_nm=spec.get("pearl_nm"),
                     reflectance=spec.get("pearl_reflectance", GLOBAL["pearl_reflectance"].value)),
                "-", "scene", f"pearl {pearl:g}"))
        op = spec.get("opacity", op_all)
        if "color" in spec:              # optics only: the flow never reads K or S
            ink, info = recolor(ink, spec["color"], op)
            if info["delta_e"] > 2.0:
                print(f"note: {name} can't show {info['color']} at its opacity; "
                      f"closest is {info['swatch']} (Delta E {info['delta_e']:.1f})")
        names.append(name)
        inks.append(ink)
        opac.append(op)
    fa = None
    if cfg.get("flow_aid_drop") or cfg.get("flow_aid", {}).get("count", 0) or cfg.get("spritz"):
        b = INKS[FLOW_AID]
        sig = 1e-3 * cfg.get("flow_aid", {}).get("sigma_mN", cfg.get("spritz", {}).get(
            "sigma_mN", b.surface_tension.value * 1e3))
        inks.append(dataclasses.replace(b, surface_tension=Param(sig, "N/m", "scene", "")))
        names.append(FLOW_AID)
        opac.append(0.0)
        fa = len(inks) - 1
    return names, inks, opac, fa


def make_stroke(spec, L, rng, aux=None):
    kind = spec.get("kind", "knife")
    if kind == "knife":
        return KnifeStroke(spec.get("direction_deg", 0.0), spec.get("travel_mm", 5.0) * MM,
                           spec.get("lane_mm", 0.5) * MM, L, rng,
                           alpha=spec.get("depth_exponent", 1.5),
                           center=None if "center_mm" not in spec else np.array(spec["center_mm"]) * MM,
                           width=None if "width_mm" not in spec else spec["width_mm"] * MM,
                           lane_contrast=spec.get("contrast", 0.6),
                           hairline_scale=spec.get("hairline_mm", 0.02) * MM,
                           hairline_contrast=spec.get("hairline_contrast", 0.0),
                           hairline_rng=aux if aux is not None else np.random.default_rng(303))
    if kind == "comb":
        return CombStroke(spec.get("direction_deg", 0.0), spec.get("travel_mm", 2.0) * MM,
                          spec.get("spacing_mm", 1.5) * MM, spec.get("sharpness_mm", 0.3) * MM, L,
                          alpha=spec.get("depth_exponent", 1.0),
                          center=None if "center_mm" not in spec else np.array(spec["center_mm"]) * MM,
                          offset=spec.get("offset_mm", 0.0) * MM,
                          width=None if "width_mm" not in spec else spec["width_mm"] * MM)
    if kind == "swirl":
        return Swirl(np.array(spec.get("center_mm", [L / MM / 2] * 2)) * MM,
                     spec.get("radius_mm", 3.0) * MM, spec.get("angle_deg", 180.0),
                     alpha=spec.get("depth_exponent", 1.0))
    if kind == "stir":             # the ground worked as it was laid: a smooth area-preserving flow
        return Stir(L, spec.get("travel_mm", 2.0) * MM, spec.get("scale_mm", 2.5) * MM,
                    np.random.default_rng([int(spec.get("seed", 1)), 410]))
    if kind == "pull":             # the knife's tip drawn along a path
        return Pull(np.array(spec["path_mm"], float) * MM, spec.get("radius_mm", 0.5) * MM,
                    carry=spec.get("carry"), alpha=spec.get("depth_exponent", 1.0),
                    lift=spec.get("lift", 0.25), tines=int(spec.get("tines", 1)),
                    spacing=None if "spacing_mm" not in spec else spec["spacing_mm"] * MM)
    raise ValueError(f"unknown stroke kind {kind!r}")


def grain_specs(rcfg, names):
    """[[render.grains]] as the renderer wants them: ink and host indices, metres."""
    out = []
    for n, g in enumerate(rcfg.get("grains", [])):
        lo, hi = g.get("size_um", [6.0, 14.0])
        out.append(dict(ink=names.index(g["ink"]), hosts={names.index(k): float(v) for k, v in g["hosts"].items()},
                        cell=g.get("cell_um", 20.0) * 1e-6, r_lo=0.5 * lo * 1e-6, r_hi=0.5 * hi * 1e-6,
                        strength=g.get("strength", 0.9), tint=g.get("tint", 1.0),
                        seed=int(g.get("seed", 7001 + n))))
    return out


def cloud_list(base, names, L, bseed):
    """[[base.clouds]] as Clouds (each on its own random stream, so adding clouds
    moves nothing else in the ground)."""
    out = []
    for n, cl in enumerate(base.get("clouds", [])):
        crng = np.random.default_rng([int(bseed), 411, int(cl.get("seed", n))])
        out.append(Clouds(L, names.index(cl["ink"]), crng, share=cl.get("share", 0.5),
                          scale=cl.get("scale_mm", 1.0) * MM, amount=cl.get("amount", 0.8),
                          soft=cl.get("soft", 1.0), mottle=cl.get("mottle", 0.5),
                          stretch=cl.get("stretch", 1.0),
                          at=[v * MM for v in cl["at_mm"]] if "at_mm" in cl else None,
                          radius=cl["radius_mm"] * MM if "radius_mm" in cl else None,
                          edge=cl["edge_mm"] * MM if "edge_mm" in cl else None))
    return out


def speckle_spec(cfg, names, seed):
    """[speckle] as apply_specks wants it (seed: an integer for this piece of ink)."""
    sp = cfg.get("speckle")
    if not sp:
        return None
    lo, hi = sp.get("size_um", [5.0, 15.0])
    return dict(ink=names.index(sp["ink"]), hosts=[names.index(n) for n in sp["hosts"]],
                density=sp.get("density", 0.2), cell=sp.get("cell_um", 60.0) * 1e-6,
                r_lo=0.5 * lo * 1e-6, r_hi=0.5 * hi * 1e-6, strength=sp.get("strength", 0.9),
                seed=int(seed))


def make_base(cfg, names, K, L, rng, seed):
    """The base film's pattern before the drips: puddles (or graded bands) and the
    knife strokes dragged through them.  Returns (pattern, strokes)."""
    base = cfg.get("base", {})
    pal = [n for n in names if n != FLOW_AID]
    wts = base.get("weights", {})
    if base.get("kind", "puddles") == "tones":     # fields of graded tone, some finely lined
        bseed = base.get("seed", seed)
        trng = np.random.default_rng([bseed, 408])
        ramp = base["ramp"]
        acc = base.get("accents", {})
        plan = []
        for f in base.get("plan", []):
            g = dict(f)
            g["w"] = f["width_mm"] * MM
            g.pop("width_mm")
            if "ink" in g:
                g["ink"] = names.index(g["ink"])
            plan.append(g)
        sp = speckle_spec(cfg, names, 1000003 * int(bseed) + 409) \
            if cfg.get("speckle", {}).get("ground", True) else None
        puddles = ToneBands(K, L, [names.index(n) for n in ramp], trng,
                            direction_deg=base.get("direction_deg", 0.0), warp_amp=base.get("warp_mm", 1.5) * MM,
                            warp_scale=base.get("warp_scale_mm", 2.5) * MM,
                            field=tuple(np.array(base.get("field_mm", [1.0, 5.0])) * MM),
                            field_step=base.get("field_step", 1.2),
                            tone_weights=[base["tone_weights"].get(n, 1.0) for n in ramp]
                            if "tone_weights" in base else None,
                            lined_share=base.get("lined_share", 0.45),
                            line=tuple(np.array(base.get("line_mm", [0.02, 0.25])) * MM),
                            line_spread=base.get("line_spread", 0.45),
                            contrast_rate=base.get("contrast_rate", 0.08),
                            accent_rate=acc.get("rate", 0.0) if acc else 0.0,
                            accent_inks=[names.index(n) for n in acc.get("inks", [])],
                            accent_weights=acc.get("weights"),
                            gradient_share=base.get("gradient_share", 0.5),
                            gradient_span=base.get("gradient_span", 1.5),
                            calm_lines=base.get("calm_lines", 0.4),
                            line_sharp=base.get("line_sharp", 0.35),
                            line_soft=tuple(base.get("line_soft", [0.05, 0.4])),
                            field_soft=tuple(np.array(base.get("field_soft_mm", [0.1, 0.8])) * MM),
                            snap=base.get("snap", 0.3), line_corr=base.get("line_corr", 0.8),
                            line_jitter=base.get("line_jitter", 0.15), width_corr=base.get("width_corr", 0.6),
                            plan=plan,
                            plan_start=base.get("plan_start_mm", 0.0) * MM, speckle=sp,
                            clouds=cloud_list(base, names, L, bseed))
    elif base.get("kind", "puddles") == "bands":   # inks laid in bands, joins partly blended
        bseed = base.get("seed", seed)             # another layout of the bands, same drips
        brng = np.random.default_rng([bseed, 404])  # (own streams: the drips' draws don't move)
        accents = None
        acc = base.get("accents")
        if acc:
            arng = np.random.default_rng([bseed, 405])
            na = acc.get("puddles", 40)
            aseeds = arng.uniform(0.0, L, size=(na, 2))
            ainks = acc["inks"]
            aw = np.array(acc.get("weights", [1.0] * len(ainks)), float)
            aw /= aw.sum()
            share = acc.get("share", 0.15)
            aids = []
            for _ in range(na):
                pick = names.index(ainks[int(arng.choice(len(ainks), p=aw))])
                aids.append(pick if arng.uniform() < share else -1)
            accents = Puddles(K, L, aseeds, aids, softness=acc.get("softness_mm", 0.12) * MM, rng=arng,
                              warp_amp=acc.get("warp_mm", 1.0) * MM,
                              warp_scale=acc.get("warp_scale_mm", 1.5) * MM)
        puddles = GradedBands(K, L, [names.index(n) for n in base.get("order", pal)],
                              base.get("band_mm", 2.5) * MM, {names.index(n): v for n, v in wts.items()},
                              tuple(np.array(base.get("blend_mm", [0.2, 1.0])) * MM),
                              base.get("sharp_share", 0.3), base.get("direction_deg", 0.0),
                              base.get("warp_mm", 2.0) * MM, base.get("warp_scale_mm", 2.5) * MM, brng,
                              persist=base.get("persist", 0.7), jitter=base.get("band_jitter", 0.5),
                              accents=accents, fine_share=base.get("fine_share", 0.0),
                              stretch=base.get("stretch_mm", 1.0) * MM,
                              fine_band=tuple(np.array(base.get("fine_band_mm", [0.03, 0.2])) * MM),
                              fine_persist=base.get("fine_persist", 0.3), fine_sharp=base.get("fine_sharp", 0.7),
                              blend_rel=tuple(base["blend_rel"]) if "blend_rel" in base else None,
                              srng=np.random.default_rng([bseed, 407]))
    else:
        p = np.array([wts.get(n, 1.0) for n in pal], float)
        p /= p.sum()
        npud = base.get("puddles", 18)
        seeds = rng.uniform(0.0, L, size=(npud, 2))
        ids = rng.choice(len(pal), size=npud, p=p)
        puddles = Puddles(K, L, seeds, [names.index(pal[i]) for i in ids],
                          softness=base.get("softness_mm", 0.45) * MM, rng=rng,
                          warp_amp=base.get("warp_mm", 1.0) * MM, warp_scale=base.get("warp_scale_mm", 1.5) * MM)
    strokes = [make_stroke(s, L, rng, aux=np.random.default_rng([seed, 303, k]))
               for k, s in enumerate(cfg.get("stroke", []))]
    return puddles, strokes


def flow_inks(cfg, names, inks, fa):
    """The inks the flow carries.  A painted piece's flow carries one, whatever its colours
    (they are in the material maps), and the flow aid if there is any."""
    if not cfg.get("paint"):
        return names, inks, fa
    lib = [INKS[n] for n in ("carbon_black", "titanium_white", "phthalo_blue", "quin_magenta", "hansa_yellow")]
    one = one_ink(lib, cfg.get("physics", {}).get("viscosity_scale", 1.0))
    return (["paint"], [one], None) if fa is None else (["paint", FLOW_AID], [one, inks[fa]], 1)


def tilting(spec):
    """[tilt] or several [[tilt]]: the canvas tipped by angle_deg from start_s to end_s, its
    low side toward_deg (0: right, 90: down the picture), going up and back within ramp_s.
    Returns t -> (angle, downhill direction), radians."""
    tips = []
    for s in spec if isinstance(spec, list) else [spec]:
        a, b = np.deg2rad(s["angle_deg"]), np.deg2rad(s.get("toward_deg", 90.0))
        tips.append((np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), s.get("start_s", 0.0),
                     s.get("end_s", 1e9), max(s.get("ramp_s", GLOBAL["tilt_ramp"].value), 1e-3)))

    def at(t):
        x = y = 0.0
        for px, py, t0, t1, r in tips:
            u = min(max((t - t0) / r, 0.0), 1.0) * min(max((t1 + r - t) / r, 0.0), 1.0)
            u = u * u * (3.0 - 2.0 * u)
            x, y = x + u * px, y + u * py
        return float(np.arcsin(min(np.hypot(x, y), 0.99))), float(np.arctan2(y, x))
    return at


def pigment_light(inks, opac):
    """Lightness (0 to 1) of each ink on white card."""
    return [float(srgb_to_lab(ink_swatch(i, o))[0]) / 100 for i, o in zip(inks, opac)]


_PICTURES = {}


def picture_on(cfg, where):
    """The photo that [paint.picture] lays out in paint on the "palette" or the "ground", or None."""
    paint = cfg.get("paint", {})
    if not paint.get("picture") or where not in paint["picture"].get("on", ["palette", "ground"]):
        return None
    spec, rc = {**paint.get("picture_mix", {}), **paint["picture"]}, cfg.get("render", {})
    lit = dict(exposure=0.9 * rc.get("exposure", 1.0), black_point=rc.get("black_point", 0.0))    # (slopes get less light)
    key = json.dumps([spec, cfg["inks"], paint["particles"], rc.get("opacity", 0.0), lit], sort_keys=True)
    if key not in _PICTURES:
        names, inks, opac, _ = make_inks(cfg)
        p = _PICTURES[key] = Picture(spec, names, inks, opac, paint["particles"], **lit)
        print(f"the picture is mixed from {len(p.used)} pigments, typically {p.miss:.1f} Delta E off", flush=True)
    return _PICTURES[key]


def own_paint(cfg, d):
    """What the drip's own `paint` table says that holds in the set in use.  In another set than
    the scene was written for, what it says about paints by name can't, unless --set named
    them for this one; the rest does (tone, dabs, blend ...)."""
    own = dict(d.get("paint", {}))
    named = own.pop("named_in", {})
    return {k: v for k, v in own.items()
            if k not in NAMED or named.get(k, cfg["paint"]["written_for"]) == cfg["paint"]["set"]}


def painted_blob(b, cfg, d, names, recipes, light, label):
    """A formed blob (it keeps places on the palette) in the colours of the scene's paint set,
    as changed by the drip's own `paint` table; `label`: which blob it is on the canvas."""
    own = own_paint(cfg, d)
    first = cfg["paint"]["palette"]
    if "dabs" in own and "accent_dabs" not in own and first.get("accent_dabs"):     # the accents' in proportion
        own["accent_dabs"] = max(round(first["accent_dabs"] * own["dabs"] / first.get("dabs", 28)), 1)
    spec = toned(merged(first, own), names, recipes, light)
    pic = picture_on(cfg, "palette")
    return paint_blob(b, spec, names, recipes, 100 * int(spec.get("seed", 1)) + label,
                      dabs=PictureDabs(pic, b.lim, b.size, spec.get("picture_mm"), spec.get("picture_at_mm"))
                      if pic else None)


def repaint(patterns, info, cfg, own, run, L):
    """The patterns of a finished run in the colours of the paint set in cfg: the same flow,
    other paints.  `own`: the run's scene as it ran.  Blobs from before round 13 keep inks,
    not places on the palette: they are formed again, checked, and kept in <run>/places.pkl."""
    names, inks, opac, _ = make_inks(cfg)
    pn, recipes = recipe_table(cfg["paint"]["paints"], names)
    light = pigment_light(inks, opac)
    seed = cfg.get("canvas", {}).get("seed", 1)
    ground, _ = make_base(cfg, pn, len(pn), L, np.random.default_rng(seed), seed)
    pic = picture_on(cfg, "ground")
    out = {0: BasePattern(PictureGround(pic, L) if pic else paint_ground(ground, cfg["base"], pn, recipes, L, seed),
                          patterns[0].strokes)}
    path, places, new = os.path.join(run, "places.pkl"), {}, False
    if os.path.exists(path):
        with open(path, "rb") as fh:
            places = pickle.load(fh)
    pals, left = {}, list(own.get("drip", []))
    for lab in sorted(k for k in patterns if k > 0):     # (numbered as they landed)
        b, at = patterns[lab], info[lab]
        if not hasattr(b, "idx"):
            raise SystemExit("only pieces whose blobs were formed on a palette (rounds 10 on) can be painted again")
        d = min((d for d in left if d.get("pattern") == b.kind),    # its entry: there, and the first not taken
                key=lambda d: (round((abs(d["at_mm"][0] * MM - at["x0"]) + abs(d["at_mm"][1] * MM - at["y0"])) / 1e-5),
                               d.get("t", 0.0)))
        left.remove(d)
        if b.idx.dtype != np.uint32:
            if lab not in places:
                places[lab], new = places_again(b, d, own, at, pals, run), True
            b = places[lab]
        now = cfg["drip"][own["drip"].index(d)]              # (its paint as --set may have changed it)
        out[lab] = painted_blob(b, cfg, dict(d, paint=now.get("paint", {})), pn, recipes, light, lab)
    if new:
        paints = {lab: b.paint for lab, b in places.items()}
        for b in places.values():                # (kept without colours)
            b.paint = None
        with open(path + ".tmp", "wb") as fh:
            pickle.dump(places, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(path + ".tmp", path)
        for lab, b in places.items():
            b.paint = paints[lab]
    return out


def places_again(old, d, cfg, at, pals, run):
    """A blob of an older run formed once more, exactly as then, but keeping each spot's place
    on the palette instead of its ink."""
    names, inks, opac, _ = make_inks(cfg)
    pal = palette_spec(cfg, d, names)
    key = json.dumps(pal, sort_keys=True)
    seq, w = [names.index(n) for n in pal["inks"]], np.array(pal["weights"], float) / np.sum(pal["weights"])
    if key not in pals:
        pals[key] = make_palette(pal, seq, pal["weights"], cache=os.path.join(os.path.dirname(run) or ".", "_palettes"))
    P = pals[key]
    P.source = True
    b = form_blob(len(inks), dict(d, palette=pal), P, at["R"] / at["D"],
                  float(sum(wi * inks[k].density.value for wi, k in zip(w, seq))),
                  cfg.get("drips", {}).get("height_mm", GLOBAL["drip_height"].value / MM) * MM,
                  contrast=pigment_light(inks, opac),
                  names={n: i for i, n in enumerate(names)},
                  res=cfg.get("canvas", {}).get("blob_um", GLOBAL["blob_grid"].value / 1e-6) * 1e-6)
    P.source = False
    same = float(np.mean(P.ink_at(b.skin[::7, ::7]) == old.skin[::7, ::7])) if b.skin.shape == old.skin.shape else 0.0
    print(f"formed a {b.kind} again, keeping places: the same ink at {100 * same:.2f}% of its skin", flush=True)
    if same < 0.99:
        raise SystemExit("that isn't the blob this run used (made with other code or settings?)")
    b.lim, b.size = P.lim, P.size
    return b


def plan_drips(cfg):
    """The drips a scene will land (time, place, size, inks), without running it: the
    same random draws as main(), for scenes whose drips don't depend on the grid
    (`same_drips_any_grid`, on for kind = "bands")."""
    canvas = cfg.get("canvas", {})
    seed = canvas.get("seed", 1)
    rng = np.random.default_rng(seed)
    L = canvas.get("size_mm", 20.0) * MM
    names, inks, _, fa = make_inks(cfg)
    pn = recipe_table(cfg["paint"]["paints"], names)[0] if cfg.get("paint") else names
    make_base(cfg, pn, len(pn), L, rng, seed)
    names, inks, _ = flow_inks(cfg, names, inks, fa)
    return drip_events(cfg, names, rng, L, inks)


def drip_numbers(e, inks):
    """Ohnesorge number mu / sqrt(rho sigma R), Bond number rho g R^2 / sigma and
    capillary time sqrt(rho R^3 / sigma) of a drip, from its inks' mix."""
    w = np.array(e["widths"], float) / np.sum(e["widths"])
    mu = float(np.exp(sum(wi * np.log(inks[k].viscosity.value) for wi, k in zip(w, e["seq"]))))
    rho = float(sum(wi * inks[k].density.value for wi, k in zip(w, e["seq"])))
    sig = float(sum(wi * inks[k].surface_tension.value for wi, k in zip(w, e["seq"])))
    R = 0.5 * e["D"]
    return mu / np.sqrt(rho * sig * R), rho * 9.81 * R ** 2 / sig, np.sqrt(rho * R ** 3 / sig)


def ohnesorge(e, inks):
    return drip_numbers(e, inks)[0]


def palette_spec(cfg, d, names):
    """The paint a formed blob is made from (round 10): the scene's [palette], changed by
    the drip's own `palette` table, if it has one."""
    pal = {**cfg.get("palette", {}), **d.get("palette", {})}
    if cfg.get("paint"):               # painted: only how the knife stirred it (the paint set has the colours)
        return dict({k: pal[k] for k in ("size_mm", "dabs", "strokes", "seed", "blade_mm", "depth_mm") if k in pal},
                    inks=[names[0]], weights=[1.0])
    pal["inks"] = list(pal.get("inks") or [m for m in names if m != FLOW_AID])
    if len(pal.get("weights") or []) != len(pal["inks"]):
        if pal.get("weights"):
            raise SystemExit("[palette] weights: one number per ink")
        pal["weights"] = [1.0] * len(pal["inks"])
    return pal


def drip_events(cfg, names, rng, L, inks=None):
    """Explicit [[drip]] tables plus random ones from [drips]."""
    idx = {n: i for i, n in enumerate(names)}
    ev = []
    if cfg.get("paint") and (cfg.get("drips", {}).get("count", 0) > 0
                             or any(d.get("pattern") not in METHODS for d in cfg.get("drip", []))):
        raise SystemExit("a painted scene's drips are [[drip]] tables with one of the patterns "
                         + ", ".join(METHODS))
    for d in cfg.get("drip", []):
        if d.get("pattern") in METHODS:            # its paint is what is on the palette
            pal = palette_spec(cfg, d, names)
            d = dict(d, palette=pal, stripes=pal["inks"], widths=pal["weights"])
        seq = [idx[n] for n in d["stripes"]]
        ev.append(dict(t=d.get("t", 0.0), x=d["at_mm"][0] * MM, y=d["at_mm"][1] * MM,
                       D=d.get("diameter_mm", 2.0) * MM, seq=seq,
                       widths=d.get("widths", [1.0] * len(seq)), angle=d.get("angle_deg", 0.0),
                       swirl=d.get("swirl", 1.2), kind="drip",
                       U=d.get("slide_speed_m_s", 0.0), dir=d.get("slide_direction_deg", 0.0)))
        if d.get("pattern") in METHODS:            # formed by a small simulation of its own
            ev[-1].update(pattern=d["pattern"], form=d, D=(6 * blob_volume(d) / np.pi) ** (1 / 3))
        if d.get("pattern") == "fan":
            ev[-1].update(pattern="fan", apex=d.get("apex", 0.3), apex_deg=d.get("apex_deg", 0.0),
                          twist=d.get("twist", 0.5), repeats=d.get("repeats", 2), phase=d.get("phase", 0.0),
                          fan_seed=d.get("fan_seed", len(ev)), streaks=d.get("streaks", 0.0),
                          blend=d.get("blend", 0.0), blend_width=d.get("blend_width", [0.15, 0.45]))
            if d.get("layout") == "load":          # broad sectors and streaky zones, nothing repeated
                ev[-1]["load"] = dict(broad_inks=[idx[n] for n in d["broad"]] if "broad" in d else None,
                                      broad=tuple(d.get("broad_count", [2, 3])),
                                      broad_share=d.get("broad_share", [0.45, 0.75]),
                                      thin=tuple(d.get("thin", [8, 20])), thin_sigma=d.get("thin_sigma", 0.9),
                                      streaks=d.get("streaks", 0.6), fade=d.get("fade", 0.0),
                                      broad_widths=d.get("broad_widths"), zone_widths=d.get("zone_widths"),
                                      fade_only=[idx[n] for n in d["fade_only"]] if "fade_only" in d else None,
                                      fade_inks=[idx[n] for n in d["fade_inks"]] if "fade_inks" in d else None)
    r = cfg.get("drips")
    if r and r.get("count", 0) > 0:
        n = r["count"]
        t0, t1 = r.get("times_s", [0.0, 1.0])
        times = np.sort(rng.uniform(t0, t1, n))
        times[0] = t0
        reg = np.array(r.get("region_mm", [0.2 * L / MM, 0.8 * L / MM, 0.2 * L / MM, 0.8 * L / MM])) * MM
        heading = None                             # direction of travel along a path, degrees
        if "path_mm" in r:                         # drips falling off a moving knife
            P = np.array(r["path_mm"], float) * MM
            seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
            sc = np.concatenate([[0], np.cumsum(seg)]) / seg.sum()
            u = (times - t0) / max(t1 - t0, 1e-9)
            xy = np.stack([np.interp(u, sc, P[:, 0]), np.interp(u, sc, P[:, 1])], 1)
            xy += rng.normal(0, r.get("jitter_mm", 0.6) * MM, xy.shape)
            si = np.clip(np.searchsorted(sc, u, side="right") - 1, 0, len(seg) - 1)
            dP = np.diff(P, axis=0)[si]
            heading = np.degrees(np.arctan2(dP[:, 1], dP[:, 0]))
        else:
            xy = np.stack([rng.uniform(reg[0], reg[1], n), rng.uniform(reg[2], reg[3], n)], 1)
        pool = [idx[s] for s in r.get("inks", [m for m in names if m != FLOW_AID])]
        w = r.get("ink_weights")
        p = None if w is None else np.array(w, float) / np.sum(w)
        smin, smax = r.get("stripes", [2, 4])
        dmin, dmax = r.get("diameter_mm", [1.2, 2.2])
        tmin, tmax = r.get("train", [1, 1])
        umin, umax = r.get("slide_speed_m_s", [0.0, 0.0])
        fan = r.get("pattern", "stripes") == "fan"
        # fan parameters come from their own stream, so a scene keeps its drips (where, when,
        # how big, which inks) whether its drops are striped or fanned
        frng = np.random.default_rng([cfg.get("canvas", {}).get("seed", 1), 101])

        def fan_keys(e):
            if fan:
                amin, amax = r.get("apex_offset", [0.0, 0.6])
                rmin, rmax = r.get("fan_repeats", [1, 3])
                e.update(pattern="fan", apex=float(frng.uniform(amin, amax)),
                         apex_deg=float(frng.uniform(0, 360)),
                         twist=float(frng.normal(0, r.get("fan_twist", 0.6))),
                         repeats=int(frng.integers(rmin, rmax + 1)), phase=float(frng.uniform(0, 2 * np.pi)),
                         fan_seed=int(frng.integers(2 ** 31)), streaks=r.get("fan_streaks", 0.0),
                         blend=r.get("fan_blend", 0.0), blend_width=r.get("fan_blend_width", [0.15, 0.45]))
                if r.get("fan_layout") == "load":  # broad sectors and streaky zones, nothing repeated
                    e["load"] = dict(broad=tuple(r.get("load_broad", [2, 3])),
                                     broad_share=tuple(r.get("load_broad_share", [0.45, 0.75])),
                                     thin=tuple(r.get("load_thin", [8, 20])),
                                     thin_sigma=r.get("load_thin_sigma", 0.9),
                                     streaks=r.get("fan_streaks", 0.6), fade=r.get("load_fade", 0.0))
            return e
        for k in range(n):
            ns = int(rng.integers(smin, smax + 1))
            seq = []
            while len(seq) < ns:
                c = int(rng.choice(pool, p=p))
                if not seq or c != seq[-1]:
                    seq.append(c)
            first = dict(t=float(times[k]), x=float(xy[k, 0]), y=float(xy[k, 1]),
                         D=float(rng.uniform(dmin, dmax)) * MM, seq=seq,
                         widths=list(rng.uniform(0.3, 1.0, ns)), angle=float(rng.uniform(0, 180)),
                         swirl=float(rng.normal(0, r.get("swirl", 1.3))), kind="drip", U=0.0, dir=0.0)
            ev.append(fan_keys(first))
            if "slide_speed_m_s" in r:             # sideways speed as it leaves the knife
                first["U"] = float(rng.uniform(umin, umax))
                d0 = r.get("slide_direction_deg")
                first["dir"] = float(rng.uniform(0, 360) if d0 is None and heading is None
                                     else (heading[k] if d0 is None else d0) + rng.normal(0, 15))
            if "train" in r:                       # more drips from the same spot, each smaller
                for j in range(int(rng.integers(tmin, tmax + 1)) - 1):
                    prev = ev[-1]
                    ev.append(dict(prev, t=prev["t"] + float(rng.uniform(*r.get("train_gap_s", [0.1, 0.6]))),
                                   x=first["x"] + float(rng.normal(0, r.get("train_scatter_mm", 0.25) * MM)),
                                   y=first["y"] + float(rng.normal(0, r.get("train_scatter_mm", 0.25) * MM)),
                                   D=prev["D"] * float(rng.uniform(*r.get("train_shrink", [0.6, 0.85]))),
                                   widths=list(np.array(first["widths"]) * rng.uniform(0.8, 1.25, ns)),
                                   angle=first["angle"] + float(rng.normal(0, 25)),
                                   U=first["U"] * float(rng.uniform(0.8, 1.2)),
                                   dir=first["dir"] + float(rng.normal(0, 10)), train=j + 1))
                    fan_keys(ev[-1])
        cas = r.get("cascade")
        if cas and inks is not None:               # partial coalescence: daughters, each smaller
            crng = np.random.default_rng([cfg.get("canvas", {}).get("seed", 1), 202])
            oh_max = cas.get("oh_max", GLOBAL["coalescence_oh_max"].value)
            bo_max = cas.get("bo_max", GLOBAL["coalescence_bo_max"].value)
            ratio = cas.get("ratio", GLOBAL["coalescence_ratio"].value)
            delay = cas.get("delay", GLOBAL["coalescence_delay"].value)
            scat = cas.get("scatter", GLOBAL["coalescence_scatter"].value)
            spd = cas.get("speed_m_s", GLOBAL["coalescence_speed"].value)
            depth = cfg.get("physics", {}).get("film_mm", GLOBAL["base_film_thickness"].value / MM) * MM
            dmin = cas.get("depth_min", GLOBAL["coalescence_depth_min"].value)
            force = cas.get("force", False)        # an effect: cascade whatever the wet layer's depth
            out = []
            for e in ev:
                out.append(e)
                p, gen = e, 0
                while gen < cas.get("max", 4):
                    oh, bo, tau = drip_numbers(p, inks)
                    if oh >= oh_max * max(0.0, 1.0 - bo / bo_max):     # gravity lowers the threshold
                        break
                    if depth < dmin * p["D"] and not force:            # too shallow: merges completely
                        break
                    d = dict(p, t=p["t"] + float(crng.uniform(*delay)) * tau,
                             x=p["x"] + float(crng.normal(0, scat * p["D"])),
                             y=p["y"] + float(crng.normal(0, scat * p["D"])),
                             D=p["D"] * float(crng.uniform(*ratio)), U=0.5 * p.get("U", 0.0), V=spd,
                             cascade=gen + 1)
                    d.pop("D_dep", None)
                    p["D_dep"] = float((p["D"] ** 3 - d["D"] ** 3) ** (1 / 3))   # what stays behind
                    fan_keys(d)
                    out.append(d)
                    p, gen = d, gen + 1
            ev = out
    return ev


def flow_aid_events(cfg, fa, rng, L):
    ev = []
    for d in cfg.get("flow_aid_drop", []):
        ev.append(dict(t=d.get("t", 1.0), x=d["at_mm"][0] * MM, y=d["at_mm"][1] * MM,
                       D=d.get("diameter_mm", 1.0) * MM, kind="flow_aid"))
    r = cfg.get("flow_aid", {})
    if r.get("count", 0) > 0 and r.get("bursts", 0) > 0:     # sprayed: bursts of small drops
        n, nb = r["count"], r["bursts"]
        t0, t1 = r.get("times_s", [1.0, 2.0])
        reg = np.array(r.get("region_mm", [0.0, L / MM, 0.0, L / MM])) * MM
        dmin, dmax = r.get("diameter_mm", [0.15, 0.7])
        tb = np.sort(rng.uniform(t0, t1, nb))
        spd = r.get("speed_m_s", GLOBAL["spray_impact_speed"].value)
        for k in range(n):
            ev.append(dict(t=float(tb[k % nb] + rng.uniform(0.0, r.get("burst_s", 0.05))),
                           x=float(rng.uniform(reg[0], reg[1])), y=float(rng.uniform(reg[2], reg[3])),
                           D=float(np.exp(rng.uniform(np.log(dmin), np.log(dmax)))) * MM,
                           kind="flow_aid", V=spd, burst=k % nb))
    elif r.get("count", 0) > 0:
        n = r["count"]
        t0, t1 = r.get("times_s", [1.0, 2.0])
        reg = np.array(r.get("region_mm", [0.2 * L / MM, 0.8 * L / MM, 0.2 * L / MM, 0.8 * L / MM])) * MM
        dmin, dmax = r.get("diameter_mm", [0.6, 1.2])
        for k in range(n):
            ev.append(dict(t=float(rng.uniform(t0, t1)), x=float(rng.uniform(reg[0], reg[1])),
                           y=float(rng.uniform(reg[2], reg[3])),
                           D=float(rng.uniform(dmin, dmax)) * MM, kind="flow_aid"))
    return ev


SPRITZ = dict(count=45, burst_s=0.0, diameter_mm=[0.04, 0.12], settle_s=5.5)


def view_size(canvas, default=15.0):
    """Width and height of the picture, mm: [canvas] view_mm is one number (a square) or [width, height]."""
    v = canvas.get("view_mm", default)
    return tuple(float(x) for x in v) if isinstance(v, (list, tuple)) else (float(v), float(v))


def view_box(canvas, L, size=None):
    """The part of the canvas a picture shows, (x0, x1, y0, y1) in m: view_size about the middle,
    moved by view_offset_mm.  size: a square of this many mm in the middle instead."""
    w, h = (x * MM for x in (view_size(canvas) if size is None else (size, size)))
    ox, oy = (float(x) * MM for x in (canvas.get("view_offset_mm", [0.0, 0.0]) if size is None else (0.0, 0.0)))
    return (L - w) / 2 + ox, (L - w) / 2 + ox + w, (L - h) / 2 + oy, (L - h) / 2 + oy + h


def spritz_events(cfg, fa, seed, L, view):
    """[spritz]: one late burst of fine flow-aid drops at t_s.  It draws from its own
    random stream, so adding it to a finished piece (resumed from one of its states)
    changes nothing that happened before t_s."""
    r = cfg.get("spritz")
    if not r or fa is None:
        return []
    t0 = float(r["t_s"])
    rng = np.random.default_rng([int(seed), 5, int(round(t0 * 1000))])
    reg = np.array(r["region_mm"]) * MM if "region_mm" in r else np.array(view)
    dmin, dmax = r.get("diameter_mm", SPRITZ["diameter_mm"])
    spd = r.get("speed_m_s", GLOBAL["spray_impact_speed"].value)
    ev = []
    for k in range(int(r.get("count", SPRITZ["count"]))):
        ev.append(dict(t=t0 + float(rng.uniform(0.0, r.get("burst_s", SPRITZ["burst_s"]))),
                       x=float(rng.uniform(reg[0], reg[1])), y=float(rng.uniform(reg[2], reg[3])),
                       D=float(np.exp(rng.uniform(np.log(dmin), np.log(dmax)))) * MM,
                       kind="flow_aid", V=spd, burst=0, spritz=True))
    return ev


BEADS = dict(count=12, burst_s=0.0, diameter_mm=[0.12, 0.4], ink_count=0, ink_diameter_mm=[0.3, 0.8],
             ink_stripes=[2, 4])


def bead_events(cfg, names, seed, view):
    """[beads]: a late burst of clear drops (water) at t_s, and ink_count small
    striped drips (satellites from the knife).  Where the ink has skinned over they
    stay as beads; where it is still wet the water mixes in and the drips land as
    small fans.  Own random stream, like [spritz]."""
    ev = [dict(t=float(b["t"]), x=b["at_mm"][0] * MM, y=b["at_mm"][1] * MM, D=b["diameter_mm"] * MM,
               kind="water") for b in cfg.get("bead", [])]      # [[bead]]: clear drops placed by hand
    r = cfg.get("beads")
    if not r:
        return ev
    t0 = float(r["t_s"])
    rng = np.random.default_rng([int(seed), 7, int(round(t0 * 1000))])
    reg = np.array(r["region_mm"]) * MM if "region_mm" in r else np.array(view)
    get = lambda k: r.get(k, BEADS[k])
    dmin, dmax = get("diameter_mm")
    for k in range(int(get("count"))):
        ev.append(dict(t=t0 + float(rng.uniform(0.0, get("burst_s"))),
                       x=float(rng.uniform(reg[0], reg[1])), y=float(rng.uniform(reg[2], reg[3])),
                       D=float(np.exp(rng.uniform(np.log(dmin), np.log(dmax)))) * MM, kind="water"))
    pool = [i for i, n in enumerate(names) if n != FLOW_AID]
    w = cfg.get("drips", {}).get("ink_weights")
    p = None if w is None or len(w) != len(pool) else np.array(w, float) / np.sum(w)
    dmin, dmax = get("ink_diameter_mm")
    smin, smax = get("ink_stripes")
    for k in range(int(get("ink_count"))):
        ns = int(rng.integers(smin, smax + 1))
        seq = [int(pool[i]) for i in rng.choice(len(pool), size=ns, replace=ns > len(pool), p=p)]
        ev.append(dict(t=t0 + float(rng.uniform(0.0, get("burst_s"))),
                       x=float(rng.uniform(reg[0], reg[1])), y=float(rng.uniform(reg[2], reg[3])),
                       D=float(rng.uniform(dmin, dmax)) * MM, seq=seq,
                       widths=[float(v) for v in rng.uniform(0.5, 1.5, ns)], angle=float(rng.uniform(0, 360)),
                       swirl=0.6, kind="drip", U=0.0, dir=0.0, pattern="fan",
                       apex=float(rng.uniform(0.0, 0.4)), apex_deg=float(rng.uniform(0, 360)),
                       twist=float(rng.uniform(-0.6, 0.6)), repeats=int(rng.integers(1, 3)), phase=0.0,
                       fan_seed=[int(seed), 8, k], streaks=cfg.get("drips", {}).get("fan_streaks", 0.0)))
    return ev


def drip_mix(e):
    """A drip's inks and their shares (for its viscosity, density and surface
    tension): its stripes, plus the broad sectors of a knife-load fan."""
    w = np.array(e["widths"], float) / np.sum(e["widths"])
    seq = list(e["seq"])
    ld = e.get("load")
    if ld and ld.get("broad_inks"):
        bs = ld.get("broad_share", 0.6)
        bs = float(np.mean(bs)) if np.ndim(bs) else float(bs)
        nb = len(ld["broad_inks"])
        w = np.concatenate([np.full(nb, bs / nb), (1.0 - bs) * w])
        seq = list(ld["broad_inks"]) + seq
    return seq, w


def mean_comp(comp, a):
    """Mean ink fractions of a drop pattern over a disc of radius a."""
    r = a * np.sqrt((np.arange(16) + 0.5) / 16)
    th = 2 * np.pi * (np.arange(32) + 0.5) / 32
    X, Y = (r[:, None] * np.cos(th)).ravel(), (r[:, None] * np.sin(th)).ravel()
    return comp(X, Y, np.full(X.shape, 0.5)).mean(axis=1)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--out", default="")
    ap.add_argument("--paint", default="", metavar="SET",
                    help="paint the scene with a paint set (scenes/paints/*.toml) in place of its own inks")
    ap.add_argument("--cells", type=int, default=0, help="override canvas.cells")
    ap.add_argument("--upsample", type=int, default=0, help="override render.upsample")
    ap.add_argument("--end", type=float, default=0.0, help="override output.end_s")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override any setting, e.g. physics.sigma_contrast=3")
    ap.add_argument("--no-prints", action="store_true", help="save states and previews only")
    ap.add_argument("--form", action="store_true",
                    help="only form the scene's blobs, keep them in _blobs beside <out>, and stop: the run "
                         "after it reads them back, and needs less memory")
    ap.add_argument("--checkpoint-min", type=float, default=0.0,
                    help="every this many minutes, save the full state to <out>/checkpoint.npz (0 = off)")
    ap.add_argument("--resume", default="",
                    help="continue an interrupted run from its checkpoint.npz or a state_t*.npz "
                         "(use the same scene, settings and --out)")
    ap.add_argument("--spritz", type=float, default=None, metavar="T",
                    help="spray fine flow aid at T s (see [spritz] in scenes/README.md); with --resume "
                         "from a state saved at or before T, the piece is kept up to then")
    ap.add_argument("--beads", type=float, default=None, metavar="T",
                    help="late clear drops at T s that bead up where the ink has skinned over "
                         "(see [beads] in scenes/README.md); works with --resume like --spritz")
    args = ap.parse_args()

    with open(args.scene, "rb") as fh:
        cfg = tomllib.load(fh)
    if not args.paint and cfg.get("paint", {}).get("set"):       # [paint] set = "paints/moss.toml"
        args.paint = os.path.join(os.path.dirname(args.scene), cfg["paint"]["set"])
    if cfg.get("paint", {}).get("picture"):                      # [paint.picture] file = "sunset.jpg"
        cfg["paint"]["picture"]["file"] = os.path.abspath(os.path.join(
            os.path.dirname(args.scene), os.path.expanduser(cfg["paint"]["picture"]["file"])))
    if args.paint:
        use_set(cfg, load_set(args.paint), args.paint)
    for kv in args.set:
        k, v = kv.split("=", 1)
        set_path(cfg, k.strip(), v.strip())
    if args.form:                      # the blobs don't depend on the flow's grid
        args.cells = 32
    if args.cells:
        cfg.setdefault("canvas", {})["cells"] = args.cells
    if args.upsample:
        cfg.setdefault("render", {})["upsample"] = args.upsample
    if args.end:
        cfg.setdefault("output", {})["end_s"] = args.end
    if args.spritz is not None:
        cfg.setdefault("spritz", {})["t_s"] = args.spritz
    if cfg.get("spritz"):              # leave the spray time to settle, unless told otherwise
        oc = cfg.setdefault("output", {})
        settle = cfg["spritz"].get("settle_s", SPRITZ["settle_s"])
        if not args.end and oc.get("end_s", 10.0) < cfg["spritz"]["t_s"] + settle:
            oc["end_s"] = round(cfg["spritz"]["t_s"] + settle, 6)
        oc["stills_s"] = sorted(set(oc.get("stills_s", []) + [oc.get("end_s", 10.0)]))
    if args.beads is not None:
        cfg.setdefault("beads", {})["t_s"] = args.beads
    materials_set = override(cfg.get("materials"))     # [materials]: per-piece parameter changes
    if cfg.get("beads"):               # they land, and the moment after is kept
        oc = cfg.setdefault("output", {})
        if not args.end and oc.get("end_s", 10.0) < cfg["beads"]["t_s"] + 0.05:
            oc["end_s"] = round(cfg["beads"]["t_s"] + 0.05, 6)
        oc["stills_s"] = sorted(set(oc.get("stills_s", []) + [oc.get("end_s", 10.0)]))
    name = os.path.splitext(os.path.basename(args.scene))[0]
    out = args.out or os.path.join("out", name)
    os.makedirs(out if not args.form else os.path.dirname(out) or ".", exist_ok=True)
    with open(os.devnull if args.form else os.path.join(out, "scene.toml"), "w") as fh:
        fh.write(open(args.scene).read())
        if args.set or args.cells or args.upsample or args.end or args.spritz is not None \
                or args.beads is not None:
            fh.write("\n# command-line overrides: " + " ".join(
                args.set + [f"cells={args.cells}"] * bool(args.cells)
                + [f"upsample={args.upsample}"] * bool(args.upsample)
                + [f"end_s={args.end}"] * bool(args.end)
                + [f"spritz={args.spritz}"] * (args.spritz is not None)
                + [f"beads={args.beads}"] * (args.beads is not None)) + "\n")
    with open(os.devnull if args.form else os.path.join(out, "scene.json"), "w") as fh:
        json.dump(cfg, fh, indent=1)

    canvas = cfg.get("canvas", {})
    phys = cfg.get("physics", {})
    dry = cfg.get("drying", {})
    base = cfg.get("base", {})
    rcfg = cfg.get("render", {})
    ocfg = cfg.get("output", {})
    seed = canvas.get("seed", 1)
    rng = np.random.default_rng(seed)
    L = canvas.get("size_mm", 20.0) * MM
    N = canvas.get("cells", 256)
    view = view_box(canvas, L)

    names, inks, opac, fa = make_inks(cfg)
    painted, pigments, shown = cfg.get("paint"), names, inks     # (what the renderer draws with)
    if painted:
        if not canvas.get("fine_lines", False):
            raise SystemExit("a painted scene needs [canvas] fine_lines = true")
        pn, recipes = recipe_table(painted["paints"], pigments)
        light_of = pigment_light(inks, opac)
    names, inks, fa = flow_inks(cfg, names, inks, fa)
    bases = [cfg["inks"].get(n, {}).get("base", n) if n != FLOW_AID else FLOW_AID for n in names]
    K = len(inks)
    sim = ThinFilmSim(inks, N=N, L=L, Lz=GLOBAL["layers"].value,
                      marangoni_cap=phys.get("marangoni_cap", GLOBAL["marangoni_speed_cap"].value),
                      A_dis=GLOBAL["disjoining_A"].value, rt_filter=GLOBAL["rt_filter"].value,
                      dt_max=phys.get("dt_max", 0.02))
    if "cfl" in phys:      # target Courant number of the colour transport (solver default 0.35)
        sim.cfl = float(phys["cfl"])
    if "solver_mix" in phys:      # pressure solver: start each cycle from the best mixture of the last few (0: plain cycles)
        sim.mg_mix = int(phys["solver_mix"])
    if phys.get("solver_quick"):      # the same solver, leaner (inksim/quick.py)
        sim.enable_quick()
    h0 = phys.get("film_mm", GLOBAL["base_film_thickness"].value / MM) * MM

    # --- base film: puddles (or graded bands) dragged by the knife
    if painted:
        ground, strokes = make_base(cfg, pn, len(pn), L, rng, seed)
        pic = picture_on(cfg, "ground")
        ground = PictureGround(pic, L) if pic else paint_ground(ground, base, pn, recipes, L, seed)
        puddles = SolidDrop(K, 0)
    else:
        puddles, strokes = make_base(cfg, names, K, L, rng, seed)
        ground = puddles
    # The film's roughness draws cells**2 random numbers.  From the main stream (older scenes)
    # that moves every drip with the grid size; round-6 scenes give it its own stream, so a
    # quick 256-cell look has the same drips as the print.
    same = canvas.get("same_drips_any_grid", base.get("kind", "puddles") in ("bands", "tones"))
    build_base_film(sim, puddles, strokes, h0, np.random.default_rng([seed, 406]) if same else rng,
                    ridge=base.get("ridge", 0.18))
    sim.beads = Beads(len(pigments))   # drops that land on skinned ink and stay as domes
    fine = bool(canvas.get("fine_lines", False))
    if fine:         # carry where the ink came from, to draw its colour at print resolution
        sim.maps = MaterialMaps(N, sim.Lz, sim.dx, fa=None if fa is None else len(pigments) - 1)
        sim.maps.patterns[0] = BasePattern(ground, strokes)
        sim.maps.info[0] = dict(kind="base", h0=h0)

    # --- drying
    s_set = GLOBAL["drying_solids_set"].value
    set_time = dry.get("set_time_s", 0.0)
    if set_time > 0:
        s_ink = float(np.mean([ink.solids.value for ink in inks if ink.pigment != "none"]))
        rate = h0 * (1.0 - s_ink / s_set) / set_time
        sim.enable_drying(rate, s_set=s_set, exponent=GLOBAL["drying_viscosity_exponent"].value,
                          cap=GLOBAL["drying_viscosity_cap"].value, start=dry.get("start_s", 0.0))
        if dry.get("skin_mm") is True:
            dry["skin_mm"] = GLOBAL["skin_evaporated_mm"].value
        if dry.get("skin_mm"):         # beads judge the skin by the depth evaporated, not the column
            sim.track_evaporation()
    body = cfg.get("drips", {}).get("body", 0.0)
    if body is True:
        body = cfg["drips"]["body"] = GLOBAL["drip_paint_body"].value
    if body:                           # the drips' paint is this many times thicker than the ground's
        sim.enable_body(body)
    cap_h = cfg.get("drips", {}).get("deposit_height", 0.0)   # tallest deposit, in drop diameters
    if cap_h is True:
        cap_h = cfg["drips"]["deposit_height"] = GLOBAL["drip_deposit_max_height"].value
    ty = cfg.get("drips", {}).get("yield_Pa", 0.0)
    if ty is True:
        ty = cfg["drips"]["yield_Pa"] = GLOBAL["drip_paint_yield_stress"].value
    if ty:                             # and holds its shape unless pushed hard enough (round 9)
        if not body:
            raise SystemExit("[drips] yield_Pa needs [drips] body (the drip paint is what yields)")
        ys = cfg["drips"].get("yield_smooth_mm", 0.0)   # width the stress is averaged over (round 10)
        if ys is True:
            ys = cfg["drips"]["yield_smooth_mm"] = GLOBAL["yield_smoothing"].value / MM
        sim.enable_yield(ty, floor=GLOBAL["yield_creep_floor"].value, smooth=ys * MM)

    st = cfg.get("drips", {}).get("stretch_drag", 0.0)
    if st is True:
        st = cfg["drips"]["stretch_drag"] = GLOBAL["drip_paint_stretch"].value
    if st:                             # and does not thin out freely as it glides on wet ink (round 12)
        if not body:
            raise SystemExit("[drips] stretch_drag needs [drips] body (the drip paint is what resists)")
        sim.enable_stretch(st)
    if cfg.get("tilt"):                # the canvas is tipped for a while (round 13)
        sim.tilt = tilting(cfg["tilt"])

    # --- events: drips, flow aid, tools
    V = fall_speed(cfg.get("drips", {}).get("height_mm", GLOBAL["drip_height"].value / MM) * MM)
    events = drip_events(cfg, names, rng, L, inks) + (flow_aid_events(cfg, fa, rng, L) if fa is not None else [])
    for tl in cfg.get("tool", []):
        events.append(dict(t=tl.get("t", 1.0), kind="tool", spec=tl))
    events += spritz_events(cfg, fa, seed, L, view)
    events += bead_events(cfg, names, seed, view)
    events.sort(key=lambda e: e["t"])            # (stable: a spritz lands after anything else at t_s)

    def skinned(x, y):
        """Has the ink here set enough that a drop sits on it instead of joining it?"""
        if sim.dry is None:
            return False
        i, j = int(np.clip(x / sim.dx, 0, N - 1)), int(np.clip(y / sim.dx, 0, N - 1))
        if sim.evap is not None and sim.evap[j, i] >= dry["skin_mm"] * MM:
            return True                # a skin on top, however wet underneath
        return sim.lnf[j, i] / sim.dry["lncap"] >= GLOBAL["bead_set_fraction"].value

    light = [float(srgb_to_lab(ink_swatch(ink, o))[0]) / 100 for ink, o in zip(shown, opac)]
    palettes = {}
    keep = os.path.join(os.path.dirname(out) or ".", "_blobs")
    with open(formation.__file__, "rb") as fh:
        recipe = hashlib.sha1(fh.read() + repr({      # (what the knife does afterwards is no part of it)
            k: p.value for k, p in GLOBAL.items() if k not in ("trail_power", "pull_carry")}).encode()).hexdigest()

    def formed(e, spread, rho):
        """The blob a [[drip]] with one of the formation patterns lands as, formed now or read
        back from _blobs, where every blob is kept under a name made from all it depends on."""
        d = {k: v for k, v in e["form"].items() if k not in TRAIL_KEYS}     # (drawn out afterwards)
        height = cfg.get("drips", {}).get("height_mm", GLOBAL["drip_height"].value / MM) * MM
        res = canvas.get("blob_um", GLOBAL["blob_grid"].value / 1e-6) * 1e-6
        if painted:                    # its shape has nothing to do with its colours, or with where it lands
            d = {k: v for k, v in d.items() if k not in ("t", "at_mm", "paint", "stripes", "widths")}
            tag = json.dumps([d, spread, rho, height, res, recipe], sort_keys=True)
        else:
            tag = json.dumps([d, spread, rho, height, res, names, light, recipe], sort_keys=True)
        path = os.path.join(keep, hashlib.sha1(tag.encode()).hexdigest()[:20] + (".pkl" if painted else ".pkl.gz"))
        if os.path.exists(path):
            with (open if painted else gzip.open)(path, "rb") as fh:
                b = pickle.load(fh)
        else:
            pk = json.dumps(d["palette"], sort_keys=True)
            if pk not in palettes:
                nd = min(int(d["palette"].get("dabs", 24)), 64)
                palettes[pk] = make_palette(
                    d["palette"], list(range(nd)) if painted else [names.index(n) for n in d["palette"]["inks"]],
                    [1.0] * nd if painted else d["palette"]["weights"],
                    cache=os.path.join(os.path.dirname(out) or ".", "_palettes"))
                palettes[pk].source = bool(painted)      # (painted: it keeps places, not inks)
            t0 = time.time()
            b = form_blob(K, d, palettes[pk], spread, rho, height, contrast=None if painted else light,
                          names={n: i for i, n in enumerate(names)}, res=res)
            b.info["made_s"] = round(time.time() - t0, 1)
            b.lim, b.size = palettes[pk].lim, palettes[pk].size
            fold(b)
            os.makedirs(keep, exist_ok=True)
            with (open(path + f".{os.getpid()}", "wb") if painted else
                  gzip.open(path + f".{os.getpid()}", "wb", compresslevel=1)) as fh:
                pickle.dump(b, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(path + f".{os.getpid()}", path)
        if not painted and cfg.get("speckle", {}).get("drips", True):
            sp = speckle_spec(cfg, names, 7000 + int(d.get("seed", 1)))
            b.speckle = (apply_specks, sp) if sp else None
        return trailed(b, e["form"])               # (a knife that was moving strings it out)

    def landing(e):
        """Viscosity, density, surface tension and speed of what lands in an event, and the
        radius it lands with, in diameters."""
        if e["kind"] == "flow_aid":
            mu, rho, sig = inks[fa].viscosity.value, inks[fa].density.value, inks[fa].surface_tension.value
        else:
            mseq, w = drip_mix(e)
            mu = float(np.exp(sum(wi * np.log(inks[k].viscosity.value) for wi, k in zip(w, mseq))))
            if sim.body is not None:   # the knife's heavier paint
                mu *= body
            rho = float(sum(wi * inks[k].density.value for wi, k in zip(w, mseq)))
            sig = float(sum(wi * inks[k].surface_tension.value for wi, k in zip(w, mseq)))
        Ve = e.get("V", V)
        spread = impact_spread(e["D"], Ve, rho, mu, sig,
                               ref_spread=GLOBAL["post_impact_spread_factor"].value)
        if e["kind"] == "drip" and cap_h:    # thick paint hardly spreads on impact, but its deposit
            spread = max(spread, float(np.sqrt(1.0 / (3.0 * cap_h))))   # is no taller than cap_h x D
        return mu, rho, sig, Ve, spread

    def land(e):
        if e["kind"] == "tool":
            apply_tool(sim, make_stroke(e["spec"], L, rng))
            return dict(kind="tool", t=round(sim.t, 3), tool=e["spec"].get("kind", "knife"))
        if e["kind"] == "water":                   # a clear drop from [beads]
            rec = dict(kind="water", t=round(sim.t, 3), x_mm=round(e["x"] / MM, 2),
                       y_mm=round(e["y"] / MM, 2), D_mm=round(e["D"] / MM, 3))
            if skinned(e["x"], e["y"]):
                th = np.deg2rad(GLOBAL["bead_contact_angle_water"].value)
                a = bead_footprint(e["D"], th)
                sim.beads.add(e["x"], e["y"], a, th, -1, None, sim.t)
                rec["bead_mm"] = round(2 * a / MM, 3)
            else:
                rec["mixed"] = True                # into wet ink, leaving no mark (not simulated)
            return rec
        mu, rho, sig, Ve, spread = landing(e)
        comp = SolidDrop(K, fa) if e["kind"] == "flow_aid" else None
        if e["kind"] == "drip":
            comp = StripedDrop(K, e["seq"], e["widths"], e["angle"], spread * e["D"], rng, swirl=e["swirl"])
            if e.get("pattern") == "fan":          # (the striped one above still draws from rng, so
                sp = None
                if cfg.get("speckle", {}).get("drips", True):
                    sp = speckle_spec(cfg, names, int(np.random.default_rng(e["fan_seed"]).integers(2 ** 31)))
                comp = FanDrop(K, e["seq"], e["widths"], spread * e["D"],    # later landings match)
                               np.random.default_rng(e["fan_seed"]), apex=e["apex"],
                               apex_deg=e["apex_deg"], twist=e["twist"], repeats=e["repeats"],
                               phase=e["phase"], streaks=e.get("streaks", 0.0),
                               blend=e.get("blend", 0.0), blend_width=tuple(e.get("blend_width", (0.15, 0.45))),
                               load=e.get("load"), speckle=sp)
        blob = None
        if e.get("pattern") in METHODS:
            comp = blob = formed(e, spread, rho)
            if painted:                            # the maps get its colours, the flow just paint
                painted_blob(blob, cfg, e["form"], pn, recipes, light_of, sim.maps.next_label)
                comp = SolidDrop(K, 0)
        i0 = int(np.clip(e["x"] / sim.dx, 0, N - 1))
        j0 = int(np.clip(e["y"] / sim.dx, 0, N - 1))
        h_under = GLOBAL["post_impact_residual_film"].value * float(sim.h[j0, i0])
        Dd = e.get("D_dep", e["D"])                # a parent leaves part of itself as a daughter
        if e["kind"] == "drip" and skinned(e["x"], e["y"]):    # a late drip: an ink bead
            th = np.deg2rad(GLOBAL["bead_contact_angle_ink"].value)
            a = bead_footprint(Dd, th)
            label, comp = -1, blob if painted else comp
            if sim.maps is not None:               # keep its pattern for the fine colour
                label = sim.maps.next_label
                sim.maps.next_label += 1
                sim.maps.patterns[label] = comp
                sim.maps.info[label] = dict(kind="bead", x0=float(e["x"]), y0=float(e["y"]), a=a)
            sim.beads.add(e["x"], e["y"], a, th, label, np.eye(K)[0] if painted else mean_comp(comp, a), sim.t)
            # (a resumed run replays landings on the unset film, where this drip would
            # join it: the random draws after a late drip then differ from the first run)
            return dict(kind="drip", t=round(sim.t, 3), x_mm=round(e["x"] / MM, 2),
                        y_mm=round(e["y"] / MM, 2), D_mm=round(e["D"] / MM, 3),
                        bead_mm=round(2 * a / MM, 3))
        deposit_drop(sim, e["x"], e["y"], Dd, comp, spread=spread * e["D"] / Dd,
                     push=0.0 if blob is not None and blob.laid else GLOBAL["post_impact_push_fraction"].value,
                     residual=GLOBAL["post_impact_residual_film"].value,
                     crown=(cfg.get("drips", {}) if e["kind"] == "drip" else {}).get(
                         "crown", GLOBAL["impact_crown_lobes"].value), rng=rng,
                     shape=None if blob is None else blob.height,
                     max_crater=GLOBAL["spray_crater_max"].value if e["kind"] == "flow_aid" and "V" in e else None,
                     n_xy=2 if fine else 1, track=e["kind"] != "flow_aid",
                     body=1.0 if e["kind"] == "drip" else 0.0, pattern=blob if painted else None,
                     whole=float(blob.h.sum()) * (2 * blob.half / blob.h.shape[0]) ** 2 if blob and painted else None)
        rec = dict(kind=e["kind"], t=round(sim.t, 3), x_mm=round(e["x"] / MM, 2),
                   y_mm=round(e["y"] / MM, 2), D_mm=round(e["D"] / MM, 3), spread=round(spread, 3))
        if blob is not None:
            rec.update(formed=blob.kind, form={k: (round(v, 7) if isinstance(v, float) else v)
                                               for k, v in blob.info.items()})
        if e.get("U", 0.0) > 0:                    # it skids on in the direction it was moving
            s = slide_distance(e["U"], e["D"], Ve, spread, mu, rho, h_under,
                               cap=GLOBAL["slide_max"].value)
            apply_tool(sim, Slide((e["x"], e["y"]), GLOBAL["post_impact_push_fraction"].value * spread * e["D"],
                                  s, e["dir"], alpha=GLOBAL["slide_depth_exponent"].value))
            rec.update(slide_mm=round(s / MM, 3), dir_deg=round(e["dir"], 1), U=round(e["U"], 3))
        if "train" in e:
            rec["train"] = e["train"]
        if e.get("spritz"):
            rec["spritz"] = True
        if "cascade" in e:
            rec["cascade"] = e["cascade"]
        if e["kind"] == "drip" and "cascade" in cfg.get("drips", {}):
            oh, bo, _ = drip_numbers(e, inks)
            rec.update(oh=round(oh, 4), bo=round(bo, 3))
        sim.dt = 1e-5
        return rec

    # --- form every blob first, before the flow needs its memory
    for e in events:
        if e.get("pattern") in METHODS:
            mu, rho, sig, Ve, spread = landing(e)
            b = formed(e, spread, rho)
            if args.form:
                print(json.dumps(dict(formed=b.kind, t=e["t"], columns=b.h.shape[0], **{
                    k: round(v, 7) if isinstance(v, float) else v for k, v in b.info.items()})), flush=True)
            del b
    palettes.clear()
    if args.form:
        return

    # --- renderers
    studio = Studio(**{"key_azimuth_deg": rcfg.get("key_azimuth_deg", 225.0),
                       **rcfg.get("studio", {})})    # e.g. [render.studio] key_polar_deg, ring_radiance
    common = dict(studio=studio, f_number=rcfg.get("f_number", 8.0), focus_stack=rcfg.get("focus_stack", 1),
                  exposure=rcfg.get("exposure", 1.0),
                  substrate=rcfg.get("substrate", "white"), opacity=opac,
                  brush_deg=rcfg.get("brush_deg", 20.0), fine_sharpen=rcfg.get("fine_sharpen"),
                  fine_smooth=rcfg.get("fine_smooth", 0.0),
                  shading=rcfg.get("shading", 0.38), grains=grain_specs(rcfg, names),
                  bead_light=rcfg.get("bead_light", False), black_point=rcfg.get("black_point", 0.0))
    if painted:                        # every mix drawn as the particles it consists of (round 13)
        common.update(particles=Grains(painted["particles"], pigments, L, seed=seed),
                      lens=rcfg.get("lens_um", GLOBAL["lens_blur"].value / 1e-6) * 1e-6)
    printer = MacroRenderer(shown, upsample=rcfg.get("upsample", 3), vignette=rcfg.get("vignette", 0.0),
                            **common)
    previewer = MacroRenderer(shown, upsample=max(1, round(768 / ((view[1] - view[0]) / sim.dx))),
                              vignette=rcfg.get("vignette", 0.0), **common)

    def picture(renderer):
        c = ColourInMaps(len(pigments), sim.c.shape[1:], None if fa is None else sim.c[fa]) if painted else None
        return renderer.render(sim, window=view, c=c)

    # --- timeline
    end = ocfg.get("end_s", 10.0)
    stills = sorted(set(ocfg.get("stills_s", [end])))
    vfps = ocfg.get("video_fps", 0.0)
    marks = set(stills)
    if vfps > 0:
        os.makedirs(os.path.join(out, "frames"), exist_ok=True)
        marks |= {round(k / vfps, 6) for k in range(int(round(end * vfps)) + 1)}
    marks = sorted(m for m in marks if m <= end + 1e-9)
    log = dict(scene=args.scene, cells=N, dx_um=sim.dx / 1e-6, inks={
        n: dict(mu_mPas=round(i.viscosity.value * 1e3, 3), sigma_mN=round(i.surface_tension.value * 1e3, 3),
                opacity=o) for n, i, o in zip(names, inks, opac)},
        drying=None if sim.dry is None else dict(rate_um_s=sim.dry["rate"] / 1e-6, set_time_s=set_time),
        events=[], frames=[])
    if materials_set:
        log["materials"] = materials_set
    t_wall = time.time()
    wall0 = 0.0          # wall time spent before a resume
    ei = 0
    frame = 0
    t_start = -1.0
    if args.resume:
        # Rebuild everything as above, replay the landings the saved state already holds (so the
        # random draws of later landings match an uninterrupted run), then load the saved fields.
        st = np.load(args.resume, allow_pickle=False)
        t_start = float(st["t"])
        for key in ("spritz", "beads"):
            if cfg.get(key) and cfg[key]["t_s"] < t_start - 1e-9:
                raise SystemExit(f"the {key} at {cfg[key]['t_s']:g} s is before this state "
                                 f"({t_start:g} s): resume from an earlier one")
        n_done = int(st["ei"]) if "ei" in st else sum(e["t"] <= t_start + 1e-12 for e in events)
        for e in events[:n_done]:
            sim.t = e["t"]
            land(e)
        ei = n_done
        lp = os.path.join(out, "log.json")
        if not os.path.exists(lp):          # resuming into a new folder: the state's own run log
            lp = os.path.join(os.path.dirname(os.path.abspath(args.resume)), "log.json")
        prev = json.loads(str(st["log"])) if "log" in st else (json.load(open(lp)) if os.path.exists(lp) else {})
        log["events"] = prev.get("events", [])[:n_done]
        log["frames"] = [f for f in prev.get("frames", []) if f["t"] <= t_start + 1e-9]
        last = log["frames"][-1] if log["frames"] else {}
        wall0 = float(st["wall"]) if "wall" in st else last.get("wall_s", 0.0) + last.get("print_s", 0.0)
        sim.h = st["h"].astype(np.float64)
        c = st["c"].astype(np.float64)
        if c.shape[0] == K - 1 and fa == K - 1:   # saved before the flow aid was loaded (a spritz)
            c = np.concatenate([c, np.zeros((1,) + c.shape[1:])])
        if c.shape[0] != K:
            raise SystemExit(f"this state holds {c.shape[0]} inks, the scene {K}")
        sim.c = c / np.maximum(c.sum(0, keepdims=True), 1e-12)
        sim.z = st["z"].astype(np.float64) if "z" in st else np.ones_like(sim.h)
        if sim.body is not None and "body" in st:
            sim.body[0] = st["body"].astype(np.float64)
        if sim.evap is not None and "evap" in st:
            sim.evap = st["evap"].astype(np.float64)
        sim.t = t_start
        sim.refresh()                     # how far each column has set, before anything lands
        sim.beads = Beads.from_state(st, K)
        sim.steps = int(st["steps"]) if "steps" in st else int(last.get("steps", 0))
        sim.dt = float(st["dt"]) if "dt" in st else float(last.get("dt", 1e-5))
        if fine:
            if "maps_base" not in st:
                raise SystemExit("this state has no material maps: resume it without fine_lines")
            sim.maps.load(st)
            pp = os.path.join(os.path.dirname(os.path.abspath(args.resume)), "patterns.pkl")
            if os.path.exists(pp):         # the patterns the saved maps were made with
                with open(pp, "rb") as fh:
                    pk = pickle.load(fh)
                sim.maps.patterns.update(pk["patterns"])
                sim.maps.info.update(pk.get("info", {}))
        log["resumed"] = prev.get("resumed", []) + [dict(t=round(t_start, 4), file=os.path.basename(args.resume))]
        if vfps > 0:
            frame = sum(1 for m in marks if m <= t_start + 1e-9 and abs(m * vfps - round(m * vfps)) < 1e-6)
        print(json.dumps(dict(resumed_at=round(t_start, 4), landings_replayed=n_done, steps=sim.steps)), flush=True)

    ckpt_s = args.checkpoint_min * 60.0
    last_ckpt = [time.time()]

    saved = [-1]

    def save_patterns():
        if painted and saved[0] == len(sim.maps.patterns):
            return                             # nothing has landed since
        tmp = os.path.join(out, "patterns_tmp.pkl")
        with open(tmp, "wb") as fh:
            pickle.dump(dict(patterns=sim.maps.patterns, info=sim.maps.info, fa=sim.maps.fa), fh)
        os.replace(tmp, os.path.join(out, "patterns.pkl"))
        saved[0] = len(sim.maps.patterns)

    def checkpoint(s):
        if ckpt_s <= 0 or time.time() - last_ckpt[0] < ckpt_s:
            return
        tmp = os.path.join(out, "checkpoint_tmp.npz")
        np.savez(tmp, h=s.h.astype(np.float32), c=s.c.astype(np.float32), z=s.z.astype(np.float32),
                 t=s.t, dt=s.dt, steps=s.steps, ei=ei, wall=wall0 + time.time() - t_wall, log=json.dumps(log),
                 **(s.maps.arrays() if s.maps is not None else {}), **(s.beads.arrays() if len(s.beads) else {}),
                 **({"body": s.body[0].astype(np.float32)} if s.body is not None else {}),
                 **({"evap": s.evap.astype(np.float32)} if s.evap is not None else {}))
        os.replace(tmp, os.path.join(out, "checkpoint.npz"))
        if s.maps is not None:
            save_patterns()
        last_ckpt[0] = time.time()
        print(json.dumps(dict(checkpoint=round(s.t, 4), steps=s.steps, dt=round(s.dt, 6),
                              wall_s=round(wall0 + time.time() - t_wall, 1))), flush=True)

    for tm in marks:
        if tm <= t_start + 1e-9:
            continue
        while ei < len(events) and events[ei]["t"] <= tm + 1e-12:
            sim.advance_to(events[ei]["t"], callback=checkpoint)
            log["events"].append(land(events[ei]))
            ei += 1
        sim.advance_to(tm, callback=checkpoint)
        rec = dict(t=round(sim.t, 4), steps=sim.steps, dt=round(sim.dt, 5),
                   hmax_mm=round(float(sim.h.max() / MM), 4), hmin_um=round(float(sim.h.min() / 1e-6), 2),
                   set=round(float(sim.set_fraction().mean()), 3), mg=[int(sim.last_mg[0]), float(sim.last_mg[1])],
                   wall_s=round(wall0 + time.time() - t_wall, 1))
        if vfps > 0 and abs(tm * vfps - round(tm * vfps)) < 1e-6:
            img = picture(previewer)
            Image.fromarray(img).save(os.path.join(out, "frames", f"f{frame:04d}.png"))
            frame += 1
        if any(abs(tm - s) < 1e-9 for s in stills):
            tag = f"t{tm:05.2f}"
            np.savez_compressed(os.path.join(out, f"state_{tag}.npz"), h=sim.h.astype(np.float32),
                                c=sim.c.astype(np.float16), z=sim.z.astype(np.float32), t=sim.t, dx=sim.dx,
                                inks=np.array(names), bases=np.array(bases), steps=sim.steps, dt=sim.dt, ei=ei,
                                **(sim.maps.arrays() if fine else {}),
                                **(sim.beads.arrays() if len(sim.beads) else {}),
                                **({"body": sim.body[0].astype(np.float16)} if sim.body is not None else {}),
                                **({"evap": sim.evap.astype(np.float32)} if sim.evap is not None else {}))
            if fine:
                save_patterns()
            pv = picture(previewer)
            Image.fromarray(pv).save(os.path.join(out, f"preview_{tag}.jpg"), quality=90)
            if not args.no_prints:
                tp = time.time()
                im = picture(printer)
                Image.fromarray(im).save(os.path.join(out, f"print_{tag}.png"), optimize=False)
                rec["print_px"] = im.shape[0]
                rec["print_s"] = round(time.time() - tp, 1)
            if fine and not vfps:              # up to 1 GB for each large drop, which the flow can do without
                sim.maps.forget_colours()
        log["frames"].append(rec)
        print(json.dumps(rec), flush=True)
        with open(os.path.join(out, "log.json"), "w") as fh:
            json.dump(log, fh, indent=1)
    if vfps > 0 and frame > 1:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate",
                        str(ocfg.get("video_play_fps", 24)), "-i", os.path.join(out, "frames", "f%04d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
                        os.path.join(out, "video.mp4")], check=False)
    print("done", out, round(wall0 + time.time() - t_wall, 1), "s")


if __name__ == "__main__":
    main()
