"""
Recolouring: give an ink a new colour without touching its physics.

Colour enters only the renderer, through each ink's Kubelka-Munk absorption
K(lambda) and scattering S(lambda) spectra; the flow never reads them.  So a
finished piece can be re-rendered in other colours from its saved state, and a
scene can name its colours up front without changing how the inks move.

A colour is either

  * a library pigment ("quin_magenta", ...): that pigment's K and S are used, or
  * "#rrggbb": the colour a flat layer of the ink, `recolor_reference_thickness`
    thick, shows on white card in the prints (with the ink's own opacity,
    exposure 1, away from highlights).  `ink_swatches` lists the current ones.

For a hex colour the new absorption is a pigment spectrum tilted smoothly,

    K_new(lam) = K_base(lam) * exp(a0 + a1 x + a2 x^2),   x = (lam - 550 nm) / 150 nm,

fitted so the swatch hits the colour.  The base is the ink's own spectrum when a
gentle tilt reaches the colour, otherwise whichever library pigment needs the
gentlest tilt, so recoloured inks keep pigment-like spectra (and the way their
colour shifts between thin and thick layers).  S is kept: the ink hides what is
beneath it as much as before.  Colours no ink layer can show (brighter than the
card, or more saturated than the pigments allow) come out as the closest one.
"""
import dataclasses

import numpy as np
from scipy.optimize import least_squares

from .materials import INKS, WAVELENGTHS, GLOBAL, Param
from .render import ink_optics, swatch_rgb

_X = (WAVELENGTHS - 550.0) / 150.0
_BASES = [n for n, ink in INKS.items() if ink.pigment != "none" and ink.flakes is None]


def hex_to_rgb(s):
    s = s.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        raise ValueError(f"not a #rrggbb colour: {s!r}")
    return np.array([int(s[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0


def rgb_to_hex(rgb):
    return "#" + "".join(f"{int(round(255 * float(np.clip(v, 0, 1)))):02x}" for v in rgb)


def srgb_to_lab(rgb):
    """CIELAB (D65) of sRGB values in 0-1, for colour differences (Delta E 1976)."""
    rgb = np.asarray(rgb, float)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], axis=-1)


def delta_e(a, b):
    return float(np.linalg.norm(srgb_to_lab(a) - srgb_to_lab(b)))


def _d_ref():
    return GLOBAL["recolor_reference_thickness"].value


def ink_swatch(ink, opacity=0.0):
    """sRGB (0-1) of the ink's reference swatch (see module docstring)."""
    op = 0.0 if ink.pigment == "none" else opacity
    K, S = ink_optics(np.asarray(ink.K.value, float), np.asarray(ink.S.value, float), op)
    return swatch_rgb(K, S, _d_ref())


def _fit_tilt(K_base, S, op, target):
    """Tilt (a0, a1, a2) of K_base that makes the swatch hit target (sRGB)."""
    lab_t = srgb_to_lab(target)
    d = _d_ref()

    def swatch(a):
        K = K_base * np.exp(np.clip(a[0] + a[1] * _X + a[2] * _X ** 2, -30, 30))
        Ke, Se = ink_optics(K, S, op)
        return swatch_rgb(Ke, Se, d)

    def resid(a):
        # colour error, plus a faint pull toward no tilt so flat directions stay put
        return np.concatenate([srgb_to_lab(swatch(a)) - lab_t, 0.02 * np.asarray(a[1:])])

    best = None
    for a0 in (0.0, -2.0, 2.0):
        r = least_squares(resid, np.array([a0, 0.0, 0.0]), bounds=([-12, -8, -8], [12, 8, 8]),
                          x_scale=1.0, max_nfev=200)
        de = float(np.linalg.norm(srgb_to_lab(swatch(r.x)) - lab_t))
        if best is None or de < best[1] - 1e-6:
            best = (r.x, de)
        if de < 0.3:
            break
    return best


def recolor(ink, color, opacity=0.0, tolerance=1.0):
    """A copy of ink whose colour is `color` (library pigment name or "#rrggbb").

    Only K and S change.  Returns (new_ink, info) where info has the base pigment,
    tilt, the swatch hex reached and its Delta E from the request."""
    if ink.pigment == "none":
        raise ValueError(f"{ink.name} is clear; it has no colour to change")
    S = np.asarray(ink.S.value, float)
    if not str(color).startswith("#"):
        if color not in INKS:
            raise ValueError(f"unknown colour {color!r}: use #rrggbb or one of {', '.join(_BASES)}")
        src = INKS[color]
        new = dataclasses.replace(
            ink, K=dataclasses.replace(src.K, note=f"recoloured: {color}'s absorption"),
            S=dataclasses.replace(src.S, note=f"recoloured: {color}'s scattering"))
        sw = ink_swatch(new, opacity)
        return new, dict(color=color, base=color, tilt=(0.0, 0.0, 0.0), swatch=rgb_to_hex(sw), delta_e=0.0)
    target = hex_to_rgb(color)
    sw = ink_swatch(ink, opacity)
    if delta_e(sw, target) < 0.5 * tolerance:                 # already that colour (hex rounding)
        return ink, dict(color=color, base=f"own ({ink.name})", tilt=(0.0, 0.0, 0.0),
                         swatch=rgb_to_hex(sw), delta_e=delta_e(sw, target))
    fits = []
    for name in [None] + _BASES:
        K_base = np.asarray((ink if name is None else INKS[name]).K.value, float)
        a, de = _fit_tilt(K_base, S, opacity, target)
        shape = float(a[1] ** 2 + a[2] ** 2)                 # how far the spectrum is bent
        fits.append((de, shape, name, K_base, a))
        if name is None and de < tolerance and shape < 1.0:
            break                                            # own spectrum, gently tilted
    good = [f for f in fits if f[0] < tolerance]
    de, shape, name, K_base, a = min(good, key=lambda f: f[1]) if good else min(fits, key=lambda f: f[0])
    K = K_base * np.exp(a[0] + a[1] * _X + a[2] * _X ** 2)
    base = name or f"own ({ink.name})"
    new = dataclasses.replace(ink, K=Param(K, "1/m", "scene",
                                           f"recoloured to {color}: {base} absorption x exp("
                                           f"{a[0]:.2f} {a[1]:+.2f}x {a[2]:+.2f}x^2)"))
    sw = ink_swatch(new, opacity)
    new.preview_rgb = tuple(float(v) for v in sw)
    return new, dict(color=color, base=base, tilt=tuple(float(v) for v in a),
                     swatch=rgb_to_hex(sw), delta_e=delta_e(sw, target))


def coverage(c, view_frac=0.75):
    """Share of the visible surface each ink covers: its fraction in the top
    sigma layer, averaged over the centred field of view (view_frac of the
    canvas side, or its shares across and down).  c is a saved state's c[k, layer, j, i]."""
    N = c.shape[-1]
    a, b = (int(round(N * (1.0 - f) / 2.0)) for f in np.broadcast_to(view_frac, 2))
    return np.asarray(c[:, -1, b:N - b, a:N - a], np.float64).mean(axis=(1, 2))


def palette_colors(pal, names, coloured, cov=None):
    """{ink name: colour} for one colour set from a palettes file.

    A set is either a table of ink names (blue = "#1b2c52", ...) or
    `ranked = [...]`: colours from the one that should cover most of the
    picture to the smallest accents, given to the coloured inks in order of
    how much of the surface each covers (cov, from coverage()), so one set
    fits pieces whose inks play different parts.  Extra inks keep their
    colour."""
    if "ranked" not in pal:
        return {k: v for k, v in pal.items() if k in coloured}
    if cov is None:
        raise ValueError("a ranked colour set needs the piece's coverage")
    order = [i for i in np.argsort(-np.asarray(cov), kind="stable") if names[i] in coloured]
    return {names[i]: col for i, col in zip(order, pal["ranked"])}
