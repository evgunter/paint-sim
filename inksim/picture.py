"""A photo as the paint a piece starts from (round 14).

Every colour of the picture is mixed from the pigments of the scene's paint set, grain
included, so what gets laid out is paint, not pixels: on the palette the knife works
through (then every blob is a swirled piece of the picture), as the wet film on the canvas,
or both.  From there on nothing is special: the flow carries it like any other paint.

    [paint.picture]
    file = "sunset.jpg"           # from the scene file's folder
    on = ["palette", "ground"]    # where it is laid
    crop = [0, 0, 1, 1]           # the part used: left, top, right, bottom, as shares
    pigments = [...]              # what it may be mixed from (default: every pigment that isn't only dust)
    dust = { bronze = 0.03 }      # shares that go into every mix, as specks
    palette_mm = 24               # how wide the picture lies on the palette (its longer side covers it)
    ground_mm = 21                # how wide it lies on the canvas (default: it just covers it)
    ground_at_mm = [8, 8]         # where its middle lies on the canvas
    lilac_deg = 0                 # turn its blues this far toward lilac first (degrees of hue)
    sheen = 1                     # how much of the pigments' pearl stays

How: the picture's colours fall into at most 240 small groups; each group becomes a dab with
a recipe at either end, and every spot lies somewhere between the two.  The recipes are
fitted so that paint and grain together average to the picture's colour."""

import os

import numpy as np
from numba import njit, prange
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree

from .formation import ONE_DROP
from .materials import GLOBAL
from .recolor import srgb_to_lab
from .render import _SPEC2RGB, Studio, ink_optics, km_layer, tonemap

MM = 1e-3


def _lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0) + 0.055) / 1.055) ** 2.4)


def _srgb(c):
    c = np.clip(c, 0.0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


class Mixer:
    """What a mix of the pigments looks like: its finely ground share, with the coarse share
    lying on it as particles (areas as shares), averaged in linear light.  Seen as drawn: with
    the scene's exposure and black point, which strengthen colours in the shade (a grey
    lilac turns bluer, a yellow more orange), so mixes are chosen for the light they get."""

    def __init__(self, inks, opac, coarse, exposure=1.0, black_point=0.0):
        ks = [ink_optics(np.asarray(i.K.value, float), np.asarray(i.S.value, float), o) for i, o in zip(inks, opac)]
        self.K, self.S = np.array([k for k, _ in ks]), np.array([s for _, s in ks])
        self.coarse = np.asarray(coarse, float)
        n = GLOBAL["ink_refractive_index"].value
        self.r_i, self.r_e = GLOBAL["internal_diffuse_reflectance"].value, ((n - 1) / (n + 1)) ** 2
        self.sky = self.r_e * float(Studio().radiance(np.array([0.0, 0.0, 1.0])))
        self.exposure, self.black_point = float(exposure), float(black_point)
        self.own = _lin(self.drawn(self.K, self.S))

    def drawn(self, K, S):
        """sRGB of a deep layer with these optics, flat under the lamp (see swatch_rgb)."""
        Rl, Tl = km_layer(K, S + 50.0, 1e-3)
        Rg = GLOBAL["substrate_reflectance"].value
        R = Rl + Tl * Tl * Rg / (1.0 - Rl * Rg)
        Rs = (1 - self.r_e) * (1 - self.r_i) * R / (1 - self.r_i * R)
        return tonemap((Rs @ _SPEC2RGB) * (1 - self.r_e) + self.sky, self.exposure, self.black_point)

    def __call__(self, v):
        """sRGB of recipes v (..., K)."""
        f = v * (1.0 - self.coarse)
        s = f.sum(-1, keepdims=True)
        q = f / np.maximum(s, 1e-9)
        fine = _lin(self.drawn(q @ self.K, q @ self.S))
        return _srgb(s * fine + (v * self.coarse) @ self.own)

    def recipes(self, lab, free, dust, spread=6.0, rounds=40):
        """Recipes (n, K) for the colours lab (n, 3): the pigments `free` in the shares that
        come closest, on top of the fixed shares `dust` (K).  `spread` (Delta E per unit of
        share) keeps them from jumping between different mixes of the same colour."""
        n, m = len(lab), len(free)
        left = 1.0 - dust.sum()

        def full(u):
            w = np.exp(u - u.max(1, keepdims=True))
            w = w / w.sum(1, keepdims=True)
            v = np.tile(dust, (n, 1))
            v[:, free] += left * w
            return v, w

        def off(u):
            v, w = full(u)
            return np.concatenate([srgb_to_lab(self(v)) - lab, spread * w], 1)
        u, mu = np.zeros((n, m)), np.full(n, 1.0)
        r = off(u)
        for _ in range(rounds):                      # Levenberg-Marquardt, every colour at once
            J = np.stack([(off(u + 1e-3 * np.eye(m)[k]) - r) / 1e-3 for k in range(m)], 2)
            H, g = np.einsum("nik,nil->nkl", J, J), np.einsum("nik,ni->nk", J, r)
            step = np.linalg.solve(H + (mu[:, None] * np.ones(m))[:, :, None] * np.eye(m), g[..., None])[..., 0]
            new = np.clip(u - np.clip(step, -1.5, 1.5), -9, 9)
            rn = off(new)
            ok = (rn ** 2).sum(1) < (r ** 2).sum(1)
            u, r = np.where(ok[:, None], new, u), np.where(ok[:, None], rn, r)
            mu = np.where(ok, mu * 0.4, mu * 4.0).clip(1e-3, 1e6)
        return full(u)[0], np.sqrt((r[:, :3] ** 2).sum(1))


class Picture:
    """The picture laid out in paint: dabs with a recipe at either end (A, B: dab, pigment),
    and for every pixel which dab it is and how far along (0..255)."""

    MOST = 240

    def __init__(self, spec, names, inks, opac, particles, folder="", exposure=1.0, black_point=0.0):
        from PIL import Image, ImageOps
        path = os.path.join(folder, os.path.expanduser(spec["file"]))
        if not os.path.exists(path):
            raise SystemExit(f"[paint.picture] no picture at {path}: put one there, or name another with file = ...")
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        a, b, c, d = spec.get("crop", [0, 0, 1, 1])
        im = im.crop((round(a * im.width), round(b * im.height), round(c * im.width), round(d * im.height)))
        k = spec.get("max_px", 2400) / max(im.size)
        if k < 1:
            im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
        self.spec = {k: v for k, v in spec.items() if k != "file"}
        rgb = np.asarray(im, np.float32) / 255
        H, W = rgb.shape[:2]
        lab = srgb_to_lab(rgb.reshape(-1, 3)).astype(np.float32)
        turn = np.radians(spec.get("lilac_deg", 0.0))
        if turn:                                     # blues toward lilac; other hues stay
            hue = np.arctan2(lab[:, 2], lab[:, 1])
            t = turn * np.exp(-0.5 * (np.angle(np.exp(1j * (hue - np.radians(280)))) / np.radians(32)) ** 2)
            C = np.hypot(lab[:, 1], lab[:, 2])
            lab[:, 1], lab[:, 2] = C * np.cos(hue + t), C * np.sin(hue + t)
        rng = np.random.default_rng([int(spec.get("seed", 1)), 1401])
        some = lab[rng.choice(len(lab), min(len(lab), 60000), replace=False)]
        # one in three samples from each corner of the colour space, so small bright spots count
        cell = np.unique((some / 6).astype(int), axis=0, return_inverse=True)[1].ravel()
        p = 1.0 / np.bincount(cell)[cell]
        some = np.concatenate([some[:20000], some[rng.choice(len(some), 20000, p=p / p.sum())]])
        mid, _ = kmeans2(some.astype(float), self.MOST, minit="++", seed=int(spec.get("seed", 1)), iter=25)
        mid = mid[np.isfinite(mid).all(1)]
        near = cKDTree(mid).query(lab, workers=1)[1]
        M = len(mid)
        ends, lev = np.zeros((2, M, 3)), np.zeros(len(lab), np.float32)
        order = np.argsort(near, kind="stable")
        cut = np.searchsorted(near[order], np.arange(M + 1))
        for m in range(M):
            i = order[cut[m]:cut[m + 1]]
            if len(i) == 0:
                ends[:, m] = mid[m]
                continue
            x = lab[i].astype(float)
            o = x.mean(0)
            ax = np.linalg.eigh(np.cov((x - o).T) + 1e-9 * np.eye(3))[1][:, -1] if len(i) > 3 else np.array([1.0, 0, 0])
            t = (x - o) @ ax
            lo, hi = np.quantile(t, [0.01, 0.99])
            hi = max(hi, lo + 1e-3)
            ends[0, m], ends[1, m] = o + lo * ax, o + hi * ax
            lev[i] = np.clip((t - lo) / (hi - lo), 0, 1)
        coarse = np.array([particles.get(n, {}).get("coarse", 0.0) if isinstance(particles.get(n), dict) else 0.0
                           for n in names])
        may = spec.get("pigments") or [n for n, q in zip(names, coarse) if q < 1.0]
        dust = np.zeros(len(names))
        for n, v in spec.get("dust", {}).items():
            dust[names.index(n)] = v
        mix = Mixer(inks, opac, coarse, exposure, black_point)
        R, miss = mix.recipes(ends.reshape(-1, 3), [names.index(n) for n in may], dust)
        self.A, self.B = R[:M], R[M:]
        self.dab, self.lev = near.reshape(H, W).astype(np.uint8), (lev * 255 + 0.5).astype(np.uint8).reshape(H, W)
        share = np.bincount(near, minlength=M) / len(near)
        self.miss = float((share * 0.5 * (miss[:M] + miss[M:])).sum())
        self.mix, self.names = mix, list(names)
        self.used = [n for n, v in zip(names, (np.concatenate([self.A, self.B]) > 0.002).any(0)) if v]

    def seen(self, step=4):
        """The picture as the paint will show it, before any light (sRGB)."""
        d, t = self.dab[::step, ::step], self.lev[::step, ::step, None] / 255.0
        a, b = _lin(self.mix(self.A)), _lin(self.mix(self.B))
        return np.clip(_srgb((1 - t) * a[d] + t * b[d]), 0, 1)


@njit(parallel=True, cache=True)
def _picture_codes(src, w, px, cx, cy, dabs, levs, lim, dab, lev):
    s, d, t = src.ravel(), dab.ravel(), lev.ravel()
    H, W = dabs.shape
    for q in prange(s.size):
        v = int(s[q])
        if v >= ONE_DROP:                            # a small drop of one paint: a spot of the picture
            a = (v & 0xFFFF) * 2654435761 % 4294967296
            b = (a ^ (a >> 13)) * 1597334677 % 4294967296
            x, y = (a / 4294967296.0 * 2 - 1) * 0.8 * lim, (b / 4294967296.0 * 2 - 1) * 0.8 * lim
        else:
            x, y = (v & 0xFFFF) / 65535 * 2 * w - w, (v >> 16) / 65535 * 2 * w - w
        i, j = int(np.floor(x / px + cx)) % (2 * W), int(np.floor(y / px + cy)) % (2 * H)
        i, j = i if i < W else 2 * W - 1 - i, j if j < H else 2 * H - 1 - j
        d[q], t[q] = dabs[j, i], levs[j, i]


@njit(parallel=True, cache=True)
def _picture_shares(x, y, px, cx, cy, dabs, levs, A, B, out):
    """Pigment shares at the places x, y, between the four nearest pixels."""
    H, W = dabs.shape
    for q in prange(x.size):
        fx, fy = x[q] / px + cx - 0.5, y[q] / px + cy - 0.5
        i, j = int(np.floor(fx)), int(np.floor(fy))
        u, v = fx - i, fy - j
        for n in range(4):
            a, b = i + (n & 1), j + (n >> 1)
            f = (u if n & 1 else 1 - u) * (v if n >> 1 else 1 - v)
            a, b = a % (2 * W), b % (2 * H)              # past its edges the picture runs back, mirrored
            a, b = a if a < W else 2 * W - 1 - a, b if b < H else 2 * H - 1 - b
            d, t = dabs[b, a], levs[b, a] / 255.0
            for k in range(A.shape[1]):
                out[q, k] += f * ((1 - t) * A[d, k] + t * B[d, k])


class PictureDabs:
    """The palette with the picture on it, where PaintedDabs has dabs."""

    def __init__(self, pic, lim, size, width_mm=None, at_mm=None):
        self.A, self.B, self.lim = pic.A, pic.B, float(lim)
        self.pic, H, W = pic, *pic.dab.shape
        self.px = (width_mm or pic.spec.get("palette_mm", size / MM)) * MM / max(H, W)
        x, y = at_mm or pic.spec.get("palette_at_mm", [0.0, 0.0])         # where its middle lies, from the palette's
        self.cx, self.cy = 0.5 * W - x * MM / self.px, 0.5 * H - y * MM / self.px

    def codes(self, src):
        dab, lev = np.empty(src.shape, np.uint8), np.empty(src.shape, np.uint8)
        _picture_codes(src, 1.25 * self.lim, self.px, self.cx, self.cy, self.pic.dab, self.pic.lev, self.lim, dab, lev)
        return dab, lev


class PictureGround:
    """The picture as the wet film on a canvas L wide: pigment shares at any place."""

    speckle = None

    def __init__(self, pic, L):
        self.pic, (H, W) = pic, pic.dab.shape
        w = pic.spec.get("ground_mm", max(L, L * W / H) / MM) * MM
        self.px = w / W
        x, y = pic.spec.get("ground_at_mm", [0.5 * L / MM, 0.5 * L / MM])
        self.cx, self.cy = 0.5 * W - x * MM / self.px, 0.5 * H - y * MM / self.px

    def __call__(self, X, Y):
        X, Y = np.broadcast_arrays(np.asarray(X, float), np.asarray(Y, float))
        out = np.zeros((X.size, self.pic.A.shape[1]))
        _picture_shares(X.ravel(), Y.ravel(), self.px, self.cx, self.cy, self.pic.dab, self.pic.lev,
                        self.pic.A, self.pic.B, out)
        return np.moveaxis(out.reshape(X.shape + (-1,)), -1, 0)
