"""
Paint made of particles (round 13).

Up to round 12 every line in a blob was one pure ink: flat, bright, with a crisp
border, which looked like polished lacquer.  Real paint is a suspension.  What the eye
reads as slate or tan is black, white, brown and blue particles side by side, and where
their numbers change from place to place, the colour does.  Three parts:

  mixing    the dabs on the palette are *paints*: mixes of a few pigments (the scene's
            inks), given in [paints].  A dab isn't mixed evenly.  Its recipe drifts
            toward that of a related paint from one side to the other, with blotches
            (PaintedDabs).  The knife draws that out into graded, streaky bands, because
            every spot of a blob knows where on the palette it came from (formation.py:
            a blob keeps places, not colours).  So a finished flow can be painted again
            with other paints.  The ground's inks can be paints too (PaintedGround).

  blending  fine pigment has wandered off the lines it was mixed into, further where the
            paint was worked harder.  Some stretches keep their hairlines, others are
            soft gradients (BlobPaint).

  grain     a share of each pigment is coarse: clumps and grains big enough to see.
            That share is drawn as the particles it consists of (Grains), each one a
            single pigment, so many to a spot that they cover the area its share of the
            mix says (Delesse's principle: on a flat cut through a random mixture, areas
            are as volumes).  A pigment that is all coarse doesn't tint the paint it
            sits in: a bright red with bronze and blue particles stays a bright red.
            In sheared paint particles bump each other off course, a random walk that is
            longer the bigger they are, so soft borders are made of particles that
            strayed.  The fine rest is a smooth colour, with the noise of counting clumps
            too small to see one by one.

Lengths are metres unless a name says otherwise.
"""
import dataclasses
import os
import tomllib

import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter

from .formation import ONE_DROP, _spot
from .lookup import blur

MM, UM = 1e-3, 1e-6


def _g(name):
    from .materials import GLOBAL
    return GLOBAL[name].value


# ----------------------------------------------------------------------------
# recipes
# ----------------------------------------------------------------------------


def recipe_table(paints, pigments):
    """[paints] as an array (paint, pigment) of shares summing to 1, and the paints'
    names.  A pigment is also a paint: itself, unmixed."""
    names, rows = list(pigments), list(np.eye(len(pigments)))
    for n, mix in (paints or {}).items():
        r = np.zeros(len(pigments))
        for p, v in mix.items():
            if p not in pigments:
                raise SystemExit(f"[paints] {n}: no pigment {p!r} in [inks]")
            r[pigments.index(p)] = float(v)
        if not r.sum() > 0:
            raise SystemExit(f"[paints] {n}: an empty recipe")
        if n in names:
            rows[names.index(n)] = r / r.sum()
        else:
            names.append(n)
            rows.append(r / r.sum())
    return names, np.array(rows)


def toned(spec, names, recipes, light):
    """The [palette] with its paints' weights shifted by `tone`: -1 mostly the dark ones, 1
    mostly the light ones (light: lightness of each pigment, 0 to 1)."""
    t = float(spec.get("tone", 0.0))
    if t == 0.0 or any(n not in names for n in spec["paints"]):      # (PaintedDabs says which is missing)
        return spec
    L = np.array([recipes[names.index(n)] @ np.asarray(light, float) for n in spec["paints"]])
    w = np.array(spec.get("weights") or [1.0] * len(L), float)
    return dict(spec, weights=(w * np.exp(4.0 * t * (L - np.average(L, weights=w)))).tolist())


class _Noise:
    """Periodic smooth noise on a square of side `size`, unit std: a coarse one and one
    `ratio` times finer, `fine` times as strong."""

    def __init__(self, size, scale, rng, n=512, fine=0.5, ratio=4.0):
        from .scene import smooth_noise2d
        a = smooth_noise2d(n, scale / size * n, rng)
        if fine > 0:
            a = a + fine * smooth_noise2d(n, max(scale / ratio / size * n, 0.8), rng)
        self.v = (a / a.std()).astype(np.float32)
        self.size = float(size)

    def __call__(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        return _wrap_many(self.v, self.size, np.ascontiguousarray(x).ravel(),
                          np.ascontiguousarray(y).ravel()).reshape(x.shape)


@njit(cache=True, fastmath=True, inline="always")
def _wrap(v, size, x, y):
    n = v.shape[0]
    fx, fy = x / size * n, y / size * n
    i, j = int(np.floor(fx)), int(np.floor(fy))
    u, w = fx - i, fy - j
    i0, j0 = i % n, j % n
    i1, j1 = (i0 + 1) % n, (j0 + 1) % n
    return (1 - w) * ((1 - u) * v[j0, i0] + u * v[j0, i1]) + w * ((1 - u) * v[j1, i0] + u * v[j1, i1])


@njit(parallel=True, cache=True, fastmath=True)
def _wrap_many(v, size, x, y):
    out = np.empty(x.size)
    for m in prange(x.size):
        out[m] = _wrap(v, size, x[m], y[m])
    return out


# ----------------------------------------------------------------------------
# the palette
# ----------------------------------------------------------------------------


@njit(cache=True)
def _dabs_near(dx_, dy_, dr2, w):
    """For each of 128 x 128 cells of the palette, the dabs that can be the nearest somewhere in
    it, in order: cell c has which[at[c]:at[c + 1]]."""
    M, G = dx_.size, 128
    at, which = np.zeros(G * G + 1, np.int64), np.empty(G * G * M, np.uint8)
    e = np.empty((G, 2))                             # where the cells begin and end (512 steps of 1 / 65535 each)
    for i in range(G):
        e[i, 0], e[i, 1] = (i * 512) / 65535 * 2 * w - w, (i * 512 + 511) / 65535 * 2 * w - w
    lo, n = np.empty(M), 0
    for j in range(G):
        for i in range(G):
            most = 1e30
            for a in range(M):
                u, v = max(e[i, 0] - dx_[a], 0.0, dx_[a] - e[i, 1]), max(e[j, 0] - dy_[a], 0.0, dy_[a] - e[j, 1])
                lo[a] = u * u + v * v - dr2[a]
                u, v = max(e[i, 1] - dx_[a], dx_[a] - e[i, 0]), max(e[j, 1] - dy_[a], dy_[a] - e[j, 0])
                most = min(most, u * u + v * v - dr2[a])
            for a in range(M):
                if lo[a] <= most + 1e-9 * w * w:
                    which[n] = a
                    n += 1
            at[j * G + i + 1] = n
    return at, which[:n].copy()


@njit(parallel=True, cache=True, fastmath=True)
def _dab_codes(src, w, dx_, dy_, dr2, gx, gy, off, blotch, noise, size, at, which, dab, lev):
    s, d, t = src.ravel(), dab.ravel(), lev.ravel()
    M = dx_.size
    for q in prange(s.size):
        v = int(s[q])
        if v >= ONE_DROP:                            # a small drop of one dab's paint
            d[q] = (v & 63) % M
            t[q] = ((v >> 6) & 1023) * 97 % 256
            continue
        x, y = (v & 0xFFFF) / 65535 * 2 * w - w, (v >> 16) / 65535 * 2 * w - w
        c = (v >> 25) * 128 + ((v & 0xFFFF) >> 9)
        m = int(which[at[c]])
        if at[c + 1] - at[c] > 1:
            best = 1e30
            for k in range(at[c], at[c + 1]):
                a = int(which[k])
                r2 = (x - dx_[a]) ** 2 + (y - dy_[a]) ** 2 - dr2[a]
                if r2 < best:
                    best, m = r2, a
        z = off[m] + gx[m] * (x - dx_[m]) + gy[m] * (y - dy_[m]) + blotch * _wrap(noise, size, x, y)
        d[q] = m
        t[q] = int(min(max(z, 0.0), 1.0) * 255 + 0.5)


class PaintedDabs:
    """What colour each place on the unstirred palette has.

    spec: the scene's [palette].  `paints` is a chain of related paints, `weights` how much
    of each; they are laid so that neighbours on the palette are mostly neighbours in the
    chain (`shuffle`: how loosely), and each dab's recipe drifts `drift` of the way to a
    neighbour in the chain (with probability `leap`: to any other paint) from one side of
    it to the other, with blotches (`blotch`, std; `blotch_mm`, size).  `accents` are paints
    in `accent_dabs` smaller dabs (`accent_size` of the others' radius) put in between, that
    drift less (`accent_drift`).  `uneven`: how much the dabs of one paint differ (std)."""

    def __init__(self, spec, names, recipes, lim, size, seed):
        rng = np.random.default_rng([int(seed), 1302])

        def index(n):
            if n not in names:
                raise SystemExit(f"[palette] no paint {n!r}: neither in [paints] nor in [inks]")
            return names.index(n)
        chain = [index(n) for n in spec["paints"]]
        w = np.array(spec.get("weights") or [1.0] * len(chain), float)
        if len(w) != len(chain):
            raise SystemExit("[palette] weights: one number per paint")
        w = w / w.sum()
        acc = [index(n) for n in spec.get("accents", [])]
        aw = np.array(spec.get("accent_weights") or [1.0] * len(acc), float)
        if len(aw) != len(acc):
            raise SystemExit("[palette] accent_weights: one number per accent")
        na = int(spec.get("accent_dabs", len(acc))) if acc else 0
        n = int(spec.get("dabs", 28))
        half, r0 = 0.5 * size, size / np.sqrt(np.pi * n)
        pts = []                                     # spread evenly, as in formation.Palette
        for i in range(n + na):
            c = rng.uniform(-half, half, (24, 2))
            d = np.full(24, np.inf) if not pts else np.min(
                np.linalg.norm(c[:, None] - np.array(pts)[None], axis=2), axis=1)
            pts.append(c[int(np.argmax(d))])
        pts = np.array(pts)
        pick = rng.permutation(n + na)
        ia, ic = pick[:na], pick[na:]
        # the chain's paints in the order of a smooth field over the palette, a little shuffled
        a = rng.uniform(0, 2 * np.pi, 3)
        q = pts[ic] / size * 2 * np.pi
        f = np.sin(q[:, 0] * 0.8 + a[0]) + np.sin(q[:, 1] * 0.8 + a[1]) + 0.6 * np.sin(q[:, 0] + q[:, 1] + a[2])
        f = f / f.std() + float(spec.get("shuffle", 0.6)) * rng.normal(size=n)
        rank = np.empty(n)
        rank[np.argsort(f)] = (np.arange(n) + 0.5) / n
        kind = np.searchsorted(np.cumsum(w), rank, side="right").clip(0, len(chain) - 1)
        paint, partner = np.empty(n + na, int), np.empty(n + na, int)
        r2, drift = np.empty(n + na), np.empty(n + na)
        for m, i in enumerate(ic):
            k = int(kind[m])
            step = 1 if k == 0 else (-1 if k == len(chain) - 1 else int(rng.choice([-1, 1])))
            if rng.uniform() < spec.get("leap", 0.15):   # now and then toward a far relation
                step = int(rng.integers(0, len(chain))) - k or step
            paint[i], partner[i] = chain[k], chain[int(np.clip(k + step, 0, len(chain) - 1))]
            r2[i] = (r0 * rng.uniform(0.7, 1.3)) ** 2
            drift[i] = spec.get("drift", _g("dab_drift"))
        for m, i in enumerate(ia):
            every = m < len(acc) and not spec.get("accent_weights")     # each accent once, first
            paint[i] = acc[m] if every else acc[int(rng.choice(len(acc), p=aw / aw.sum()))]
            partner[i] = chain[int(rng.integers(len(chain)))]
            r2[i] = (r0 * rng.uniform(0.5, 1.0) * float(spec.get("accent_size", 0.6))) ** 2 - (0.6 * r0) ** 2
            drift[i] = spec.get("accent_drift", 0.35)
        self.x, self.y, self.r2 = pts[:, 0].copy(), pts[:, 1].copy(), r2
        self.paint, self.partner = paint, partner
        self.A, self.B = np.asarray(recipes, float)[paint], np.asarray(recipes, float)[partner]
        # across a dab about one spacing wide the recipe goes `drift` of the way
        a = rng.uniform(0, 2 * np.pi, n + na)
        rad = 0.5 * size / np.sqrt((n + na) / np.pi)
        self.gx, self.gy = 0.5 * drift * np.cos(a) / rad, 0.5 * drift * np.sin(a) / rad
        self.off = np.clip(0.5 * drift + rng.normal(0, spec.get("uneven", 0.1), n + na), 0.0, 1.0)
        self.blotch = float(spec.get("blotch", _g("dab_blotch")))
        self.lim = float(lim)
        self.noise = _Noise(16 * MM, spec.get("blotch_mm", 1.2) * MM, rng)

    def codes(self, src):
        """For places on the palette: which dab, and how far its recipe has drifted (0..255)."""
        dab, lev = np.empty(src.shape, np.uint8), np.empty(src.shape, np.uint8)
        w = 1.25 * self.lim
        _dab_codes(src, w, self.x, self.y, self.r2, self.gx, self.gy, self.off, self.blotch,
                   self.noise.v, self.noise.size, *_dabs_near(self.x, self.y, self.r2, w), dab, lev)
        return dab, lev

    def flat(self, n=400, half=None):
        """The palette before the knife touches it, as pigment shares (K, n, n)."""
        h = 0.5 * self.lim / 0.72 if half is None else half
        v = ((np.arange(n) + 0.5) / n * 2 - 1) * h
        w = 1.25 * self.lim
        X, Y = np.meshgrid(v, v)
        src = ((((Y + w) / (2 * w) * 65535).astype(np.uint32) << 16) | ((X + w) / (2 * w) * 65535).astype(np.uint32))
        d, t = self.codes(src)
        t = (t / 255.0)[..., None]
        return np.moveaxis((1 - t) * self.A[d] + t * self.B[d], -1, 0)


# ----------------------------------------------------------------------------
# a blob's colours
# ----------------------------------------------------------------------------


@njit(parallel=True, cache=True, fastmath=True)
def _look_painted(dab, lev, sdab, slev, x, y, z, A, B):
    """formation._lookup for painted dabs: pigment shares at x, y in -1..1, z in 0..1."""
    nz, n, _ = dab.shape
    N = sdab.shape[0]
    r = N // n
    M, K = A.shape
    out = np.zeros((K, x.size))
    P, block = x.size, 2048
    for b in prange((P + block - 1) // block):
        wa, wb = np.zeros(M), np.zeros(M)
        for m in range(b * block, min((b + 1) * block, P)):
            wa[:] = 0.0
            wb[:] = 0.0
            tot = 0.0
            l = min(int(z[m] * nz), nz - 1)
            if l == nz - 1:
                gx = min(max((x[m] + 1) * 0.5, 0.0), 1.0) * N
                gy = min(max((y[m] + 1) * 0.5, 0.0), 1.0) * N
                for J in range(max(int(gy) - r - 1, 0), min(int(gy) + r + 1, N)):
                    for I in range(max(int(gx) - r - 1, 0), min(int(gx) + r + 1, N)):
                        px, py = _spot(I, J)
                        f = max(1.0 - abs(px - gx) / r, 0.0) * max(1.0 - abs(py - gy) / r, 0.0)
                        if f <= 0.0:
                            continue
                        d, t = sdab[J, I], slev[J, I] / 255.0
                        wa[d] += f * (1.0 - t)
                        wb[d] += f * t
                        tot += f
            else:
                fx = min(max((x[m] + 1) * 0.5 * n - 0.5, 0.0), n - 1.001)
                fy = min(max((y[m] + 1) * 0.5 * n - 0.5, 0.0), n - 1.001)
                i, j = int(fx), int(fy)
                u, w = fx - i, fy - j
                for q in range(2):
                    for p in range(2):
                        f = (u if p else 1 - u) * (w if q else 1 - w)
                        d, t = dab[l, j + q, i + p], lev[l, j + q, i + p] / 255.0
                        wa[d] += f * (1.0 - t)
                        wb[d] += f * t
                tot = 1.0
            for d in range(M):
                if wa[d] + wb[d] > 0.0:
                    for k in range(K):
                        out[k, m] += (wa[d] * A[d, k] + wb[d] * B[d, k]) / tot
    return out


@njit(parallel=True, cache=True, fastmath=True)
def _skin_image(sdab, slev, n, A, B, step):
    """The skin's pigment shares averaged over step x step columns: (K, n', n')."""
    r = sdab.shape[0] // n * step
    m = n // step
    K = A.shape[1]
    out = np.zeros((K, m, m), np.float32)
    for j in prange(m):
        for i in range(m):
            for b in range(j * r, (j + 1) * r):
                for a in range(i * r, (i + 1) * r):
                    d, t = sdab[b, a], slev[b, a] / 255.0
                    for k in range(K):
                        out[k, j, i] += (1.0 - t) * A[d, k] + t * B[d, k]
            for k in range(K):
                out[k, j, i] /= r * r
    return out


@njit(cache=True, fastmath=True, inline="always")
def _from_image(img, k, x, y):
    """Bilinear value of channel k at x, y in -1..1."""
    n = img.shape[1]
    fx = min(max((x + 1) * 0.5 * n - 0.5, 0.0), n - 1.001)
    fy = min(max((y + 1) * 0.5 * n - 0.5, 0.0), n - 1.001)
    i, j = int(fx), int(fy)
    u, w = fx - i, fy - j
    return (1 - w) * ((1 - u) * img[k, j, i] + u * img[k, j, i + 1]) \
        + w * ((1 - u) * img[k, j + 1, i] + u * img[k, j + 1, i + 1])


@njit(parallel=True, cache=True, fastmath=True)
def _blend_in(out, x, y, lev, has, L1, L2, L3):
    """Where the paint is blended (lev > 0), take its colour from the blurred skins, one
    step of blur per whole number, in between by proportion.  has: the pigments they hold."""
    for m in prange(x.size):
        t = lev[m]
        if t <= 0.0:
            continue
        for k in range(has.size):
            if t <= 1.0:
                a, b, f = out[has[k], m], _from_image(L1, k, x[m], y[m]), t
            elif t <= 2.0:
                a, b, f = _from_image(L1, k, x[m], y[m]), _from_image(L2, k, x[m], y[m]), t - 1.0
            else:
                a, b, f = _from_image(L2, k, x[m], y[m]), _from_image(L3, k, x[m], y[m]), min(t - 2.0, 1.0)
            out[has[k], m] = (1.0 - f) * a + f * b


class BlobPaint:
    """A formed blob's colours, looked up through its places on the palette.

    Fine pigment has wandered off the lines it was mixed into, by a distance that depends
    on how hard the paint was worked there: `blend_um` is its median, `blend_patchy` the
    spread from place to place (std of ln), over patches `blend_patch_mm` across."""

    WIDTHS = (14e-6, 42e-6, 126e-6)                  # the blurred skins kept (std of the blur, m)

    def __init__(self, dabs, spec=None, seed=1):
        spec = spec or {}
        self.dabs = dabs
        self.blend = float(spec.get("blend_um", _g("fine_blend") / UM)) * UM
        self.patchy = float(spec.get("blend_patchy", _g("fine_blend_patchy")))
        self.patch, self.seed = float(spec.get("blend_patch_mm", 0.6)) * MM, int(seed)
        self.ready = False

    def __getstate__(self):                          # what can be worked out again isn't saved
        return dict(dabs=self.dabs, blend=self.blend, patchy=self.patchy, patch=self.patch, seed=self.seed, ready=False)

    def prepare(self, blob):
        n = blob.idx.shape[1]                        # (its places are kept squeezed, see packed.py)
        self.dab, self.lev = self.dabs.codes(np.asarray(blob.idx))
        self.sdab, self.slev = self.dabs.codes(np.asarray(blob.skin))
        self.half = blob.half
        if self.blend > 0:
            self.soft = []                           # only the pigments that are in it: self.has
            self.has = np.flatnonzero((self.dabs.A > 0).any(0) | (self.dabs.B > 0).any(0))
            A, B = np.ascontiguousarray(self.dabs.A[:, self.has]), np.ascontiguousarray(self.dabs.B[:, self.has])
            for w, step in zip(self.WIDTHS, (1, 2, 4)):
                a = _skin_image(self.sdab, self.slev, n, A, B, step)
                s = w / (2 * blob.half / a.shape[1])
                for v in a:
                    if v.max() > 0:
                        blur(v, s)
                self.soft.append(a)
            rng = np.random.default_rng([self.seed, 1304])
            self.field = _Noise(24 * MM, self.patch, rng, n=768)
            self.at = rng.uniform(0, 24 * MM, 2)
        self.ready = True

    def forget(self):
        """Let go of what `prepare` worked out: the next look works it out again."""
        self.ready = False
        for k in ("dab", "lev", "sdab", "slev", "soft", "has", "field"):
            self.__dict__.pop(k, None)

    def look(self, blob, x, y, z):
        if not self.ready:
            self.prepare(blob)
        x, y, z = (np.ascontiguousarray(v, float) for v in (x, y, z))
        out = _look_painted(self.dab, self.lev, self.sdab, self.slev, x, y, z, self.dabs.A, self.dabs.B)
        if self.blend > 0:
            w = self.blend * np.exp(self.patchy * self.field(x * self.half + self.at[0], y * self.half + self.at[1]))
            lev = np.log(np.maximum(w, 1e-9) / self.WIDTHS[0]) / np.log(3.0) + 1.0
            _blend_in(out, x, y, np.where(z >= 1.0 - 1e-6, np.clip(lev, 0.0, 3.0), 0.0), self.has, *self.soft)
        return out


# ----------------------------------------------------------------------------
# the ground
# ----------------------------------------------------------------------------


class PaintedGround:
    """A ground pattern over paints, turned into pigments: each paint's recipe drifts
    toward its neighbour's in the ground's ramp by a smooth field (`drift` at most,
    `scale` across)."""

    speckle = None

    def __init__(self, pattern, recipes, ramp, rng, L, drift=0.5, scale=1.5e-3):
        self.pattern, self.R = pattern, np.asarray(recipes, float)
        self.partner = np.arange(len(self.R))
        for i, k in enumerate(ramp):
            self.partner[k] = ramp[i + 1] if i + 1 < len(ramp) else ramp[i - 1]
        self.drift = float(drift)
        self.noise = _Noise(L, scale, rng)

    def __call__(self, X, Y):
        w = self.pattern(X, Y)[:len(self.R)]
        t = self.drift * (0.5 + 0.5 * np.clip(self.noise(X, Y), -1, 1))
        has = [k for k in range(len(w)) if w[k].any()]       # the ground holds only some of a set's paints
        w = w[has]
        return np.tensordot(self.R[has], w * (1.0 - t), axes=(0, 0)) \
            + np.tensordot(self.R[self.partner[has]], w * t, axes=(0, 0))


# ----------------------------------------------------------------------------
# grain
# ----------------------------------------------------------------------------


@njit(cache=True, inline="always")
def _mix64(z):
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache=True, inline="always")
def _seeded(i, j, seed):
    return (np.uint64(np.int64(i)) * np.uint64(0x9E3779B97F4A7C15)) ^ \
           (np.uint64(np.int64(j)) * np.uint64(0xC2B2AE3D27D4EB4F)) ^ \
           (np.uint64(seed) * np.uint64(0x165667B19E3779F9))


@njit(cache=True)
def _leaves(i0, i1, j0, j1, cell, mean, seed, d_lo, d_hi):
    """Grains of one size class that could lie in cells i0:i1, j0:j1: a Poisson number
    (`mean`) in every cell, each at random in it.  The same cell always gives the same
    grains, whatever the tile, in the same order.  Rows: x, y, diameter, aspect, angle,
    luck, which, depth, and two unit normals."""
    inc = np.uint64(0x9E3779B97F4A7C15)
    cap = int((i1 - i0) * (j1 - j0) * mean * 1.25 + 400)
    out = np.empty((cap, 10))
    n = 0
    u = np.empty(10)
    top = 1.0 / 9007199254740992.0
    ratio = np.log(d_hi / d_lo)
    for j in range(j0, j1):
        for i in range(i0, i1):
            h = _seeded(i, j, seed)
            h += inc
            v = float(_mix64(h) >> np.uint64(11)) * top
            p = np.exp(-mean)
            c, m = p, 0
            while v > c and m < 40:
                m += 1
                p *= mean / m
                c += p
            for q in range(m):
                if n == cap:
                    return out[:n]
                for a in range(10):
                    h += inc
                    u[a] = float(_mix64(h) >> np.uint64(11)) * top
                out[n, 0] = (i + u[0]) * cell
                out[n, 1] = (j + u[1]) * cell
                out[n, 2] = d_lo * np.exp(u[2] * ratio)
                out[n, 3] = 1.0 + 0.9 * u[3] * u[3]
                out[n, 4] = np.pi * u[4]
                out[n, 5], out[n, 6], out[n, 7] = u[5], u[6], u[7]
                g = np.sqrt(-2.0 * np.log(1.0 - u[8] + 1e-300))
                out[n, 8], out[n, 9] = g * np.cos(2 * np.pi * u[9]), g * np.sin(2 * np.pi * u[9])
                n += 1
    return out[:n]


@njit(cache=True, fastmath=True)
def _paint_grains(G, A, x, y, d, asp, ang, alpha, k, x0, y0, px):
    """Lay grains down one after another: G (K, ny, nx) collects the pigments' cover, A
    the grains' cover in all."""
    K, ny, nx = G.shape
    for m in range(x.size):
        r = 0.5 * d[m]
        a, b = r * np.sqrt(asp[m]), r / np.sqrt(asp[m])
        ca, sa = np.cos(ang[m]), np.sin(ang[m])
        fx, fy = (x[m] - x0) / px, (y[m] - y0) / px          # in pixels from the first pixel's centre
        R = a / px + 1.0
        i0, i1 = max(int(np.ceil(fx - R)), 0), min(int(np.floor(fx + R)), nx - 1)
        j0, j1 = max(int(np.ceil(fy - R)), 0), min(int(np.floor(fy + R)), ny - 1)
        small = min(1.0, np.pi * a * b / (px * px))          # less than a pixel: it fills part of one
        aa, bb = max(a / px, 0.56), max(b / px, 0.56)
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                u, v = i - fx, j - fy
                p, q = (u * ca + v * sa) / aa, (-u * sa + v * ca) / bb
                s = np.sqrt(p * p + q * q)
                c = min(max((1.0 - s) * min(aa, bb) + 0.5, 0.0), 1.0) * alpha[m] * small
                if c <= 0.0:
                    continue
                for w in range(K):
                    G[w, j, i] *= 1.0 - c
                G[k[m], j, i] += c
                A[j, i] += c * (1.0 - A[j, i])


@njit(parallel=True, cache=True, fastmath=True)
def _count_noise(c, lam, i0, j0, seed):
    """Fine clumps, too small to see one by one: a pixel holds only so many of each
    pigment (`lam` times its share, on average), give or take the root of the number."""
    K, ny, nx = c.shape
    inc = np.uint64(0x9E3779B97F4A7C15)
    top = 1.0 / 9007199254740992.0
    for j in prange(ny):
        g = np.empty(K + 1)
        for i in range(nx):
            h = _seeded(i + i0, j + j0, seed)
            for a in range(0, K, 2):
                h += inc
                u = float(_mix64(h) >> np.uint64(11)) * top
                h += inc
                v = float(_mix64(h) >> np.uint64(11)) * top
                r = np.sqrt(-2.0 * np.log(1.0 - u + 1e-300))
                g[a], g[a + 1] = r * np.cos(2 * np.pi * v), r * np.sin(2 * np.pi * v)
            t = 0.0
            for k in range(K):
                f = c[k, j, i]
                f = max(f + np.sqrt(max(f, 0.0) / lam) * g[k], 0.0)
                c[k, j, i] = f
                t += f
            t = max(t, 1e-9)
            for k in range(K):
                c[k, j, i] /= t


class Grains:
    """Which share of each pigment is coarse, and in which sizes: what the renderer needs to
    draw a mix as particles (MacroRenderer._as_particles).  spec: the scene's [particles].
    Per pigment a table with

      coarse     the share drawn as particles (1: it never tints the paint it is in)
      size_um    smallest and largest diameter
      tilt       0: equal area in every octave of size; > 0: more of it in the small ones

    and for all of them

      stray_um, stray_patchy, stray_patch_mm   how far a 10 um particle has strayed from where
                 it was mixed (rms; others in proportion to their size), its spread from place
                 to place (std of ln) and the size of the patches
      patchy, patch_mm   they lie denser in some places than in others: spread (std of ln) of
                 their number, size of the patches
      buried     particles just under the surface show less: the most they lose
      floc_um    diameter of the fine clumps (0: no counting noise)
      seen_um    depth of paint one sees into
      glow_um    how far light wanders sideways in the paint before it comes out (std): it
                 softens the fine clumps"""

    CLASSES = (5.0, 8.0, 13.0, 21.0, 34.0, 55.0, 90.0, 150.0)    # edges of the size classes, um

    def __init__(self, spec, pigments, L, seed=1):
        K = len(pigments)
        E = np.array(self.CLASSES)
        self.share = np.zeros((K, len(E) - 1))
        for n, g in spec.items():
            if not isinstance(g, dict):
                continue
            if n not in pigments:
                raise SystemExit(f"[particles] no pigment {n!r} in [inks]")
            lo, hi = (float(v) for v in g.get("size_um", [6.0, 24.0]))
            t = float(g.get("tilt", 0.6))
            a, b = np.clip(E[:-1], lo, hi), np.clip(E[1:], lo, hi)
            w = np.log(np.maximum(b / a, 1.0)) * np.sqrt(np.maximum(a * b, 1e-9)) ** -t
            if w.sum() > 0:
                self.share[pigments.index(n)] = min(float(g.get("coarse", 0.1)), 1.0) * w / w.sum()

        def get(k, name, unit=1.0):
            return float(spec.get(k, _g(name) / unit)) * unit
        self.stray, self.stray_patchy = get("stray_um", "particle_stray", UM), get("stray_patchy", "particle_stray_patchy")
        self.patchy = get("patchy", "particle_patchy")
        self.buried = get("buried", "particle_buried")
        self.floc, self.seen = get("floc_um", "floc_size", UM), get("seen_um", "paint_seen_depth", UM)
        self.glow = get("glow_um", "paint_light_spread", UM)
        self.seed = int(spec.get("seed", seed))
        self.crowd = _Noise(L, spec.get("patch_mm", 0.9) * MM, np.random.default_rng([self.seed, 1305]))
        self.shaken = _Noise(L, spec.get("stray_patch_mm", 1.2) * MM, np.random.default_rng([self.seed, 1301]))

    def __bool__(self):
        return bool(self.share.any() or self.floc > 0)

    def strayed(self, x, y, d, g1, g2):
        """How far particles of diameter d at x, y are from where they were mixed."""
        q = self.stray_patchy
        s = self.stray * (d / 10e-6) * np.exp(q * self.shaken(x, y) - 0.5 * q * q)
        return s * g1, s * g2

    def over(self, c, look, X0, Y0, px, first):
        """The mix c (K, ny, nx) of a tile drawn as particles.  look(x, y, dx, dy): the mix at
        canvas positions x, y with the material shifted by dx, dy.  X0, Y0: the first pixel's
        centre (m); first: its whole-number place in the print.  Returns the new mix, the
        grains' pigments and their cover."""
        K, ny, nx = c.shape
        G, A = np.zeros((K, ny, nx)), np.zeros((ny, nx))
        beta = 1.0 - 0.5 * self.buried                       # mean cover of a grain, by its depth
        E = np.array(self.CLASSES) * UM
        share = np.where(E[1:] < 0.7 * px, 0.0, self.share)  # too small to see at this scale: with the fine ones

        def uneven(z):
            return np.exp(self.patchy * z - 0.5 * self.patchy ** 2)
        for q in range(share.shape[1] - 1, -1, -1):          # the big ones first, the small ones on them
            w = share[:, q]
            if not w.any():
                continue
            lo, hi = E[q], E[q + 1]
            area = np.pi / 4 * (hi * hi - lo * lo) / (2 * np.log(hi / lo))      # mean, log-uniform sizes
            most = (w / np.maximum(1.0 - share[:, :q].sum(1), 1e-6)).max() * uneven(1.6)  # all they can cover
            pile = -np.log1p(-min(most, 0.95))               # grains over a point, if all are laid
            cell = np.sqrt(4.0 * area / pile)                # about 4 grains to a cell
            m = 0.7 * hi
            i0, i1 = int(np.floor((X0 - m) / cell)), int(np.floor((X0 + nx * px + m) / cell)) + 1
            j0, j1 = int(np.floor((Y0 - m) / cell)), int(np.floor((Y0 + ny * px + m) / cell)) + 1
            g = _leaves(i0, i1, j0, j1, cell, 4.0, 7919 * self.seed + q, lo, hi)
            if not len(g):
                continue
            x, y, d = g[:, 0], g[:, 1], g[:, 2]
            dx, dy = self.strayed(x, y, d, g[:, 8], g[:, 9])
            f = look(x, y, dx, dy)                           # what was mixed there: (K, n)
            now = f * w[:, None]
            tot = now.sum(0)
            under = 1.0 - np.tensordot(share[:, :q].sum(1), f, axes=(0, 0))     # left by the smaller ones on top
            p = np.clip(tot / np.maximum(under, 1e-6) * uneven(self.crowd(x, y)), 0.0, 0.95)
            keep = g[:, 5] < -np.log1p(-p) / pile
            if not keep.any():
                continue
            cum = np.cumsum(now[:, keep], axis=0) / np.maximum(tot[keep], 1e-12)
            k = np.minimum((cum < g[keep, 6][None]).sum(0), K - 1)
            _paint_grains(G, A, x[keep], y[keep], d[keep], g[keep, 3], g[keep, 4],
                          1.0 - self.buried * g[keep, 7], k.astype(np.int64), X0, Y0, px)
        # the rest: the fine share of every pigment, with its counting noise
        rest = c * (1.0 - beta * share.sum(1))[:, None, None] + 1e-6 * c
        rest /= np.maximum(rest.sum(0, keepdims=True), 1e-12)
        if self.floc > 0:
            lam = px * px * max(self.seen, self.floc) / (np.pi / 6 * self.floc ** 3)
            loud = np.ascontiguousarray(rest.copy())
            _count_noise(loud, lam, first[0], first[1], 7919 * self.seed + 77)
            if self.glow > 0:
                loud = np.stack([gaussian_filter(a - b, self.glow / px, mode="nearest", truncate=3.0) if b.max() > 1e-4
                                 else a - b for a, b in zip(loud, rest)]) + rest
                loud = np.maximum(loud, 0.0)
                loud /= np.maximum(loud.sum(0, keepdims=True), 1e-12)
            rest = loud
        return rest * (1.0 - A)[None] + G, G, A


# ----------------------------------------------------------------------------
# from a scene file
# ----------------------------------------------------------------------------


def merged(a, b):
    """Table a with the entries of b put in or changed, tables within tables too."""
    out = dict(a)
    for k, v in b.items():
        out[k] = merged(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return out


def load_set(path):
    """A paint set (scenes/paints/*.toml): pigments [inks], mixes [paints], what is laid on
    the palette [palette], the ground's colours [base], [particles], and a few [render]
    settings.  like = "other.toml": that set, changed by what is listed (a paint of the same
    name replaces the other's recipe, it isn't mixed with it)."""
    with open(path, "rb") as fh:
        d = tomllib.load(fh)
    if "like" in d:
        first = load_set(os.path.join(os.path.dirname(path), d.pop("like")))
        paints = {**first.get("paints", {}), **d.get("paints", {})}
        d = dict(merged(first, d), paints=paints)
    return d


def dressed(render, look):
    """A scene's [render] with a paint set's on top.  The set's exposure_times multiplies the
    scene's exposure: a set of dark paints wants less light than one of bright paints,
    whatever the lamp."""
    look = dict(look)
    times = float(look.pop("exposure_times", 1.0))
    out = merged({k: v for k, v in render.items() if k != "grains"}, look)
    if "exposure" not in look:
        out["exposure"] = render.get("exposure", 1.0) * times
    return out


def _stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def use_set(cfg, s, name=""):
    """Paint a scene with a paint set.  The scene keeps its layout: its drips, how the knife
    stirred the palette ([palette]) and how the ground's bands run ([base]); the set brings
    the colours of both.  In place of the scene's [inks] come the set's pigments."""
    own = cfg.get("paint", {}).get("scene_render", cfg.get("render", {}))
    picture = cfg.get("paint", {}).get("picture")
    wrote = cfg.get("paint", {}).get("written_for") or _stem(cfg.get("paint", {}).get("set", ""))
    cfg["inks"] = s["inks"]
    cfg["paint"] = {k: s.get(k, {}) for k in ("paints", "palette", "particles")}
    cfg["paint"].update(look=s.get("render", {}), scene_render=own,       # (for when it is painted again)
                        written_for=wrote or _stem(name))
    if picture:                        # a photo laid out in these paints (picture.py)
        cfg["paint"]["picture"] = picture
    if s.get("picture"):               # what the set mixes one from
        cfg["paint"]["picture_mix"] = s["picture"]
    cfg["paint"]["set"] = os.path.splitext(os.path.basename(name))[0]
    base = {k: v for k, v in cfg.get("base", {}).items() if k not in ("clouds", "plan")}
    cfg["base"] = {**base, **s.get("base", {})}
    cfg["render"] = dressed(own, s.get("render", {}))
    if s.get("materials"):
        cfg["materials"] = merged(cfg.get("materials", {}), s["materials"])
    cfg.pop("speckle", None)
    return cfg


def one_ink(inks, viscosity_scale=1.0):
    """What a painted piece flows like: one ink with the mean properties of the library's
    pigmented ones (viscosity: the mean of its logarithm).  The flow then doesn't depend on
    the colours, so they can be chosen again afterwards, and a run is quicker."""
    from .materials import Param

    def mean(f, unit):
        return Param(float(np.mean([f(i) for i in inks])), unit, "scene", "mean of the library's inks")
    mu = float(np.exp(np.mean([np.log(i.viscosity.value) for i in inks]))) * viscosity_scale
    return dataclasses.replace(
        inks[0], viscosity=Param(mu, "Pa s", "scene", f"mean of the library's inks x {viscosity_scale:g}"),
        density=mean(lambda i: i.density.value, "kg/m3"),
        surface_tension=mean(lambda i: i.surface_tension.value, "N/m"),
        solids=mean(lambda i: i.solids.value, "-"))


class ColourInMaps:
    """Stands in for the flow's own colour (K, Lz, n, n) when a painted piece is drawn: its
    pigments are all in the material maps.  Only the flow aid's share (the last ink's)
    comes from the flow: aid (Lz, n, n)."""

    def __init__(self, K, shape, aid=None):
        self.shape = (K,) + tuple(shape)
        self.aid = aid

    def __getitem__(self, at):
        k, l = at
        if self.aid is None or k != self.shape[0] - 1:
            raise IndexError("a painted piece's colours are in its maps")
        return self.aid[l]


def paint_blob(blob, spec, names, recipes, seed, dabs=None):
    """Give a blob that keeps places on the palette its colours.  dabs: what lies on the
    palette (default: the dabs of paint that spec lays there)."""
    blob.K = recipes.shape[1]
    blob.paint = BlobPaint(dabs or PaintedDabs(spec, names, recipes, blob.lim, blob.size, seed), spec, seed)
    blob.speckle = None
    return blob


def paint_ground(pattern, base, names, recipes, L, seed):
    ramp = [names.index(n) for n in base["ramp"]]
    return PaintedGround(pattern, recipes, ramp, np.random.default_rng([int(base.get("seed", seed)), 1303]), L,
                         drift=base.get("drift", _g("ground_drift")), scale=base.get("drift_mm", 1.5) * MM)
