"""
How a blob gets its colours: small simulations of thick paint leaving the knife.

Up to round 9 a drip's inks were drawn on it as a fan of stripes.  Here nothing is
drawn but dabs of unmixed paint on a palette.  What a blob looks like then follows
from what is done to the paint:

  1. Palette   the dabs are partly mixed by strokes of the knife.  The paint is so
               thick that this is a creeping (Stokes) flow round the moving blade,
               with friction on the palette.  Solved exactly for a rigid blade;
               every point is traced back to the dab it came from.
  2. Feed      the paint on the knife drains into the neck of a drip (a sink flow in
               the film on the blade), which decides which paint is where across the
               neck, and when.
  3. the blob  built from the paint in the order it leaves the knife:
     hang      a drop hanging from the edge fills through its neck, breaks off, tips
               a little and lands; its tail comes down on top in coils
     coil      a thread of paint coils as it lands, like honey, and the pile slumps
     drizzle   the same thread from a moving knife: loops, waves, a straight line
     stack     small drops of one paint each, falling on one another
     dollop    a lump of the partly mixed paint itself

Each gives a `Blob`: its thickness over the canvas and which ink sits where inside
it, on a grid about as fine as the print.  The film simulation takes over from
there (slumping, spreading, pushing the ground ink about, drying).

Lengths are metres, angles radians, unless a name says otherwise.
"""
import hashlib
import os
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit, prange
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.special import j0, j1

NONE = 255                 # voxel without ink
NOWHERE = 0xFFFFFFFF       # the same, where a blob keeps its paint's place on the palette (see _place)
ONE_DROP = 0xFFFF0000      # such a place from here on: a small drop of one unmixed paint
NZ = 12                    # levels a blob's inside is kept at, bottom to top
SUB = 4                    # its skin is sampled SUB x SUB times per column
GOLD = 0.6180339887498949


@njit(cache=True, fastmath=True, inline="always")
def _spot(I, J):
    """Where sample (I, J) of a skin lies, in samples from its corner.  Every row and
    column of the lattice is shifted by another share of a step, so that a hairline
    finer than the samples is met evenly along its length, whatever its direction,
    and not in a rhythm that shows as dashes."""
    a, b = J * GOLD, I * GOLD
    return I + a - np.floor(a), J + b - np.floor(b)


@njit(cache=True, fastmath=True, inline="always")
def _within(i, j, q, ns):
    """Sample q of the ns x ns in column (i, j), in columns from its middle."""
    if ns == 1:
        return 0.0, 0.0
    X, Y = _spot(ns * i + q % ns, ns * j + q // ns)
    return X / ns - i - 0.5, Y / ns - j - 0.5


# ----------------------------------------------------------------------------
# 1. the palette: dabs of paint, partly mixed by the knife
# ----------------------------------------------------------------------------


def _brinkmanlet(ell, eps, rmax, n=3000, nk=6000):
    """Velocity of a creeping flow in a thin layer (friction length ell) from a unit
    force spread over a Gaussian of width eps:  u = A(r) f + B(r) (f.d) d, d the unit
    vector from the force.  Tables of A, B on r = 0..rmax (viscosity 1)."""
    k = (np.arange(nk) + 0.5) * (7.0 / eps) / nk
    dk = k[1] - k[0]
    g = np.exp(-0.5 * (k * eps) ** 2) / (k ** 2 + 1.0 / ell ** 2)
    r = np.linspace(0.0, rmax, n)
    S = np.empty(n)
    P = np.empty(n)
    for i, ri in enumerate(r):
        S[i] = (g * k * j0(k * ri)).sum() * dk / (2 * np.pi)
        P[i] = -(g * j1(k * ri)).sum() * dk / (2 * np.pi * ri) if ri > 0 else 0.0
    P[0] = -0.5 * S[0]
    return r[1], S + P, -S - 2.0 * P


@njit(parallel=True, cache=True, fastmath=True)
def _trace_back(X, Y, bx, by, fx, fy, dr, A, B):
    """Carry points back through a stroke of the knife (midpoint rule).  Row 2i of the
    pose arrays is time step i, row 2i + 1 halfway to the next; forces already hold
    the step length."""
    nt = (bx.shape[0] - 1) // 2
    nb = bx.shape[1]
    nr = A.shape[0]
    for m in prange(X.size):
        x, y = X[m], Y[m]
        for i in range(nt, 0, -1):
            xs, ys = x, y
            for half in range(2):
                row = 2 * i - half
                ux = uy = 0.0
                for j in range(nb):
                    gx, gy = fx[row, j], fy[row, j]
                    ax, ay = xs - bx[row, j], ys - by[row, j]
                    r = np.sqrt(ax * ax + ay * ay)
                    s = min(r / dr, nr - 1.001)
                    q = int(s)
                    w = s - q
                    a = A[q] + w * (A[q + 1] - A[q])
                    b = B[q] + w * (B[q + 1] - B[q])
                    ir = 1.0 / (r + 1e-12)
                    fd = (gx * ax + gy * ay) * ir * ir
                    ux += a * gx + b * fd * ax
                    uy += a * gy + b * fd * ay
                if half == 0:
                    xs, ys = x - 0.5 * ux, y - 0.5 * uy
                else:
                    x, y = x - ux, y - uy
        X[m], Y[m] = x, y


@njit(cache=True, fastmath=True, inline="always")
def _unstir(x, y, S, lim, cell):
    """Where the paint now at x, y lay before all the strokes: their maps one after the
    other, the last stroke first, each read by cubic convolution (Keys)."""
    n = S.shape[1]
    for s in range(S.shape[0] - 1, -1, -1):
        fx = min(max((x + lim) / cell - 0.5, 1.0), n - 2.001)
        fy = min(max((y + lim) / cell - 0.5, 1.0), n - 2.001)
        i, j = int(fx), int(fy)
        t = fx - i
        a0, a1 = ((-0.5 * t + 1.0) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1.0
        a2, a3 = ((-1.5 * t + 2.0) * t + 0.5) * t, (0.5 * t - 0.5) * t * t
        t = fy - j
        b = (((-0.5 * t + 1.0) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1.0,
             ((-1.5 * t + 2.0) * t + 0.5) * t, (0.5 * t - 0.5) * t * t)
        dx = dy = 0.0
        for q in range(4):
            r = j - 1 + q
            dx += b[q] * (a0 * S[s, r, i - 1, 0] + a1 * S[s, r, i, 0] + a2 * S[s, r, i + 1, 0] + a3 * S[s, r, i + 2, 0])
            dy += b[q] * (a0 * S[s, r, i - 1, 1] + a1 * S[s, r, i, 1] + a2 * S[s, r, i + 1, 1] + a3 * S[s, r, i + 2, 1])
        x += dx
        y += dy
    return x, y


def knife_strokes(rng, n, size, blade, tilt=(55.0, 95.0), length=(0.55, 0.95), bend=0.5):
    """n strokes of the knife through the middle of the palette, back and forth from
    changing sides, the blade more or less across the way it moves, each path a
    little curved.  Returns a list of (centres (m, 2), blade angles (m,))."""
    out = []
    a0 = rng.uniform(0, 2 * np.pi)
    for i in range(n):
        head = a0 + (i % 2) * np.pi + rng.normal(0, 0.45) + 0.9 * (i // 2)
        ln = size * rng.uniform(*length)
        off = rng.normal(0, 0.13 * size)
        turn = rng.normal(0, bend) / ln                      # radians per metre
        s = np.linspace(-0.5, 0.5, max(int(ln / (0.02 * size)), 12)) * ln
        th = head + turn * s
        ds = s[1] - s[0]
        x = np.cumsum(np.cos(th)) * ds
        y = np.cumsum(np.sin(th)) * ds
        x += -x.mean() - off * np.sin(head)
        y += -y.mean() + off * np.cos(head)
        lean = np.deg2rad(rng.uniform(*tilt)) * (1 if rng.uniform() < 0.5 else -1)
        out.append((np.stack([x, y], 1), th + lean))
    return out


class Palette:
    """Dabs of paint partly mixed by the knife: which ink is where.

    inks, weights   the dabs' inks and how much of each there is
    size            width of the palette's paint (m); positions run from -size/2 to size/2
    dabs            how many dabs
    strokes         how many strokes of the knife (more = finer streaks), or a list of them
    blade           length of the edge in the paint (m)
    depth           thickness of the paint on the palette (m): it sets how far a
                    stroke's drag reaches sideways (friction length depth / sqrt(3))

    Every stroke is kept as a map: how far the paint now at a point came from, on a
    grid of `cell`.  The maps are smooth, so chaining them gives streaks far finer than
    the grid.  `cache`: a folder to keep them in."""

    def __init__(self, inks, weights, seed=0, size=24e-3, dabs=24, strokes=6, blade=8e-3,
                 depth=3e-3, step=0.4e-3, cell=24e-6, order=None, cache=None):
        rng = np.random.default_rng([int(seed), 7001])
        self.size = float(size)
        self.key = (tuple(int(k) for k in inks), tuple(float(v) for v in weights), int(seed), float(size),
                    int(dabs), repr(strokes), float(blade), float(depth), float(step), order is not None)
        inks = [int(k) for k in inks]
        w = np.asarray(weights, float)
        w = w / w.sum()
        # dabs: spread evenly (each new one as far from the others as a few tries allow),
        # sizes unequal, every ink at least once, the same ink seldom next to itself
        half = 0.5 * size
        pts = []
        for i in range(int(dabs)):
            c = rng.uniform(-half, half, (24, 2))
            d = np.full(24, np.inf) if not pts else np.min(
                np.linalg.norm(c[:, None] - np.array(pts)[None], axis=2), axis=1)
            pts.append(c[int(np.argmax(d))])
        pts = np.array(pts)
        ids = list(inks) + [int(k) for k in rng.choice(inks, size=max(int(dabs) - len(inks), 0), p=w)]
        ids = np.array(ids[:int(dabs)])
        best, ids = None, ids if order is not None else rng.permutation(ids)
        D2 = np.linalg.norm(pts[:, None] - pts[None], axis=2) + np.eye(len(pts)) * 1e9
        for _ in range(60 if order is None else 1):
            trial = ids if order is not None else rng.permutation(ids)
            near = sum(trial[a] == trial[int(np.argmin(D2[a]))] for a in range(len(pts)))
            if best is None or near < best[0]:
                best = (near, trial)
        self.dab_ink = np.asarray(best[1], np.int64)
        self.dab_x, self.dab_y = pts[:, 0].copy(), pts[:, 1].copy()
        frac = np.array([w[inks.index(int(k))] for k in self.dab_ink])
        r0 = size / np.sqrt(np.pi * dabs)
        self.dab_r2 = (r0 * np.clip(np.sqrt(frac * len(inks)), 0.4, 1.8) * rng.uniform(0.7, 1.3, len(pts))) ** 2
        # the knife's strokes, as rigid-blade Stokes flow
        st = knife_strokes(rng, strokes, size, blade) if np.ndim(strokes) == 0 else strokes
        ell, nb = depth / np.sqrt(3.0), 11
        off = np.linspace(-0.5, 0.5, nb) * blade
        dr, A, B = _brinkmanlet(ell, 0.6 * (off[1] - off[0]), 2.0 * size)
        d = np.abs(off[:, None] - off[None])
        Ai, Bi = np.interp(d, np.arange(A.size) * dr, A), np.interp(d, np.arange(A.size) * dr, B)
        Mt, Mn = np.linalg.inv(Ai + Bi), np.linalg.inv(Ai)       # along and across the blade
        self._flow = (dr, A, B)
        self._poses = []
        for path, ang in st:
            seg = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
            nt = max(int(np.ceil(seg[-1] / step)), 2)
            u = np.linspace(0, seg[-1], 2 * nt + 1)
            px, py = np.interp(u, seg, path[:, 0]), np.interp(u, seg, path[:, 1])
            an = np.interp(u, seg, np.unwrap(ang))
            vx, vy, om = np.gradient(px) * 2, np.gradient(py) * 2, np.gradient(an) * 2   # per step
            ca, sa = np.cos(an), np.sin(an)
            Ut = vx * ca + vy * sa
            Un = -vx * sa + vy * ca
            Ft = (Mt @ np.repeat(Ut[None], nb, 0)).T
            Fn = (Mn @ (Un[None] + om[None] * off[:, None])).T
            fx = Ft * ca[:, None] - Fn * sa[:, None]
            fy = Ft * sa[:, None] + Fn * ca[:, None]
            bx, by = px[:, None] + ca[:, None] * off, py[:, None] + sa[:, None] * off
            self._poses.append((bx, by, fx, fy))
        self.lim = 0.72 * self.size                  # paint is carried past the edge too
        n = int(round(2 * self.lim / cell))
        self.cell = 2 * self.lim / n
        f = None
        if cache:
            name = hashlib.sha1(repr((self.key, n)).encode()).hexdigest()[:16]
            f = os.path.join(cache, f"palette_{name}.npy")
        if f and os.path.exists(f):
            self.S = np.load(f)
            return
        x = (np.arange(n) + 0.5) * self.cell - self.lim
        self.S = np.empty((len(self._poses), n, n, 2), np.float32)
        for S, pose in zip(self.S, self._poses):
            X, Y = (v.ravel() for v in np.meshgrid(x, x))
            _trace_back(X, Y, *pose, *self._flow)
            S[:, :, 0] = X.reshape(n, n) - x[None]
            S[:, :, 1] = Y.reshape(n, n) - x[:, None]
        if f:
            os.makedirs(cache, exist_ok=True)
            tmp = f"{f[:-4]}_{os.getpid()}.npy"
            np.save(tmp, self.S)
            os.replace(tmp, f)

    def trace(self, x, y):
        """Where paint now at x, y lay before the strokes, step by step rather than by the
        strokes' maps (slow: to check them)."""
        X, Y = np.array(x, float).ravel(), np.array(y, float).ravel()
        for pose in reversed(self._poses):
            _trace_back(X, Y, *pose, *self._flow)
        return X.reshape(np.shape(x)), Y.reshape(np.shape(x))

    def origin(self, x, y):
        """The same by the strokes' maps."""
        X, Y = np.array(x, float).ravel(), np.array(y, float).ravel()
        _unstir_many(X, Y, self.S, self.lim, self.cell)
        return X.reshape(np.shape(x)), Y.reshape(np.shape(x))

    source = False             # blobs filled from here keep places on the palette, not inks

    def arrays(self, strokes=None, fill=False):
        dk = np.full(1, -1, np.int64) if fill and self.source else self.dab_ink
        return (self.S[:strokes], self.lim, self.cell, self.dab_x, self.dab_y, self.dab_r2, dk)

    def ink(self, x, y, strokes=None):
        """Ink index at palette positions (after the first `strokes` strokes; all if None)."""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        return _palette_many(x.ravel(), y.ravel(), *self.arrays(strokes)).reshape(x.shape)

    def ink_at(self, places):
        """The ink of the dab at each of these places (see _place)."""
        w = 1.25 * self.lim
        x, y = (places & 0xFFFF) / 65535 * 2 * w - w, (places >> 16) / 65535 * 2 * w - w
        best, ink = np.full(places.shape, 1e30), np.zeros(places.shape, np.int64)
        for a, b, r2, k in zip(self.dab_x, self.dab_y, self.dab_r2, self.dab_ink):
            q = (x - a) ** 2 + (y - b) ** 2 - r2
            ink = np.where(q < best, k, ink)
            best = np.minimum(q, best)
        return np.where(places >= ONE_DROP, places & 63, ink)

    def busiest(self, radius, rng, tries=400, rank=0.15):
        """A spot to load the knife from: a disc of this radius with many different
        paints in it (one of the best `rank` share of `tries` random spots)."""
        lim = 0.5 * self.size - radius
        c = rng.uniform(-lim, lim, (tries, 2)) * 0.9
        r = radius * np.sqrt((np.arange(12) + 0.5) / 12)
        th = 2 * np.pi * np.arange(48) / 48
        dx, dy = (r[:, None] * np.cos(th)), (r[:, None] * np.sin(th))
        score = np.empty(tries)
        for i, (a, b) in enumerate(c):
            k = self.ink(a + dx, b + dy)
            share = np.bincount(k.ravel(), minlength=32) / k.size
            share = share[share > 0]
            score[i] = np.exp(-(share * np.log(share)).sum())      # effective number of inks
        best = np.argsort(-score)[:max(int(rank * tries), 1)]
        return c[int(rng.choice(best))]


@njit(cache=True, fastmath=True, inline="always")
def _place(x, y, lim):
    """A place on the unstirred palette as one whole number: 65535 x 65535 steps over
    1.25 times the palette's maps (0.7 um for 24 mm)."""
    w = 1.25 * lim
    i = min(max(int((x + w) / (2 * w) * 65535), 0), 65534)
    j = min(max(int((y + w) / (2 * w) * 65535), 0), 65534)
    return (j << 16) | i


@njit(cache=True, fastmath=True, inline="always")
def _palette_ink(x, y, S, lim, cell, dx_, dy_, dr2, dk):
    x, y = _unstir(x, y, S, lim, cell)
    if dk[0] < 0:                                    # asked for the place itself
        return _place(x, y, lim)
    best, k = 1e30, 0
    for m in range(dx_.size):
        d = (x - dx_[m]) ** 2 + (y - dy_[m]) ** 2 - dr2[m]
        if d < best:
            best, k = d, dk[m]
    return k


@njit(parallel=True, cache=True, fastmath=True)
def _palette_many(x, y, S, lim, cell, dx_, dy_, dr2, dk):
    out = np.empty(x.size, np.uint8)
    for m in prange(x.size):
        out[m] = _palette_ink(x[m], y[m], S, lim, cell, dx_, dy_, dr2, dk)
    return out


@njit(parallel=True, cache=True, fastmath=True)
def _unstir_many(x, y, S, lim, cell):
    for m in prange(x.size):
        x[m], y[m] = _unstir(x[m], y[m], S, lim, cell)


# ----------------------------------------------------------------------------
# 2. the feed: paint draining off the blade into the neck of a drip
# ----------------------------------------------------------------------------


@njit(parallel=True, cache=True, fastmath=True)
def _drain(cx, cy, dv, film, r0, nphi):
    """Where on the blade the paint came from that enters the neck at azimuth phi
    after volume v has left: traced back through a sink flow whose sink (the lowest
    point of the edge) sits at cx, cy when volume v = row * dv has left."""
    nv = cx.size
    xb = np.empty((nv, nphi), np.float32)
    yb = np.empty((nv, nphi), np.float32)
    c = dv / (2 * np.pi * film)
    for p in prange(nphi):
        a = 2 * np.pi * p / nphi
        ca, sa = np.cos(a), np.sin(a)
        for v in range(nv):
            x, y = cx[v] + r0 * ca, cy[v] + r0 * sa
            for w in range(v, 0, -1):
                ax, ay = x - cx[w], y - cy[w]
                r2 = ax * ax + ay * ay
                x += c * ax / r2
                y += c * ay / r2
            xb[v, p], yb[v, p] = x, y
    return xb, yb


class Feed:
    """The paint on the knife, in the order it drains into the neck of a drip.

    Unfold the two faces of the blade into a plane: the film of paint on it flows to
    the drip as to a sink.  Paint that enters the neck at azimuth phi came along the
    ray phi, from further out the later it comes.  The sink wanders as the hand tips
    the knife, so rays bunch up on one side: that spacing is where the narrow and the
    wide stripes come from.

    `at`: where on the palette the blade was loaded; `film`: the paint's thickness on
    it; `wander`: how far the lowest point moves while the blob forms (m)."""

    def __init__(self, palette, at, volume, film=1.0e-3, wander=1.0e-3, seed=0, r0=0.35e-3,
                 nv=900, nphi=1440):
        rng = np.random.default_rng([int(seed), 7002])
        self.palette, self.volume = palette, float(volume)
        self.nv, self.nphi = nv, nphi
        t = np.linspace(0, 1, nv)
        px, py = np.zeros(nv), np.zeros(nv)
        for m in range(1, 4):                      # a slow, smooth wandering
            a, b = rng.normal(0, 1 / m, 2), rng.uniform(0, 2 * np.pi, 2)
            px += a[0] * (np.sin(m * np.pi * t + b[0]) - np.sin(b[0]))
            py += a[1] * (np.sin(m * np.pi * t + b[1]) - np.sin(b[1]))
        s = wander / max(np.hypot(px, py).max(), 1e-9)
        self.cx, self.cy = at[0] + s * px, at[1] + s * py
        self.xb, self.yb = _drain(self.cx, self.cy, self.volume / (nv - 1), film, r0, nphi)

    def arrays(self):
        return (self.xb, self.yb)

    def ink(self, v, phi, s=1.0):
        """Ink at volume share v (0 first .. 1 last out), azimuth phi and distance s
        from the neck's axis (1 = its surface)."""
        v, phi, s = np.broadcast_arrays(np.asarray(v, float), np.asarray(phi, float), np.asarray(s, float))
        return _feed_many(v.ravel(), phi.ravel(), s.ravel(), self.xb, self.yb,
                          *self.palette.arrays()).reshape(v.shape)


@njit(cache=True, fastmath=True, inline="always")
def _feed_ink(v, phi, s, xb, yb, S, lim, cell, dx_, dy_, dr2, dk):
    nv, nphi = xb.shape
    # the film on the blade shears: paint near the blade (the neck's core) has moved less
    v = v * (1.0 - 0.5 * (1.0 - s) ** 2)
    fv = min(max(v, 0.0), 1.0) * (nv - 1.001)
    fp = (phi / (2 * np.pi)) % 1.0 * nphi
    i, j = int(fv), int(fp)
    a, b = fv - i, fp - j
    j = j % nphi
    j2 = (j + 1) % nphi
    x = (1 - a) * ((1 - b) * xb[i, j] + b * xb[i, j2]) + a * ((1 - b) * xb[i + 1, j] + b * xb[i + 1, j2])
    y = (1 - a) * ((1 - b) * yb[i, j] + b * yb[i, j2]) + a * ((1 - b) * yb[i + 1, j] + b * yb[i + 1, j2])
    return _palette_ink(x, y, S, lim, cell, dx_, dy_, dr2, dk)


@njit(parallel=True, cache=True, fastmath=True)
def _feed_many(v, phi, s, xb, yb, S, lim, cell, dx_, dy_, dr2, dk):
    out = np.empty(v.size, np.uint8)
    for m in prange(v.size):
        out[m] = _feed_ink(v[m], phi[m], s[m], xb, yb, S, lim, cell, dx_, dy_, dr2, dk)
    return out


# ----------------------------------------------------------------------------
# 3. blobs
# ----------------------------------------------------------------------------


def pack(a):
    """An array of places on the palette, squeezed (without loss): they change smoothly, so
    the steps between neighbours are mostly small."""
    p = np.stack([(a & 0xFFFF).astype(np.uint16), (a >> 16).astype(np.uint16)])
    p[..., 1:] -= p[..., :-1].copy()
    b = p.view(np.uint8).reshape(p.shape + (2,))
    parts = [np.ascontiguousarray(b[q, ..., r]) for q in range(2) for r in range(2)]
    cut = [np.array_split(v.reshape(v.shape[0], -1), 8) for v in parts]
    with ThreadPoolExecutor(4) as ex:
        z = list(ex.map(lambda v: zlib.compress(np.ascontiguousarray(v), 1), [v for c in cut for v in c]))
    return dict(shape=a.shape, z=z)


def unpack(d):
    shape = tuple(d["shape"])
    with ThreadPoolExecutor(4) as ex:
        v = [np.frombuffer(s, np.uint8) for s in ex.map(zlib.decompress, d["z"])]
    p = np.empty((2,) + shape + (2,), np.uint8)
    for m, (q, r) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        p[q, ..., r] = np.concatenate(v[8 * m:8 * m + 8]).reshape(shape)
    p = p.reshape((2,) + shape[:-1] + (2 * shape[-1],)).view(np.uint16)
    np.cumsum(p, axis=-1, dtype=np.uint16, out=p)
    return p[0].astype(np.uint32) | (p[1].astype(np.uint32) << 16)


class Blob:
    """A formed blob: thickness and ink on a square grid of half-width `half` round
    its landing point.  Called like any drop pattern, (x, y, zeta) -> ink fractions
    (K, ...); `height(x, y)` is its thickness when it lands (m).

    idx   which ink is where inside, (NZ, n, n)
    skin  the ink at the surface, SUB x SUB samples per column (see _spot): about 1.5 um
          apart, averaged round each point asked for, so that edges run smoothly and
          streaks finer than the samples blend instead of breaking up"""

    # What one sees of thick, opaque paint is its skin.  The film keeps colour in 6
    # layers and draws the top one at its mid-depth, and in a slumping mound the paint
    # there comes from a little further down as time goes on (from 0.92 of the height
    # to about 0.80): everything above 1 - 1 / (2 NZ) of 1 / SKIN reads the surface.
    SKIN = 1.3

    def __init__(self, K, voxels, h, half, kind, info=None):
        self.K, self.half, self.kind = int(K), float(half), kind
        self.idx, self.skin = voxels.finish()
        self.paint = None                            # where it keeps places: the colours (see paint.py)
        self.h = np.asarray(h, np.float32)
        self.info = dict(info or {})
        self.speckle = None                          # (function, settings), see scene.apply_specks

    def __getstate__(self):
        d = dict(self.__dict__)
        if self.idx.dtype == np.uint32:              # places take four times the room: squeeze them
            d["idx"], d["skin"] = pack(self.idx), pack(self.skin)
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        if isinstance(self.idx, dict):
            self.idx, self.skin = unpack(self.idx), unpack(self.skin)

    @property
    def laid(self):
        """Laid down as a thread, on the wet ink, rather than landing in it as a drop."""
        return self.kind in ("coil", "drizzle")

    @property
    def volume(self):
        d = 2 * self.half / self.h.shape[0]
        return float(self.h.sum()) * d * d

    def height(self, xr, yr):
        n = self.h.shape[0]
        return _bilinear(self.h, (np.asarray(xr, float) / self.half + 1) * 0.5 * n - 0.5,
                         (np.asarray(yr, float) / self.half + 1) * 0.5 * n - 0.5)

    def __call__(self, xr, yr, zeta):
        xr, yr, zeta = np.broadcast_arrays(np.asarray(xr, float), np.asarray(yr, float),
                                           np.asarray(zeta, float))
        if getattr(self, "paint", None) is not None:
            return self.paint.look(self, xr.ravel() / self.half, yr.ravel() / self.half,
                                   np.clip(zeta.ravel() * self.SKIN, 0, 1)).reshape((-1,) + xr.shape)
        c = _lookup(self.idx, self.skin, xr.ravel() / self.half, yr.ravel() / self.half,
                    np.clip(zeta.ravel() * self.SKIN, 0, 1), self.K).reshape((self.K,) + xr.shape)
        return c if not self.speckle else self.speckle[0](c, xr, yr, self.speckle[1])

    def top(self):
        """The ink at the surface, one sample per column."""
        r = self.skin.shape[0] // self.idx.shape[1]
        return self.skin[r // 2::r, r // 2::r]


class _Voxels:
    """A blob's inks while it is being filled in: see Blob."""

    def __init__(self, n, source=False):
        self.none, kind = (NOWHERE, np.uint32) if source else (NONE, np.uint8)
        self.idx = np.full((NZ, n, n), self.none, kind)
        self.skin = np.full((SUB * n, SUB * n), self.none, kind)

    def finish(self):
        """Give places without paint the nearest painted one's ink (the outline comes from
        the blob's thickness; levelling and the flow grid reach a little past it), and
        gaps lower down the ink above."""
        idx, skin, none = self.idx, self.skin, self.none
        for a in (idx, skin):
            empty = skin == none if a is skin else (idx == none).all(0)
            if empty.any():
                j, i = distance_transform_edt(empty, return_distances=False, return_indices=True)
                a[...] = a[..., j, i]
        idx[-1] = skin[SUB // 2::SUB, SUB // 2::SUB]
        for l in range(NZ - 2, -1, -1):
            idx[l] = np.where(idx[l] == none, idx[l + 1], idx[l])
        return idx, skin


@njit(cache=True, fastmath=True)
def _bilinear1(a, fx, fy, out):
    n0, n1 = a.shape
    for m in range(fx.size):
        x, y = fx[m], fy[m]
        if x <= -1 or y <= -1 or x >= n1 or y >= n0:
            out[m] = 0.0
            continue
        i, j = int(np.floor(x)), int(np.floor(y))
        u, w = x - i, y - j
        v = 0.0
        for q in range(2):
            for p in range(2):
                ii, jj = i + p, j + q
                if 0 <= ii < n1 and 0 <= jj < n0:
                    v += (u if p else 1 - u) * (w if q else 1 - w) * a[jj, ii]
        out[m] = v


def _bilinear(a, fx, fy):
    fx, fy = np.broadcast_arrays(fx, fy)
    out = np.empty(fx.size)
    _bilinear1(np.asarray(a, np.float32), fx.ravel().astype(float), fy.ravel().astype(float), out)
    return out.reshape(fx.shape)


@njit(parallel=True, cache=True, fastmath=True)
def _lookup(idx, skin, x, y, z, K):
    """Ink fractions at x, y in -1..1, z in 0..1.  Surface: the skin's samples averaged
    round the point, with weights that fall to zero one column away.  Inside: nearest
    level, bilinear between the columns."""
    nz, n, _ = idx.shape
    N = skin.shape[0]
    r = N // n
    out = np.zeros((K, x.size))
    for m in prange(x.size):
        l = min(int(z[m] * nz), nz - 1)
        if l == nz - 1:
            gx, gy = min(max((x[m] + 1) * 0.5, 0.0), 1.0) * N, min(max((y[m] + 1) * 0.5, 0.0), 1.0) * N
            t = 0.0
            for J in range(max(int(gy) - r - 1, 0), min(int(gy) + r + 1, N)):
                for I in range(max(int(gx) - r - 1, 0), min(int(gx) + r + 1, N)):
                    px, py = _spot(I, J)
                    f = max(1.0 - abs(px - gx) / r, 0.0) * max(1.0 - abs(py - gy) / r, 0.0)
                    out[skin[J, I], m] += f
                    t += f
            for k in range(K):
                out[k, m] /= t
            continue
        fx = min(max((x[m] + 1) * 0.5 * n - 0.5, 0.0), n - 1.001)
        fy = min(max((y[m] + 1) * 0.5 * n - 0.5, 0.0), n - 1.001)
        i, j = int(fx), int(fy)
        u, w = fx - i, fy - j
        for q in range(2):
            for p in range(2):
                out[idx[l, j + q, i + p], m] += (u if p else 1 - u) * (w if q else 1 - w)
    return out


def _grid(half, res):
    n = int(np.ceil(2 * half / res / 8) * 8)
    x = ((np.arange(n) + 0.5) / n * 2 - 1) * half
    return n, x


# -- hanging drop -------------------------------------------------------------


@njit(parallel=True, cache=True, fastmath=True)
def _hang_fill(idx, skin, u1, R3, vtop, xb, yb, S, lim, cell, dx_, dy_, dr2, dk):
    """Colours of a landed drop: each point of the flattened blob goes back to where it
    was in the falling (round) drop, columns to columns, keeping volume; then to the
    slice of the drop it was in, i.e. when it came through the neck."""
    nz, n, _ = idx.shape
    du = u1[1] - u1[0]
    for j in prange(n):
        for i in range(n):
            if u1[i] ** 2 + u1[j] ** 2 >= 1.0:
                continue
            for l in range(nz):
                top = l == nz - 1
                zeta = 1.0 if top else (l + 0.5) / nz
                ns = SUB if top else 1
                for q in range(ns * ns):
                    x, y = _within(i, j, q, ns)
                    x, y = u1[i] + x * du, u1[j] + y * du
                    u = min(x * x + y * y, 1.0 - 1e-9)
                    c2 = (1.0 - u) ** (4.0 / 3.0)            # 1 - (radius in the ball)^2
                    f = np.sqrt((1.0 - c2) / (u + 1e-12))
                    a, b, c = x * f, y * f, np.sqrt(c2) * (2 * zeta - 1)
                    X = R3[0, 0] * a + R3[1, 0] * b + R3[2, 0] * c
                    Y = R3[0, 1] * a + R3[1, 1] * b + R3[2, 1] * c
                    Z = R3[0, 2] * a + R3[1, 2] * b + R3[2, 2] * c
                    Z = min(max(Z, -1.0), 1.0)
                    v = 0.25 * (Z + 1) ** 2 * (2 - Z)        # share of the drop below this slice
                    s = min(np.sqrt((X * X + Y * Y) / (1.0 - Z * Z + 1e-9)), 1.0)
                    k = _feed_ink(v * vtop, np.arctan2(Y, X), s, xb, yb, S, lim, cell, dx_, dy_, dr2, dk)
                    if top:
                        skin[SUB * j + q // SUB, SUB * i + q % SUB] = k
                    else:
                        idx[l, j, i] = k


def _tilt(tip, azimuth):
    """Rotation that tips the vertical axis by `tip` toward `azimuth`."""
    ca, sa, ct, st = np.cos(azimuth), np.sin(azimuth), np.cos(tip), np.sin(tip)
    Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]])
    Ry = np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]])
    return Rz @ Ry @ Rz.T


def hanging_drop(K, feed, D, spread, tip=0.35, azimuth=0.0, tail=None, res=6e-6):
    """A drop that filled through its neck while hanging from the knife.

    Paint goes in at the top, so the drop is a stack of slices, first in at the
    bottom, and each slice shows what the neck carried when it passed (the
    slender-jet picture of a drip, Eggers & Dupont 1994).  Seen from above, the
    neck's stripes run together at the point where the drop broke off.  It tips by
    `tip` radians on the way down and lands as a paraboloid `spread` * D in radius.
    `tail`: dict(share, radius, coil) of the thread behind it, which comes down on
    top in coils (`round`: with rounded ends, not cut square)."""
    R = spread * D
    V = np.pi * D ** 3 / 6
    n, x = _grid(1.02 * R, res)
    vox = _Voxels(n, feed.palette.source)
    share = 0.0 if not tail else float(tail.get("share", 0.06))
    _hang_fill(vox.idx, vox.skin, x / R, _tilt(tip, azimuth), 1.0 - share,
               *feed.arrays(), *feed.palette.arrays(fill=True))
    X, Y = np.meshgrid(x, x)
    h = np.where(X ** 2 + Y ** 2 < R ** 2, 2 * V / (np.pi * R ** 2) * (1 - (X ** 2 + Y ** 2) / R ** 2), 0.0)
    if share > 0:
        # where the break-off point came down
        q = np.sin(tip) ** 2
        r = R * np.sqrt(1 - (1 - q) ** 0.75)
        at = (r * np.cos(azimuth), r * np.sin(azimuth))
        a, Rc = float(tail["radius"]), float(tail["coil"])
        pour = Pour(share * V, a, Rc)
        path = rope_path(None, None, seed=tail.get("seed", 0), wander=0.6 * Rc, pour=pour)
        if tail.get("round"):
            pour.round_ends(tail.get("flatten", 1.4))
        st = _Stack(n, x, base=(vox, h * (1 - share)))
        st.lay_rope(path, pour, tail.get("flatten", 1.4), at, (1.0 - share, 1.0))
        vox, h = st.colours(feed)
    return Blob(K, vox, h, 1.02 * R, "hang", dict(R=R, D=D))


# -- ropes: threads that coil as they land -------------------------------------


def thread(rate, height, mu, rho, a0, g=9.81):
    """Radius and speed (a1, U1) of a thread of paint landing `height` below the knife,
    stretched by its own weight against its viscosity:
    3 mu (U'/U)' = rho (U' - g/U), U(0) = rate / (pi a0^2), no pull at the bottom."""
    U0 = rate / (np.pi * a0 ** 2)
    n = 400
    z = np.linspace(0, height, n)
    dz = z[1] - z[0]
    k = rho / (3 * mu)
    lo, hi = 0.0, 60.0 / height
    for _ in range(80):                              # shoot for the stretching rate at the knife
        w = 0.5 * (lo + hi)
        y, p, bad = np.log(U0), w, False
        for _ in range(n - 1):
            y1, p1 = y + 0.5 * dz * p, p + 0.5 * dz * k * (p * np.exp(y) - g * np.exp(-y))
            y, p = y + dz * p1, p + dz * k * (p1 * np.exp(y1) - g * np.exp(-y1))
            if p > 200.0 / height:
                bad = True
                break
            if p < 0:
                break
        if bad or p > 0:
            hi = w
        else:
            lo = w
    y, p = np.log(U0), 0.5 * (lo + hi)
    for _ in range(n - 1):
        y1, p1 = y + 0.5 * dz * p, p + 0.5 * dz * k * (p * np.exp(y) - g * np.exp(-y))
        y, p = y + dz * p1, max(p + dz * k * (p1 * np.exp(y1) - g * np.exp(-y1)), 0.0)
    U1 = float(np.exp(y))
    return float(np.sqrt(rate / (np.pi * U1))), U1


def coil_radius(rate, mu, rho, prefactor=1.0, g=9.81):
    """Radius of a coiling thread where its weight bends it against its viscosity:
    frequency (g Q^3 / (nu a^8))^(1/4), so R = U / frequency = (nu Q / g)^(1/4) / pi,
    whatever the thread's own radius (Ribe 2004; Ribe, Habibi & Bonn 2012).
    `prefactor` scales R: the scaling law leaves it open."""
    return float(prefactor * (mu / rho * rate / g) ** 0.25 / np.pi)


@njit(cache=True, fastmath=True)
def _rope(kx, ky, DS, RC, start, out):
    """Contact point of a thread with the canvas, following the geometric model of
    Brun, Audoly, Ribe, Eaves & Lister (PRL 114, 174501, 2015): the thread's heel is
    laid down along its own direction theta, whose curvature depends only on where
    the contact point is relative to the point under the knife.  DS, RC: length of
    each step and radius of the coils there (they change slowly, if at all)."""
    b = 0.715
    rx, ry, th = RC[0] * np.cos(start), RC[0] * np.sin(start), start + 0.5 * np.pi
    xm, ym, tm = rx, ry, th
    for i in range(out.shape[0]):
        out[i, 0], out[i, 1], out[i, 2] = kx[i] + rx, ky[i] + ry, th
        if i == out.shape[0] - 1:
            break
        ds, Rc = DS[i], RC[i]
        wx, wy = (kx[i + 1] - kx[i]) / ds, (ky[i + 1] - ky[i]) / ds
        for half in range(2):
            if half == 0:
                x, y, t, step = rx, ry, th, 0.5 * ds
            else:
                x, y, t, step = xm, ym, tm, ds
            r = np.sqrt(x * x + y * y)
            phi = t - np.arctan2(y, x)
            A = b * b * np.cos(phi) / (1.0 - b * np.cos(phi))
            kap = np.sqrt(r / Rc) * (1.0 + A * r / Rc) * np.sin(phi) / Rc
            xn, yn = rx + step * (np.cos(t) - wx), ry + step * (np.sin(t) - wy)
            tn = th + step * kap
            if half == 0:
                xm, ym, tm = xn, yn, tn
        rx, ry, th = xn, yn, tn


class Pour:
    """A thread, step by step along its path: its radius `a`, the radius `Rc` of its
    coils and the length `ds` of each step (m), and how much has been poured (`share`)
    and how much of the time has passed (`clock`) by then, both 0 .. 1."""

    def __init__(self, V, a, Rc, share=None, clock=None, ds=None):
        self.V, self.even = V, share is None
        if self.even:                                # a steady flow
            ds = Rc / 24
            m = max(int(V / (np.pi * a * a) / ds), 8)
            share = clock = np.linspace(0, 1, m)
            a, Rc, ds = (np.full(m, float(v)) for v in (a, Rc, ds))
        self.a, self.Rc, self.ds, self.share, self.clock = a, Rc, ds, share, clock
        self.ends = float(a[0]), float(a[-1])
        part = a * a * ds                            # each step's share of the volume
        self.part = np.full(len(a), 1.0 / len(a)) if self.even else part / part.sum()

    def __len__(self):
        return len(self.a)

    def round_ends(self, flatten):
        """Round the thread's two ends off, over about its own half-width."""
        self.ends = float(self.a[0]), float(self.a[-1])   # (its radius there before)
        s = np.cumsum(self.ds) - 0.5 * self.ds
        u = np.clip(np.minimum(s, self.ds.sum() - s) / (self.a * flatten), 0.0, 1.0)
        self.a = self.a * np.sqrt(1.0 - (1.0 - u) ** 2)
        part = self.a ** 2 * self.ds
        self.part = part / part.sum()

    def slices(self, nt):
        """The first step of each of nt equal slices of time (and one past the last)."""
        m = len(self)
        if self.even:
            return np.arange(nt + 1) * m // nt
        k = np.searchsorted(self.clock, np.arange(nt + 1) / nt)
        k[0], k[-1] = 0, m
        return k

    def turns(self):
        return float((self.ds / self.Rc).sum() / (2 * np.pi))


def running_dry(rate, V, drain, height, mu, rho, a0, prefactor=1.0):
    """The Pour of volume V from a knife that empties.  Paint runs off the blade under
    its own weight, like any draining layer at a rate that goes as its thickness cubed.
    When this blob takes the share `drain` of the paint on the knife, what is left of
    the rate once the share v has gone is (1 - drain v)^3: the thread thins, its coils
    tighten, and the last ones are the smallest."""
    v = np.linspace(0, 1, 49)
    q = rate * (1.0 - drain * v) ** 3
    a = np.array([thread(k, height, mu, rho, a0)[0] for k in q])
    Rc = np.array([coil_radius(k, mu, rho, prefactor) for k in q])
    u = np.linspace(0, 1, 4001)
    q, a, Rc = (np.exp(PchipInterpolator(v, np.log(w))(u)) for w in (q, a, Rc))
    def upto(f):                                     # its integral over u, from 0
        return np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(u))])
    steps, time = upto(V / (np.pi * a ** 2) * 24 / Rc), upto(V / q)
    m = max(int(steps[-1]), 8)
    share = np.interp(np.linspace(0, steps[-1], m), steps, u)
    at = lambda w: np.interp(share, u, w)
    p = Pour(V, at(a), at(Rc), share, at(time / time[-1]), at(Rc) / 24 * steps[-1] / (m - 1))
    p.time = float(time[-1])
    return p


def rope_path(length, Rc, seed=0, wander=0.0, knife=None, ds=None, pour=None):
    """The line a thread is laid along: (m, 3) positions (relative to the blob's
    centre) and direction.  `wander`: how far the hand drifts (m) while holding the
    knife still; `knife`: instead, its path as a function of the share poured
    (0..1) -> (x, y).  `pour`: a Pour, instead of a length and radius that stay even."""
    if pour is not None:
        m, u, ds, Rc = len(pour), pour.clock, pour.ds, pour.Rc
    else:
        ds = Rc / 24 if ds is None else ds
        m = max(int(length / ds), 8)
        u = np.linspace(0, 1, m)
        ds, Rc = np.full(m, float(ds)), np.full(m, float(Rc))
    rng = np.random.default_rng([int(seed), 7003])
    if knife is None:
        kx, ky = np.zeros(m), np.zeros(m)
        for k in range(1, 5):
            a, b = rng.normal(0, 1 / k ** 0.7, 2), rng.uniform(0, 2 * np.pi, 2)
            kx += a[0] * np.sin(k * np.pi * u + b[0])
            ky += a[1] * np.sin(k * np.pi * u + b[1])
        kx, ky = kx - kx.mean(), ky - ky.mean()
        s = wander / max(np.hypot(kx, ky).max(), 1e-12)
        kx, ky = s * kx, s * ky
    else:
        kx, ky = knife(u)
    out = np.empty((m, 3))
    _rope(np.asarray(kx, float).copy(), np.asarray(ky, float).copy(), ds, Rc, rng.uniform(0, 2 * np.pi), out)
    return out


@njit(cache=True, fastmath=True)
def _pile(path, part, first, vol, B, half, n, M, ux, uy, h):
    """A growing pile of thick paint, sliding on the wet ink under it: columns move
    downhill, u = -M grad h, fed where the thread is laid:  h_t = div(M h grad h) + S.
    Time runs from 0 to 1 over the pour, in slices that start at the steps `first`;
    `part`: each step's share of the volume.  Fills ux, uy (slices, n, n) and h;
    returns the greatest height."""
    dx = 2 * half / n
    nt = first.shape[0] - 1
    h[:] = 0.0
    hn = np.zeros_like(h)
    for t in range(nt):
        for k in range(first[t], first[t + 1]):      # the thread laid in this slice
            b = B[k]
            r = int(np.ceil(b / dx)) + 1
            fx, fy = (path[k, 0] + half) / dx - 0.5, (path[k, 1] + half) / dx - 0.5
            i, j = int(np.floor(fx)), int(np.floor(fy))
            tot = 0.0
            for q in range(2):
                for jj in range(max(j - r, 1), min(j + r + 1, n - 1)):
                    for ii in range(max(i - r, 1), min(i + r + 1, n - 1)):
                        w = np.sqrt(max(1.0 - ((ii - fx) ** 2 + (jj - fy) ** 2) * dx * dx / (b * b), 0.0))
                        if q == 0:
                            tot += w
                        elif tot > 0:
                            h[jj, ii] += vol * part[k] * w / (tot * dx * dx)
        hm = h.max()
        dt = 1.0 / nt
        sub = max(int(np.ceil(dt * 5.0 * M * hm / (dx * dx))), 1)
        d = dt / sub
        ux[t] = 0.0
        uy[t] = 0.0
        for q in range(sub):
            for j in range(1, n - 1):
                for i in range(1, n - 1):
                    c = h[j, i]
                    hn[j, i] = c + d * M / (dx * dx) * 0.5 * (
                        (h[j, i + 1] + c) * (h[j, i + 1] - c) + (h[j, i - 1] + c) * (h[j, i - 1] - c)
                        + (h[j + 1, i] + c) * (h[j + 1, i] - c) + (h[j - 1, i] + c) * (h[j - 1, i] - c))
                    ux[t, j, i] -= M * (h[j, i + 1] - h[j, i - 1]) / (2 * dx) / sub
                    uy[t, j, i] -= M * (h[j + 1, i] - h[j - 1, i]) / (2 * dx) / sub
            h[1:-1, 1:-1] = hn[1:-1, 1:-1]
    return h.max()


@njit(cache=True, fastmath=True, inline="always")
def _at(a, fx, fy):
    n = a.shape[0]
    fx, fy = min(max(fx, 0.0), n - 1.001), min(max(fy, 0.0), n - 1.001)
    i, j = int(fx), int(fy)
    u, w = fx - i, fy - j
    return (1 - w) * ((1 - u) * a[j, i] + u * a[j, i + 1]) + w * ((1 - u) * a[j + 1, i] + u * a[j + 1, i + 1])


@njit(parallel=True, cache=True, fastmath=True)
def _pile_back(ux, uy, half, PX, PY, J):
    """Where each column of the finished pile was at the start of every time slice,
    and its area then over its area at the end."""
    nt, n, _ = ux.shape
    dx = 2 * half / n
    for j in prange(n):
        for i in range(n):
            x, y = -half + (i + 0.5) * dx, -half + (j + 0.5) * dx
            PX[nt, j, i], PY[nt, j, i] = x, y
            for t in range(nt - 1, -1, -1):
                fx, fy = (x + half) / dx - 0.5, (y + half) / dx - 0.5
                a, b = _at(ux[t], fx, fy), _at(uy[t], fx, fy)
                fx, fy = fx - 0.5 * a / nt / dx, fy - 0.5 * b / nt / dx
                x, y = x - _at(ux[t], fx, fy) / nt, y - _at(uy[t], fx, fy) / nt
                PX[t, j, i], PY[t, j, i] = x, y
    for t in prange(nt + 1):
        for j in range(n):
            for i in range(n):
                i0, i1, j0, j1 = max(i - 1, 0), min(i + 1, n - 1), max(j - 1, 0), min(j + 1, n - 1)
                a = (PX[t, j, i1] - PX[t, j, i0]) / ((i1 - i0) * dx)
                b = (PX[t, j1, i] - PX[t, j0, i]) / ((j1 - j0) * dx)
                c = (PY[t, j, i1] - PY[t, j, i0]) / ((i1 - i0) * dx)
                d = (PY[t, j1, i] - PY[t, j0, i]) / ((j1 - j0) * dx)
                J[t, j, i] = max(a * d - b * c, 0.0)


@njit(parallel=True, cache=True, fastmath=True)
def _pile_forward(path, clock, B, ux, uy, half, box):
    """Where the piece of thread laid at each step ends up: a box round its corners."""
    nt, n, _ = ux.shape
    dx = 2 * half / n
    m = path.shape[0]
    for k in prange(m - 1):
        lx, ly, hx, hy = 1e30, 1e30, -1e30, -1e30
        b = B[k]
        for c in range(6):
            e = (-b, 0.0, b)[c % 3]
            q = k + c // 3
            x = path[q, 0] - e * np.sin(path[q, 2])
            y = path[q, 1] + e * np.cos(path[q, 2])
            t0 = clock[k] * nt
            for t in range(int(t0), nt):
                w = (min(t + 1.0, nt) - max(t0, float(t))) / nt
                fx, fy = (x + half) / dx - 0.5, (y + half) / dx - 0.5
                a, d = _at(ux[t], fx, fy), _at(uy[t], fx, fy)
                fx, fy = fx + 0.5 * a * w / dx, fy + 0.5 * d * w / dx
                x, y = x + _at(ux[t], fx, fy) * w, y + _at(uy[t], fx, fy) * w
            lx, ly, hx, hy = min(lx, x), min(ly, y), max(hx, x), max(hy, y)
        box[k, 0], box[k, 1], box[k, 2], box[k, 3] = lx, hx, ly, hy


class Slump:
    """The spreading of a pile of thread while it is poured (see _pile).  `height`: how
    tall it stands in the end; how readily it slides (M) is found to match.  `smooth`
    (cells): blur the speeds by this, to take the grid's steps out of the pile's edge."""

    def __init__(self, path, pour, flatten, height, half, n=150, nt=240, smooth=0.0):
        self.half = half
        vol, b, clock, part = pour.V, pour.a * flatten, pour.clock, pour.part
        quick, first = pour.slices(60), pour.slices(nt)
        self.ux, self.uy = (np.zeros((nt, n, n), np.float32) for _ in range(2))
        h = np.zeros((n, n))
        lo, hi = 0.0, None
        M = 0.15 * vol / (height ** 3)               # (areas over heights, in pours)
        qx, qy, qh = np.zeros((60, 75, 75), np.float32), np.zeros((60, 75, 75), np.float32), np.zeros((75, 75))
        for _ in range(14):                          # (on a coarser grid: quick)
            top = _pile(path, part, quick, vol, b, half, 75, M, qx, qy, qh)
            if abs(top / height - 1) < 0.03:
                break
            if top > height:
                lo, M = M, (2 * M if hi is None else 0.5 * (M + hi))
            else:
                hi, M = M, 0.5 * (lo + M)
        self.M = M
        self.top = _pile(path, part, first, vol, b, half, n, M, self.ux, self.uy, h)
        self.h = h
        # the pile's edge is sharp: carry the speeds a little past it, for columns there
        for t in range(nt):
            u, v = self.ux[t], self.uy[t]
            still = (u == 0) & (v == 0)
            if still.all():
                continue
            j, i = distance_transform_edt(still, return_distances=False, return_indices=True)
            self.ux[t], self.uy[t] = u[j, i], v[j, i]
            if smooth > 0:
                self.ux[t], self.uy[t] = gaussian_filter(self.ux[t], smooth), gaussian_filter(self.uy[t], smooth)
        self.PX, self.PY, self.J = (np.empty((nt + 1, n, n), np.float32) for _ in range(3))
        _pile_back(self.ux, self.uy, half, self.PX, self.PY, self.J)
        self.box = np.empty((len(path) - 1, 4))
        _pile_forward(path, clock, b, self.ux, self.uy, half, self.box)


@njit(cache=True, fastmath=True)
def _lay(path, clock, B, T, x0, dx, H, nl, top, sid, xi, box, PX, PY, PJ, phalf):
    """Lay a rope (half-width B, thickness T in the middle, step by step) along a path onto
    columns of paint.  Each column keeps its layers: top height, place along the
    path, place across the rope.  The grid is the finished pile's: `PX`, `PY` say
    where each column was at the time (Slump), and a layer is thinned by what its
    column spreads after.  With a single time in them, nothing moves."""
    m = path.shape[0]
    n = H.shape[0]
    maxl = top.shape[2]
    nt, pn = PX.shape[0] - 1, PX.shape[1]
    pdx = 2 * phalf / pn
    for k in range(m - 1):
        q0x, q0y, q1x, q1y = path[k, 0], path[k, 1], path[k + 1, 0], path[k + 1, 1]
        t0x, t0y = np.cos(path[k, 2]), np.sin(path[k, 2])
        t1x, t1y = np.cos(path[k + 1, 2]), np.sin(path[k + 1, 2])
        pad = 2 + 0.15 * max(box[k, 1] - box[k, 0], box[k, 3] - box[k, 2]) / dx
        i0, i1 = max(int((box[k, 0] - x0) / dx - pad), 0), min(int((box[k, 1] - x0) / dx + pad + 1), n)
        j0, j1 = max(int((box[k, 2] - x0) / dx - pad), 0), min(int((box[k, 3] - x0) / dx + pad + 1), n)
        tt = clock[k] * nt
        it = min(int(tt), nt - 1) if nt > 0 else 0
        ft = tt - it
        for j in range(j0, j1):
            yf = x0 + (j + 0.5) * dx
            for i in range(i0, i1):
                x = x0 + (i + 0.5) * dx
                y = yf
                J = 1.0
                if nt > 0:                           # where this column is now
                    fx, fy = (x + phalf) / pdx - 0.5, (y + phalf) / pdx - 0.5
                    x = (1 - ft) * _at(PX[it], fx, fy) + ft * _at(PX[it + 1], fx, fy)
                    y = (1 - ft) * _at(PY[it], fx, fy) + ft * _at(PY[it + 1], fx, fy)
                f0 = (x - q0x) * t0x + (y - q0y) * t0y
                f1 = (x - q1x) * t1x + (y - q1y) * t1y
                if f0 < 0 or f1 >= 0:
                    continue
                u = f0 / (f0 - f1 + 1e-30)
                qx, qy = q0x + u * (q1x - q0x), q0y + u * (q1y - q0y)
                tx, ty = t0x + u * (t1x - t0x), t0y + u * (t1y - t0y)
                b0, thick = B[k] + u * (B[k + 1] - B[k]), T[k] + u * (T[k + 1] - T[k])
                e = (-(x - qx) * ty + (y - qy) * tx) / b0
                if abs(e) >= 1.0:
                    continue
                if nt > 0:
                    J = (1 - ft) * _at(PJ[it], fx, fy) + ft * _at(PJ[it + 1], fx, fy)
                L = nl[j, i]
                H[j, i] += thick * J * np.sqrt(1.0 - e * e) + 1e-9
                if L == maxl:                        # out of room: the lowest layer, seen by no
                    for q in range(maxl - 1):        # one, makes way
                        top[j, i, q] = top[j, i, q + 1]
                        sid[j, i, q] = sid[j, i, q + 1]
                        xi[j, i, q] = xi[j, i, q + 1]
                    L -= 1
                top[j, i, L], sid[j, i, L], xi[j, i, L] = H[j, i], k + u, e
                nl[j, i] = L + 1


@njit(cache=True, fastmath=True, inline="always")
def _rope_ink(s, e, eta, path, share, xb, yb, S, lim, cell, dx_, dy_, dr2, dk):
    """Ink of a thread at step s of its path, e across it and eta up it (-1..1).  The
    thread reaches the canvas without twisting: bending into the way it is laid turns
    the side that faced back to face up, so what shows on top changes as the rope goes
    round."""
    m = path.shape[0]
    k = min(max(int(s), 0), m - 2)
    f = s - k
    th = path[k, 2] + f * (path[k + 1, 2] - path[k, 2])
    ct, st = np.cos(th), np.sin(th)
    X, Y = -e * st - eta * ct, e * ct - eta * st
    return _feed_ink(share[k] + f * (share[k + 1] - share[k]), np.arctan2(Y, X), min(np.sqrt(X * X + Y * Y), 1.0),
                     xb, yb, S, lim, cell, dx_, dy_, dr2, dk)


@njit(parallel=True, cache=True, fastmath=True)
def _rope_slopes(nl, sid, xi, NEAR):
    """How the place along and across the thread on top changes from column to column:
    (along, x), (along, y), (across, x), (across, y).  Columns whose places along it
    are closer than NEAR steps (there) see the same piece."""
    n = nl.shape[0]
    g = np.zeros((n, n, 4), np.float32)
    for j in prange(n):
        for i in range(n):
            if nl[j, i] == 0:
                continue
            s0, e0 = sid[j, i, nl[j, i] - 1], xi[j, i, nl[j, i] - 1]
            near = NEAR[int(s0)]
            for ax in range(2):
                c = 0
                for d in (-1, 1):
                    jj, ii = int(j) + d * ax, i + d * (1 - ax)
                    if 0 <= ii < n and 0 <= jj < n and nl[jj, ii] > 0:
                        q = nl[jj, ii] - 1
                        if abs(sid[jj, ii, q] - s0) < near:
                            g[j, i, ax] += d * (sid[jj, ii, q] - s0)
                            g[j, i, 2 + ax] += d * (xi[jj, ii, q] - e0)
                            c += 1
                if c == 2:
                    g[j, i, ax] *= 0.5
                    g[j, i, 2 + ax] *= 0.5
    return g


@njit(parallel=True, cache=True, fastmath=True)
def _rope_colours(idx, skin, H, H0, nl, top, sid, xi, g, path, share, xb, yb, S, lim, cell,
                  dx_, dy_, dr2, dk):
    """Ink of every level of every column of a pile of rope, and of its skin: at each
    sample, of the pieces on top of the columns around, the one laid last that reaches it."""
    nz, n, _ = idx.shape
    for j in prange(n):
        for i in range(n):
            L = nl[j, i]
            for l in range(nz - 1 if L > 0 else 0):
                z = (l + 0.5) / nz * H[j, i]
                if z < H0[j, i]:
                    continue                          # the blob underneath keeps its colours
                q = L - 1
                while q > 0 and z <= top[j, i, q - 1]:
                    q -= 1
                lo = top[j, i, q - 1] if q > 0 else H0[j, i]
                e = xi[j, i, q]
                eta = np.sqrt(1.0 - e * e) * (2 * (z - lo) / (top[j, i, q] - lo + 1e-15) - 1)
                idx[l, j, i] = _rope_ink(sid[j, i, q], e, eta, path, share, xb, yb, S, lim, cell,
                                         dx_, dy_, dr2, dk)
            near = L > 0
            for d in range(9):
                jj, ii = int(j) + d // 3 - 1, i + d % 3 - 1
                if not near and 0 <= ii < n and 0 <= jj < n and nl[jj, ii] > 0:
                    near = True
            if not near:
                continue
            for q in range(SUB * SUB):
                a, b = _within(i, j, q, SUB)
                s = e = -1.0
                for d in range(9):
                    jj, ii = int(j) + d // 3 - 1, i + d % 3 - 1
                    if not (0 <= ii < n and 0 <= jj < n) or nl[jj, ii] == 0:
                        continue
                    m = nl[jj, ii] - 1
                    u, v = a - (d % 3 - 1), b - (d // 3 - 1)
                    s1 = sid[jj, ii, m] + u * g[jj, ii, 0] + v * g[jj, ii, 1]
                    e1 = xi[jj, ii, m] + u * g[jj, ii, 2] + v * g[jj, ii, 3]
                    if abs(e1) < 1.0 and s1 > s:
                        s, e = s1, e1
                if s < 0:                             # just past the edge of what is on top here
                    if L > 1:
                        s, e = sid[j, i, L - 2], xi[j, i, L - 2]
                    elif L == 1 and H0[j, i] <= 0:
                        s, e = sid[j, i, 0], xi[j, i, 0]
                    else:
                        continue
                skin[SUB * j + q // SUB, SUB * i + q % SUB] = _rope_ink(
                    s, e, np.sqrt(1.0 - e * e), path, share, xb, yb, S, lim, cell, dx_, dy_, dr2, dk)


class _Stack:
    """Columns of paint on a square grid, to lay ropes and ribbons on."""

    def __init__(self, n, x, base=None, maxlay=28):
        self.n, self.x = n, x
        self.dx = x[1] - x[0]
        self.x0 = x[0] - 0.5 * self.dx
        self.H = np.zeros((n, n))
        self.base = base
        if base is not None:
            self.H[:] = base[1]
        self.H0 = self.H.copy()
        self.nl = np.zeros((n, n), np.int64)
        self.top = np.zeros((n, n, maxlay), np.float32)
        self.sid = np.zeros((n, n, maxlay), np.float32)
        self.xi = np.zeros((n, n, maxlay), np.float32)

    def lay_rope(self, path, pour, flatten, at=(0.0, 0.0), vrange=(0.0, 1.0), slump=None):
        """The rope of a Pour, flattened (wider by `flatten`, thinner by as much), that
        carries the shares `vrange` of what the blob is fed."""
        self.path = path.copy()
        self.path[:, 0] += at[0]
        self.path[:, 1] += at[1]
        self.share, self.ds = vrange[0] + (vrange[1] - vrange[0]) * pour.share, pour.ds
        b = pour.a * flatten
        if slump is None:
            p, q, w = self.path[:-1, :2], self.path[1:, :2], b[:-1]
            box = np.stack([np.minimum(p, q)[:, 0] - w, np.maximum(p, q)[:, 0] + w,
                            np.minimum(p, q)[:, 1] - w, np.maximum(p, q)[:, 1] + w], 1)
            z = np.zeros((1, 2, 2), np.float32)
            PX = PY = J = z
            half = 1.0
        else:
            box, PX, PY, J, half = slump.box, slump.PX, slump.PY, slump.J, slump.half
        _lay(self.path, pour.clock, b, 2 * pour.a / flatten, self.x0, self.dx, self.H, self.nl, self.top,
             self.sid, self.xi, box, PX, PY, J, half)

    def colours(self, feed):
        vox = _Voxels(self.n, feed.palette.source)
        if self.base is not None:                    # the blob underneath, squeezed to its share
            b, h0 = self.base
            vox.skin[:] = b.skin
            for l in range(NZ - 1):
                with np.errstate(divide="ignore", invalid="ignore"):
                    s = np.where(h0 > 0, (l + 0.5) / NZ * self.H / np.maximum(h0, 1e-15), 2.0)
                q = np.clip((s * NZ).astype(int), 0, NZ - 2)
                v = np.take_along_axis(b.idx, q[None], 0)[0]
                vox.idx[l] = np.where(s <= 1.0 + 1e-9, v, vox.none)
        _rope_colours(vox.idx, vox.skin, self.H, self.H0, self.nl, self.top, self.sid, self.xi,
                      _rope_slopes(self.nl, self.sid, self.xi, 8 * self.dx / self.ds),
                      self.path, self.share,
                      *feed.arrays(), *feed.palette.arrays(fill=True))
        return vox, self.H


def _finish(h, V, x, soft):
    """Level the rope-sized bumps a little (surface tension does so within ~0.05 s)
    without spilling past the ropes' outline, and give the blob its exact volume."""
    dx = x[1] - x[0]
    h = gaussian_filter(h, soft / dx, mode="constant") * (h > 0)
    return h * (V / max(h.sum() * dx * dx, 1e-30))


def coiled_thread(K, feed, D, pour, wander, seed=0, flatten=1.25, cap=0.8, res=6e-6):
    """A pile of coiled thread (a Pour) of the volume of a drop of diameter D.  The
    hand drifts by `wander` meanwhile, and the pile slumps under its own weight as it
    grows, to stand cap x D tall in the end: the older coils are carried outward and
    stretched, the last ones lie on top as they fell."""
    V, neat = pour.V, not pour.even                  # (coils of an even flow stay as in round 10)
    path = rope_path(None, None, seed=seed, wander=wander, pour=pour)
    if neat:
        pour.round_ends(flatten)
    reach = (np.hypot(path[:, 0], path[:, 1]) + pour.a * flatten).max()
    half = 1.12 * max(np.sqrt(2.0 * V / (np.pi * cap * D)) + 0.6 * wander, reach)
    sl = Slump(path, pour, flatten, cap * D, half, smooth=1.5 if neat else 0.0)
    n, x = _grid(half, res)
    st = _Stack(n, x)
    st.lay_rope(path, pour, flatten, slump=sl)
    vox, H = st.colours(feed)
    k = (np.arange(n) + 0.5) / n * sl.h.shape[0] - 0.5
    X, Y = np.meshgrid(k, k)
    # the pile itself, without its ropes' bumps
    if neat:                                         # inside the threads' outline, with a rounded foot
        h = np.maximum(map_coordinates(gaussian_filter(sl.h, 1.0), [Y, X], order=3, mode="nearest"), 0.0)
        on = gaussian_filter((H > 0).astype(np.float32), 0.06e-3 / res) > 0.5
        h *= np.sqrt(1.0 - (1.0 - np.clip(distance_transform_edt(on) * res / 0.25e-3, 0.0, 1.0)) ** 2)
    else:
        h = _bilinear(sl.h, X, Y)
        h = np.where(distance_transform_edt(H <= 0) < 0.05e-3 / res, h, 0.0)
    h *= V / (h.sum() * (x[1] - x[0]) ** 2)
    return Blob(K, vox, h, half, "coil", dict(a=pour.ends,
                                              Rc=(float(pour.Rc[0]), float(pour.Rc[-1])), turns=round(pour.turns(), 1),
                                              R=float(np.sqrt((h > 0.02 * h.max()).sum() / np.pi) * (x[1] - x[0])),
                                              laid=float(H.sum() * (x[1] - x[0]) ** 2 / V)))


def drizzle(K, feed, V, a, Rc, U, points, times, seed=0, flatten=1.25, res=7e-6, pour=None):
    """The same thread from a knife moving over the canvas: `points` (m, 2) relative to
    the blob's centre, reached at `times`.  Slower than the thread lands (U) it coils
    and loops, near that speed it waves, faster it is laid straight.  `pour`: a Pour
    from a knife that runs dry (a, Rc, U are then not used), instead of a steady one."""
    P, T = np.asarray(points, float), np.asarray(times, float)
    T = (T - T[0]) / (T[-1] - T[0])
    fx, fy = PchipInterpolator(T, P[:, 0]), PchipInterpolator(T, P[:, 1])
    knife = lambda u: (fx(u), fy(u))
    if pour is not None:
        path = rope_path(None, None, seed=seed, knife=knife, pour=pour)
        pour.round_ends(flatten)
        a, aw = float(np.median(pour.a)), float(pour.a.max())
        info = dict(a=pour.ends, Rc=(float(pour.Rc[0]), float(pour.Rc[-1])),
                    length=float(pour.ds.sum()), landing_speed=U)
    else:
        L = V / (np.pi * a * a)
        path = rope_path(L, Rc, seed=seed, knife=knife)
        pour, aw = Pour(V, a, Rc), a
        info = dict(a=a, Rc=Rc, length=L, landing_speed=U)
    reach = np.abs(path[:, :2]).max() + aw * flatten
    n, x = _grid(1.02 * reach, res)
    st = _Stack(n, x, maxlay=16)
    st.lay_rope(path, pour, flatten)
    vox, h = st.colours(feed)
    return Blob(K, vox, _finish(h, V, x, 0.35 * a * flatten), 1.02 * reach, "drizzle", info)


# -- drops on drops -------------------------------------------------------------


@njit(parallel=True, cache=True, fastmath=True)
def _stack_heights(n, x, cx, cy, b, p, T, B, H):
    """Heights as drops land one after another: B[m] is the pile under drop m once it
    has pushed the older paint aside (area-preserving, radius p), H the pile after."""
    N = cx.size
    prev = np.zeros((n, n), np.float32)
    d = x[1] - x[0]
    x0 = x[0]
    for m in range(N):
        for j in prange(n):
            for i in range(n):
                ax, ay = x[i] - cx[m], x[j] - cy[m]
                r2 = ax * ax + ay * ay
                q = r2 - p[m] * p[m]
                v = 0.0
                if q > 0:
                    s = np.sqrt(q / r2)
                    fx = (cx[m] + ax * s - x0) / d
                    fy = (cy[m] + ay * s - x0) / d
                    ii, jj = int(np.floor(fx)), int(np.floor(fy))
                    if 0 <= ii < n - 1 and 0 <= jj < n - 1:
                        u, w = fx - ii, fy - jj
                        v = (1 - w) * ((1 - u) * prev[jj, ii] + u * prev[jj, ii + 1]) \
                            + w * ((1 - u) * prev[jj + 1, ii] + u * prev[jj + 1, ii + 1])
                B[m, j, i] = v
                t = T[m] * (1 - r2 / (b[m] * b[m]))
                H[j, i] = v + (t if t > 0 else 0.0)
        prev[:] = H


@njit(cache=True, fastmath=True, inline="always")
def _between(a, x, y, x0, d):
    """Bilinear value of a at x, y; -1 outside its grid."""
    n = a.shape[0]
    fx, fy = (x - x0) / d, (y - x0) / d
    if fx < 0 or fy < 0 or fx >= n - 1 or fy >= n - 1:
        return -1.0
    i, j = int(fx), int(fy)
    u, w = fx - i, fy - j
    return (1 - w) * ((1 - u) * a[j, i] + u * a[j, i + 1]) + w * ((1 - u) * a[j + 1, i] + u * a[j + 1, i + 1])


@njit(parallel=True, cache=True, fastmath=True)
def _stack_fill(idx, skin, x, cx, cy, b, p, ink, px, py, turn, B, H, S, lim, cell, dx_, dy_, dr2, dk):
    nz, n, _ = idx.shape
    N = cx.size
    d, x0 = x[1] - x[0], x[0]
    for j in prange(n):
        for i in range(n):
            if H[j, i] <= 0:
                continue
            for l in range(nz):
                skinned = l == nz - 1
                ns = SUB if skinned else 1
                for q in range(ns * ns):
                    X, Y = _within(i, j, q, ns)
                    X, Y = x[i] + X * d, x[j] + Y * d
                    z = (1.0 - 1e-6) * max(_between(H, X, Y, x0, d), 0.0) if skinned else (l + 0.5) / nz * H[j, i]
                    hit = 0
                    for m in range(N - 1, -1, -1):
                        hit = m
                        if m == 0:
                            break
                        bot = _between(B[m], X, Y, x0, d)
                        if bot < 0:
                            break
                        ax, ay = X - cx[m], Y - cy[m]
                        r2 = ax * ax + ay * ay
                        if r2 < b[m] * b[m] and (skinned or z >= bot):
                            break                     # inside the drop that landed m-th (or on it)
                        t = r2 - p[m] * p[m]
                        if t <= 0:
                            break
                        t = np.sqrt(t / r2)           # where this paint was before it was pushed
                        X, Y = cx[m] + ax * t, cy[m] + ay * t
                    if ink[hit] >= 0:
                        k = ink[hit] if dk[0] >= 0 else ONE_DROP | (hit % 1000 << 6) | ink[hit]
                    else:                             # a drop of partly mixed paint
                        ax, ay = X - cx[hit], Y - cy[hit]
                        c, s = np.cos(turn[hit]), np.sin(turn[hit])
                        k = _palette_ink(px[hit] + c * ax - s * ay, py[hit] + s * ax + c * ay,
                                         S, lim, cell, dx_, dy_, dr2, dk)
                    if skinned:
                        skin[SUB * j + q // SUB, SUB * i + q % SUB] = k
                    else:
                        idx[l, j, i] = k


def puddle_profile(mask, V, x, rim):
    """Thickness of a puddle of volume V with this outline: flat, falling off within
    `rim` of its edge like a drop's side."""
    dx = x[1] - x[0]
    d = distance_transform_edt(mask) * dx
    h = np.sqrt(np.clip(1.0 - np.clip(1.0 - d / rim, 0.0, 1.0) ** 2, 0.0, 1.0))
    h = gaussian_filter(h, 0.08 * rim / dx) * mask
    return h * (V / (h.sum() * dx * dx))


def drops_on_drops(K, palette, inks, weights, D, spread, count=24, seed=0, uneven=0.6, scatter=0.45,
                   drift=0.0, drift_deg=0.0, sink=0.8, mixed=0.3, contrast=None, res=6e-6):
    """Small drops falling one after another on the same spot.

    The paint rests as a puddle of a given height, so every drop needs its own area:
    it lands as a cap, clears the middle `sink` share of its footprint and pushes the
    paint there aside, keeping its area (the marbling map, |x - c|^2 = |y - c|^2 +
    p^2).  Older drops end up as crescents and threads between the newer ones.
    Each drop is one paint, except a share `mixed` that carries partly mixed paint.
    `uneven`: spread of the drops' sizes (std of ln volume); `scatter`: of where they
    land, in radii of the puddle at the time; `drift`, `drift_deg`: how far and which
    way the knife moves meanwhile, in final radii; `contrast`: lightness of each ink:
    neighbours in time then tend to differ in it."""
    rng = np.random.default_rng([int(seed), 7004])
    V, Rf = np.pi * D ** 3 / 6, spread * D
    N = int(count)
    vol = np.exp(rng.normal(0, uneven, N))
    vol[0] = max(vol[0], 1.0)
    vol *= V / vol.sum()
    w = np.asarray(weights, float) / np.sum(weights)
    ink = []
    for m in range(N):                              # never the same paint twice running
        q = np.array([0.0 if ink and k == ink[-1] else wk for k, wk in zip(inks, w)])
        if contrast is not None and ink:
            q = q * np.array([0.12 + abs(contrast[k] - contrast[ink[-1]]) for k in inks])
        ink.append(int(inks[int(rng.choice(len(inks), p=q / q.sum()))]))
    ink = np.array(ink, np.int64)
    p = Rf * np.sqrt(vol / V)                       # its own area in the puddle
    b = p / np.sqrt(sink)
    R = Rf * np.sqrt(np.cumsum(vol) / V)
    go = np.array([np.cos(np.deg2rad(drift_deg)), np.sin(np.deg2rad(drift_deg))]) * drift * Rf
    cx, cy = np.empty(N), np.empty(N)
    for m in range(N):
        o = rng.normal(0, scatter, 2) * (R[m - 1] if m else 0.0)
        o *= min(1.0, 0.92 * (R[m - 1] if m else 0.0) / max(np.hypot(*o), 1e-12))
        cx[m], cy[m] = o + go * (np.sum(vol[:m]) / V - 0.5)
    T = 2 * vol / (np.pi * b ** 2)
    is_mixed = rng.uniform(size=N) < mixed
    px, py = rng.uniform(-1, 1, N) * 0.35 * palette.size, rng.uniform(-1, 1, N) * 0.35 * palette.size
    turn = rng.uniform(0, 2 * np.pi, N)
    ink[is_mixed] = -1
    half = 1.12 * Rf + 0.55 * drift * Rf + 0.25 * scatter * Rf + b.max() * 0.3
    n, x = _grid(half, res)
    B = np.zeros((N, n, n), np.float32)
    H = np.zeros((n, n), np.float32)
    _stack_heights(n, x, cx, cy, b, p, T, B, H)
    vox = _Voxels(n, palette.source)
    _stack_fill(vox.idx, vox.skin, x, cx, cy, b, p, ink, px, py, turn, B, H, *palette.arrays(fill=True))
    h = puddle_profile(H > 0.02 * V / (np.pi * Rf ** 2), V, x, min(0.75 * Rf, 1.6e-3))
    return Blob(K, vox, h, half, "stack", dict(count=N, R=Rf))


# -- a lump of the mixed paint ---------------------------------------------------


@njit(parallel=True, cache=True, fastmath=True)
def _dollop_fill(idx, skin, u1, a0, a1, g0, g1, shear, ca, sa, S, lim, cell, dx_, dy_, dr2, dk):
    nz, n, _ = idx.shape
    du = u1[1] - u1[0]
    for j in prange(n):
        for i in range(n):
            if u1[i] ** 2 + u1[j] ** 2 >= 1.0:
                continue
            for l in range(nz):
                top = l == nz - 1
                zeta = 1.0 if top else (l + 0.5) / nz
                ns = SUB if top else 1
                for q in range(ns * ns):
                    x, y = _within(i, j, q, ns)
                    x, y = u1[i] + x * du, u1[j] + y * du
                    u = min(x * x + y * y, 1.0 - 1e-9)
                    f = np.sqrt((1.0 - (1.0 - u) ** (4.0 / 3.0)) / (u + 1e-12))
                    a, b = g0 * (x * ca + y * sa) * f, g1 * (-x * sa + y * ca) * f + shear * (zeta - 1.0)
                    k = _palette_ink(a0 + a * ca - b * sa, a1 + a * sa + b * ca, S, lim, cell, dx_, dy_, dr2, dk)
                    if top:
                        skin[SUB * j + q // SUB, SUB * i + q % SUB] = k
                    else:
                        idx[l, j, i] = k


def dollop(K, palette, at, D, spread, gather=(1.2, 2.2), heading=0.0, shear=0.5, res=6e-6):
    """A lump of the partly mixed paint, scraped up by the knife and let go: `gather` is
    how much palette (in drop diameters) was scraped together along and across the
    blade, `shear` how far the top of the lump slid over the bottom coming off."""
    R = spread * D
    V = np.pi * D ** 3 / 6
    n, x = _grid(1.02 * R, res)
    vox = _Voxels(n, palette.source)
    _dollop_fill(vox.idx, vox.skin, x / R, float(at[0]), float(at[1]), 0.5 * D * gather[0],
                 0.5 * D * gather[1], 0.5 * D * shear, np.cos(heading), np.sin(heading), *palette.arrays(fill=True))
    X, Y = np.meshgrid(x / R, x / R)
    h = 2 * V / (np.pi * R ** 2) * np.clip(1 - X ** 2 - Y ** 2, 0.0, None)
    return Blob(K, vox, h, 1.02 * R, "dollop", dict(R=R))


# ----------------------------------------------------------------------------
# from a scene file
# ----------------------------------------------------------------------------

METHODS = ("hang", "coil", "drizzle", "stack", "dollop")
MM = 1e-3


def make_palette(spec, inks, weights, cache=None):
    """The [palette] of a scene: the dabs' inks (indices) and amounts, how many dabs,
    how many strokes of the knife mixed them, and the knife.  `cache`: a folder to keep
    its strokes' maps in."""
    from .materials import GLOBAL
    return Palette(inks, weights, seed=spec.get("seed", 1), size=spec.get("size_mm", 24.0) * MM,
                   dabs=spec.get("dabs", 24), strokes=spec.get("strokes", 6),
                   blade=spec.get("blade_mm", GLOBAL["palette_blade"].value / MM) * MM,
                   depth=spec.get("depth_mm", GLOBAL["palette_depth"].value / MM) * MM, cache=cache)


def _drains(d):
    """The share of the paint on the knife that a thread uses up (0: a steady flow)."""
    from .materials import GLOBAL
    dry = d.get("runs_dry", 0.0)
    return float(GLOBAL["coil_runs_dry"].value if dry is True else dry)


def blob_volume(d):
    """Paint in the blob a [[drip]] asks for (m3): of a drop its diameter wide, or for a
    drizzle the rate it is poured at times how long (less if the knife runs dry)."""
    if d.get("pattern") == "drizzle":
        from .materials import GLOBAL
        t = d.get("times_s") or [0.0, d.get("duration_s", 1.0)]
        V = d.get("rate_mm3_s", GLOBAL["pour_rate"].value * 1e9) * 1e-9 * (t[-1] - t[0])
        dry = _drains(d)
        return V * 2 * dry / ((1 - dry) ** -2 - 1) if dry > 0 else V   # (its rate falls as (1 - dry v)^3)
    return np.pi * (d.get("diameter_mm", 2.0) * MM) ** 3 / 6


def form_blob(K, d, palette, spread, rho, knife_height, contrast=None, names=None, res=6e-6):
    """Run the small simulation a [[drip]] table `d` asks for (its `pattern` is one of
    METHODS) and return the Blob.  `spread`: radius a drop lands with, in diameters;
    `rho` (kg/m3): the paint's density; `knife_height` (m); `contrast`: lightness of
    each ink; `names`: ink name -> index."""
    from .materials import GLOBAL
    G = {k: p.value for k, p in GLOBAL.items()}
    kind, seed = d["pattern"], int(d.get("seed", 1))
    rng = np.random.default_rng([seed, 7000])
    V = blob_volume(d)
    D = (6 * V / np.pi) ** (1 / 3)
    film = d.get("film_mm", G["knife_film"] / MM) * MM
    wander = d.get("feed_wander_mm", G["feed_wander"] / MM) * MM
    gather = d.get("gather", G["dollop_gather"])
    # the spot the knife was loaded from, and how much of the palette round it is used
    if "load_mm" in d:
        at = np.array(d["load_mm"], float) * MM
    elif kind != "stack":
        reach = 0.5 * D * (max(gather) + 0.5) if kind == "dollop" else np.sqrt(V / (np.pi * film)) + wander
        at = palette.busiest(0.8 * min(reach, 0.5 * palette.size), rng)
    if kind == "stack":
        ink_ids = [names[n] for n in d["inks"]] if "inks" in d else sorted(set(palette.dab_ink.tolist()))
        w = d.get("weights") or [float(np.mean(palette.dab_ink == k)) + 0.02 for k in ink_ids]
        return drops_on_drops(K, palette, ink_ids, w, D, spread * d.get("widen", 1.0), count=d.get("count", 24), seed=seed,
                              uneven=d.get("uneven", 0.8), scatter=d.get("scatter", 0.45),
                              drift=d.get("drift_mm", 0.0) * MM / (spread * D), drift_deg=d.get("drift_deg", 0.0),
                              sink=d.get("sink", G["stack_sink"]), mixed=d.get("mixed", 0.3), contrast=contrast,
                              res=res)
    if kind == "dollop":
        return dollop(K, palette, at, D, spread, gather=gather, heading=np.deg2rad(d.get("heading_deg", 0.0)),
                      shear=d.get("shear", G["dollop_shear"]), res=res)
    feed = Feed(palette, at, V, film=film, wander=wander, seed=seed)
    mu = d.get("thread_Pa_s", G["thread_viscosity"])
    height = d["knife_mm"] * MM if "knife_mm" in d else knife_height
    pre, flat = G["coil_prefactor"], G["thread_flatten"]
    if kind == "hang":
        share = d.get("tail", G["hang_tail"])
        tail = None
        if share > 0:                                # the thread behind the drop: a trickle
            q = G["tail_rate"]
            a, _ = thread(q, height, mu, rho, 0.3 * G["thread_neck"])
            tail = dict(share=share, radius=a, coil=coil_radius(q, mu, rho, pre), seed=seed, flatten=flat,
                        round=d.get("round_ends", False))
        return hanging_drop(K, feed, D, spread, tip=np.deg2rad(d.get("tip_deg", G["hang_tip"])),
                            azimuth=np.deg2rad(d.get("tip_toward_deg", float(rng.uniform(0, 360)))),
                            tail=tail, res=res)
    q = d.get("rate_mm3_s", G["pour_rate"] * 1e9) * 1e-9
    a, U = thread(q, height, mu, rho, G["thread_neck"])
    Rc, dry = coil_radius(q, mu, rho, pre), _drains(d)
    if kind == "coil":
        pour = running_dry(q, V, dry, height, mu, rho, G["thread_neck"], pre) if dry > 0 else Pour(V, a, Rc)
        return coiled_thread(K, feed, D, pour, d.get("wander_mm", G["coil_wander"] / MM) * MM, seed=seed,
                             flatten=flat, cap=d.get("cap", G["coil_height"]), res=res)
    P = np.array(d["path_mm"], float) * MM
    T = d.get("times_s") or np.linspace(0, d.get("duration_s", 1.0), len(P))
    pour = None
    if dry > 0:                                      # the thread thins as the knife empties
        pour = running_dry(q, V, dry, height, mu, rho, G["thread_neck"], pre)
        U = (U, thread(q * (1 - dry) ** 3, height, mu, rho, G["thread_neck"])[1])
    return drizzle(K, feed, V, a, Rc, U, P, T, seed=seed, flatten=flat, res=1.2 * res, pour=pour)
