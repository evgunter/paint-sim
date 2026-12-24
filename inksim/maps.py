"""
Material maps: colour carried finer than the flow grid.

Pigment barely diffuses (about 1 um in 10 s), so the colour pattern of a piece is
the pattern the inks were laid down with, carried by the flow.  The flow itself is
smooth on the scale of the film thickness, but the colour is not: on the flow grid
every colour edge is spread over two or three cells, and fine streaks fade.

So instead of the colour alone, the solver also carries where each bit of ink came
from.  Origin coordinates are smooth wherever the flow is, so the flow grid holds
them well, and the renderer evaluates the original (analytic) pattern there at
print resolution: lines can be much finer than a cell.

Each "label" is a body of ink with its own pattern: the knife-dragged base film
(label 0, the whole canvas) and every patterned drip (labels 1, 2, ..., each on a
patch around where its ink is).  Per sigma layer a label carries

    phi                                the fraction of the layer that is its ink
    phi * X0, phi * Y0, phi * zeta0    its origin coordinates

transported with the solver's own layer fluxes and the same conservative scheme as
the colour, so where parcels mix their origins average, weighted by amount.  (Each
label carries its own phi: the scheme's limiter is not additive, so a share
inferred as 1 - the others would drift by a few per cent, and the base film's
coordinates with it.)  Drops' origins are their post-impact puddle coordinates (x, y from the landing
point, zeta0 = height in the drop); the base film's are its position and height
at the start.

The renderer takes, per pixel and layer, the labels present (weights sharpened
from phi, so edges between labels are crisp at the phi = 1/2 contour) and
evaluates their patterns at the interpolated origins.  The coarse colour still
drives the physics (density, viscosity, surface tension) and gives the flow aid.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

from .lookup import add_flat, keep_heaviest, linear3, map_coordinates
from .solver import transport


class Patch:
    """A label's fields on the grid rectangle rows j0:j1, columns i0:i1."""

    def __init__(self, label, rect, f):
        self.label = int(label)
        self.j0, self.j1, self.i0, self.i1 = (int(v) for v in rect)
        self.f = f                      # (4, Lz, j1 - j0, i1 - i0): phi, phi X0, phi Y0, phi zeta0

    @property
    def rect(self):
        return (self.j0, self.j1, self.i0, self.i1)

    def resize(self, rect):
        """Move to a new rectangle, keeping the overlap (new area starts empty)."""
        j0, j1, i0, i1 = (int(v) for v in rect)
        if (j0, j1, i0, i1) == self.rect:
            return
        f = np.zeros(self.f.shape[:2] + (j1 - j0, i1 - i0), self.f.dtype)
        a0, a1 = max(j0, self.j0), min(j1, self.j1)
        b0, b1 = max(i0, self.i0), min(i1, self.i1)
        if a1 > a0 and b1 > b0:
            f[:, :, a0 - j0:a1 - j0, b0 - i0:b1 - i0] = \
                self.f[:, :, a0 - self.j0:a1 - self.j0, b0 - self.i0:b1 - self.i0]
        self.f = f
        self.j0, self.j1, self.i0, self.i1 = j0, j1, i0, i1


class BasePattern:
    """The knife-dragged base film: the puddles seen back through the strokes."""

    def __init__(self, puddles, strokes):
        self.puddles = puddles
        self.strokes = list(strokes)

    def __call__(self, X0, Y0, zeta):
        Xs, Ys = X0, Y0
        for st in reversed(self.strokes):
            Xs, Ys = st.inverse(Xs, Ys, zeta)
        return self.puddles(Xs, Ys)


class MaterialMaps:
    BAND = 3          # cells: material this close to a patch edge makes the patch grow
    GROW = 16         # cells added when it does
    MARGIN = 6        # cells kept around a label's material when a patch is fitted
    TOL = 1e-5        # phi below this counts as no material

    def __init__(self, N, Lz, dx, fa=None):
        self.N, self.Lz, self.dx, self.fa = N, Lz, dx, fa
        x = (np.arange(N) + 0.5) * dx
        X, Y = np.meshgrid(x, x)
        zeta = (np.arange(Lz) + 0.5) / Lz
        self.base = np.empty((4, Lz, N, N))          # phi0, phi0 X0, phi0 Y0, phi0 zeta0
        self.base[0] = 1.0
        self.base[1] = X[None]
        self.base[2] = Y[None]
        self.base[3] = zeta[:, None, None]
        self._work = None
        self.patches = []
        self.patterns = {}        # label -> pattern(X0, Y0, zeta0) -> (K, ...) ink fractions
        self.info = {}            # label -> dict about the label (kind, centre, radius, ...)
        self.next_label = 1

    # -- flow ---------------------------------------------------------------
    def transport(self, h, hn, qx, qy, dt, dx):
        """One step with the solver's effective layer fluxes (see ThinFilmSim.step)."""
        if self._work is None or self._work.shape != self.base.shape:
            self._work = np.empty_like(self.base)
        rate = np.empty(h.shape)
        transport(self.base, h, hn, qx, qy, dt, dx, self._work, rate)
        self.base, self._work = self._work, self.base
        for P in self.patches:
            j0, j1, i0, i1 = P.rect
            qxs = np.array(qx[:, j0:j1, i0:i1 + 1])
            qys = np.array(qy[:, j0:j1 + 1, i0:i1])
            qxs[:, :, 0] = 0.0                       # the patch edge is a wall; nothing reaches
            qxs[:, :, -1] = 0.0                      # it (patches grow first, see check_edges)
            qys[:, 0, :] = 0.0
            qys[:, -1, :] = 0.0
            out = np.empty_like(P.f)
            transport(P.f, np.ascontiguousarray(h[j0:j1, i0:i1]), np.ascontiguousarray(hn[j0:j1, i0:i1]),
                      qxs, qys, dt, dx, out, np.empty((j1 - j0, i1 - i0)))
            P.f = out
        self.check_edges()

    def check_edges(self):
        """Grow a patch on any side its ink has come within BAND cells of."""
        B, N, G = self.BAND, self.N, self.GROW
        for P in self.patches:
            phi = P.f[0]
            j0, j1, i0, i1 = P.rect
            g = [0, 0, 0, 0]
            if j0 > 0 and np.abs(phi[:, :B]).max() > self.TOL:
                g[0] = G
            if j1 < N and np.abs(phi[:, -B:]).max() > self.TOL:
                g[1] = G
            if i0 > 0 and np.abs(phi[:, :, :B]).max() > self.TOL:
                g[2] = G
            if i1 < N and np.abs(phi[:, :, -B:]).max() > self.TOL:
                g[3] = G
            if any(g):
                P.resize((max(j0 - g[0], 0), min(j1 + g[1], N), max(i0 - g[2], 0), min(i1 + g[3], N)))

    def fit(self, P, margin=None):
        """Shrink (or grow) a patch to its ink plus a margin."""
        m = self.MARGIN if margin is None else margin
        phi = np.abs(P.f[0]).max(0)
        rows = np.nonzero(phi.max(1) > self.TOL)[0]
        cols = np.nonzero(phi.max(0) > self.TOL)[0]
        if rows.size == 0:
            return
        N = self.N
        P.resize((max(P.j0 + rows[0] - m, 0), min(P.j0 + rows[-1] + 1 + m, N),
                  max(P.i0 + cols[0] - m, 0), min(P.i0 + cols[-1] + 1 + m, N)))

    # -- things done to the film --------------------------------------------
    def remap(self, coords, keep=None):
        """Move every label with a map given by its inverse: coords (cell units, whole
        grid) is where the ink now at each cell came from, one array for all layers or
        a list with one per layer.  Where `keep` (optional mask), the ink stays put."""
        Lz, N = self.Lz, self.N
        cl = list(coords) if isinstance(coords, (list, tuple)) else [coords] * Lz
        nb = np.empty_like(self.base)
        for l in range(Lz):
            for k in range(4):
                v = map_coordinates(self.base[k, l], cl[l], order=1, mode="nearest")
                nb[k, l] = v if keep is None else np.where(keep, self.base[k, l], v)
        self.base = nb
        self._work = None
        distinct = []
        for co in cl:
            if not any(co is d for d in distinct):
                distinct.append(co)
        for P in self.patches:
            self.fit(P, margin=1)
            j0, j1, i0, i1 = P.rect
            # where this label's ink can be afterwards: cells whose source lies in its patch
            mask = np.zeros((N, N), bool)
            for co in distinct:
                ins = (co[0] > j0 - 1.0) & (co[0] < j1) & (co[1] > i0 - 1.0) & (co[1] < i1)
                mask |= ins if keep is None else (ins & ~keep)
            if keep is not None:
                mask[j0:j1, i0:i1] |= keep[j0:j1, i0:i1]
            rows = np.nonzero(mask.any(1))[0]
            cols = np.nonzero(mask.any(0))[0]
            if rows.size == 0:
                continue
            m = self.MARGIN
            a0, a1 = max(rows[0] - m, 0), min(rows[-1] + 1 + m, N)
            b0, b1 = max(cols[0] - m, 0), min(cols[-1] + 1 + m, N)
            old = Patch(P.label, P.rect, P.f)
            old.resize((a0, a1, b0, b1))              # old fields on the new rectangle
            out = np.zeros_like(old.f)
            off = np.array([j0, i0], float)[:, None, None]
            kp = None if keep is None else keep[a0:a1, b0:b1]
            for l in range(Lz):
                cp = cl[l][:, a0:a1, b0:b1] - off
                for k in range(4):
                    v = map_coordinates(P.f[k, l], cp, order=1, mode="constant", cval=0.0)
                    out[k, l] = v if kp is None else np.where(kp, old.f[k, l], v)
            P.j0, P.j1, P.i0, P.i1 = a0, a1, b0, b1
            P.f = out
            self.fit(P)

    def land(self, F, sub, n_sub, xr, yr, pattern=None, info=None):
        """Columns in a landing drop's footprint F = (j0, j1, i0, i1): the (already
        pushed) film goes to the bottom, the drop's ink on top.  sub lists, per sigma
        layer and sub-sample, (l, in_film, lf, zd) on the footprint, as deposit_drop
        builds them.  With a pattern, the drop's ink becomes a new label."""
        fj0, fj1, fi0, fi1 = F

        def column_remap(G, sl):
            out = np.zeros_like(G)
            for l, in_film, lf, _ in sub:
                film = np.take_along_axis(G, lf[sl][None, None].astype(np.intp), axis=1)[:, 0]
                out[:, l] += np.where(in_film[sl][None], film, 0.0)
            return out / n_sub

        full = (slice(None), slice(None))
        self.base[:, :, fj0:fj1, fi0:fi1] = column_remap(self.base[:, :, fj0:fj1, fi0:fi1], full)
        for P in self.patches:
            a0, a1 = max(fj0, P.j0), min(fj1, P.j1)
            b0, b1 = max(fi0, P.i0), min(fi1, P.i1)
            if a1 <= a0 or b1 <= b0:
                continue
            ps = (slice(a0 - P.j0, a1 - P.j0), slice(b0 - P.i0, b1 - P.i0))
            P.f[:, :, ps[0], ps[1]] = column_remap(P.f[:, :, ps[0], ps[1]],
                                                    (slice(a0 - fj0, a1 - fj0), slice(b0 - fi0, b1 - fi0)))
        if pattern is None:
            return None
        f = np.zeros((4, self.Lz, fj1 - fj0, fi1 - fi0))
        for l, in_film, lf, zd in sub:
            d = (~in_film).astype(float)
            f[0, l] += d
            f[1, l] += d * xr
            f[2, l] += d * yr
            f[3, l] += d * zd
        f /= n_sub
        label = self.next_label
        self.next_label += 1
        P = Patch(label, F, f)
        self.patches.append(P)
        self.patterns[label] = pattern
        self.info[label] = info or {}
        self.fit(P)
        return label

    # -- saving --------------------------------------------------------------
    def arrays(self, dtype=np.float32):
        d = dict(maps_base=self.base.astype(dtype),
                 maps_rects=np.array([[P.label, *P.rect] for P in self.patches], np.int64).reshape(-1, 5),
                 maps_next=self.next_label)
        for n, P in enumerate(self.patches):
            d[f"maps_p{n}"] = P.f.astype(dtype)
        return d

    def load(self, st, dtype=np.float64):
        """Fields from a saved state (patterns stay as registered)."""
        self.base = np.asarray(st["maps_base"], dtype)
        self._work = None
        self.patches = [Patch(r[0], r[1:], np.asarray(st[f"maps_p{n}"], dtype))
                        for n, r in enumerate(np.asarray(st["maps_rects"]))]
        if "maps_next" in st:
            self.next_label = int(st["maps_next"])

    def smoothed(self, cells):
        """A copy to draw from: every body's shares and origins averaged over about `cells` cells
        (std).  A sheet of paint thinner than a cell is met in one row of cells after the other
        and shows as a row of beads; averaged over a cell, it is an even line.  Shares and
        origins go together (they are kept as sums over each cell), so means stay true."""
        m = object.__new__(type(self))
        m.__dict__.update(self.__dict__)
        s = (0, 0, float(cells), float(cells))
        m.base = gaussian_filter(np.asarray(self.base, np.float32), s, mode="nearest")
        m.patches = [Patch(P.label, P.rect, gaussian_filter(np.asarray(P.f, np.float32), s, mode="constant"))
                     for P in self.patches]
        m._work = None
        return m

    def get_ready(self):
        """Work out now what the painted blobs otherwise work out when they are first looked at
        (before a picture's tiles are shared out, so that it is done once)."""
        for p in self.patterns.values():
            paint = getattr(p, "paint", None)
            if paint is not None and not getattr(paint, "ready", True):
                paint.prepare(p)

    def forget_colours(self):
        """Let go of what the painted blobs worked out for a picture; the next one works it out again."""
        for p in self.patterns.values():
            if hasattr(getattr(p, "paint", None), "forget"):
                p.paint.forget()

    @classmethod
    def from_state(cls, st, patterns, fa=None, info=None):
        """Read-only maps for rendering a saved state (float32 fields)."""
        base = st["maps_base"]
        m = cls.__new__(cls)
        m.Lz, m.N = base.shape[1], base.shape[2]
        m.dx = float(st["dx"])
        m.fa = fa
        m.base = np.asarray(base, np.float32)
        m._work = None
        m.patches = [Patch(r[0], r[1:], np.asarray(st[f"maps_p{n}"], np.float32))
                     for n, r in enumerate(np.asarray(st["maps_rects"]))]
        m.patterns = dict(patterns)
        m.info = dict(info or {})
        m.next_label = 1 + max([0] + [P.label for P in m.patches])
        return m


# ----------------------------------------------------------------------------
# rendering
# ----------------------------------------------------------------------------


def fine_composition(maps, c, jc, ic, sharpen=4.0, geometry=False, layers=None, shift=None, colour=True):
    """Ink fractions (K, Lz, ...) at points jc, ic (cell units: row, column) from
    the material maps; c is the coarse colour (it gives the flow aid's share).
    With geometry, also a dict of per-layer arrays: the label that dominates each
    point ("lab", -1 where none) and its origin coordinates ("X0", "Y0", "Z0").
    layers: only these sigma layers; shift: (dX, dY), metres, added to each point's
    origin within its own body of ink (particles that strayed from where they were
    mixed; they don't cross into another drop).  Without colour: only the geometry
    (the ink fractions come back as None)."""
    K, Lz = c.shape[:2]
    which = list(range(Lz)) if layers is None else list(layers)
    shp = jc.shape
    coords = np.array([jc, ic], float).reshape(2, -1)
    N = coords.shape[1]
    jmin, jmax, imin, imax = jc.min(), jc.max(), ic.min(), ic.max()
    pats = [P for P in maps.patches
            if P.j0 - 1 <= jmax and P.j1 >= jmin and P.i0 - 1 <= imax and P.i1 >= imin]
    at_home = [(None, coords)] + [(P, coords - np.array([[P.j0], [P.i0]], float)) for P in pats]
    fa = maps.fa
    out = np.empty((K, len(which)) + shp)
    if geometry:
        geo = dict(lab=np.full((Lz,) + shp, -1, np.int32), X0=np.zeros((Lz,) + shp),
                   Y0=np.zeros((Lz,) + shp), Z0=np.zeros((Lz,) + shp), jc=jc, ic=ic)

    def interp(a, cp, mode):
        return map_coordinates(a, cp, order=1, mode=mode, cval=0.0)

    for nl, l in enumerate(which):
        ffa = np.clip(interp(c[fa, l], coords, "nearest"), 0.0, 1.0) if fa is not None else 0.0
        bodies = []
        for P, cp in at_home:
            p = np.maximum(interp(maps.base[0, l], cp, "nearest") if P is None else interp(P.f[0, l], cp, "constant"), 0.0)
            if P is None or p.any():                # (a drop that isn't here has no say)
                bodies.append((P, cp, p))
        wts = [_power(p, sharpen) for _, _, p in bodies]
        S = sum(wts) + 1e-30
        comp = np.zeros((K, N))
        wbest = np.zeros(N)
        for (P, cp, ph), w in zip(bodies, wts):
            w = w / S
            at = np.flatnonzero(w > 1e-4)
            if not at.size:
                continue
            if at.size < N:
                cp, ph, w = cp[:, at], ph[at], w[at]
            ph = np.maximum(ph, 1e-9)
            if P is None:
                F, mode, pat = maps.base, "nearest", maps.patterns[0]
            else:
                F, mode, pat = P.f, "constant", maps.patterns[P.label]
            X0, Y0, Z0 = (v / ph for v in linear3(F[1, l], F[2, l], F[3, l], cp, mode))
            if shift is not None:
                X0, Y0 = X0 + shift[0].reshape(-1)[at], Y0 + shift[1].reshape(-1)[at]
            # the free surface is a material surface: what a formed blob shows on top is its
            # skin, however much of the blob the top layer holds (all of it, where it is thin)
            top = l == Lz - 1 and getattr(pat, "skin", None) is not None
            if colour:
                v = pat(X0, Y0, np.ones_like(Z0) if top else np.clip(Z0, 0.0, 1.0))
                if v.shape[0] < K:      # made before the flow aid (always the last ink) was loaded
                    v = np.concatenate([v, np.zeros((K - v.shape[0],) + v.shape[1:])])
                add_flat(comp, at, w, v)                 # comp[:, at] += w * v
            if geometry:
                keep_heaviest(at, w, wbest, 0 if P is None else P.label,
                              *(geo[k][l].reshape(-1) for k in ("lab", "X0", "Y0", "Z0")), X0, Y0, Z0)
        if not colour:
            continue
        comp /= np.maximum(comp.sum(0, keepdims=True), 1e-12)
        if fa is not None:
            comp *= (1.0 - ffa)
            comp[fa] += ffa
        out[:, nl] = comp.reshape((K,) + shp)
    if not colour:
        out = None
    return (out, geo) if geometry else out


def _power(p, e):
    """p ** e.  Squaring twice is far quicker than a general power, and the same up to rounding."""
    return np.square(np.square(p)) if e == 4.0 else p ** e


def _stroke_jacobian(pattern, X0, Y0, Z0, h0, d=2e-6, dz=0.01):
    """d(puddle position)/d(origin) through a base film's knife strokes (3x3 per point,
    origin height in metres = zeta0 * h0): the drag's shear is what lays the base
    film's flakes down."""
    def inv(x, y, z):
        for st in reversed(pattern.strokes):
            x, y = st.inverse(x, y, z)
        return x, y
    J = np.zeros((3, 3) + X0.shape)
    for a, (ex, ey, ez, step) in enumerate(((d, 0, 0, d), (0, d, 0, d), (0, 0, dz, dz * h0))):
        xp, yp = inv(X0 + ex, Y0 + ey, np.clip(Z0 + ez, 0, 1))
        xm, ym = inv(X0 - ex, Y0 - ey, np.clip(Z0 - ez, 0, 1))
        J[0, a] = (xp - xm) / (2 * step)
        J[1, a] = (yp - ym) / (2 * step)
    J[2, 2] = 1.0
    return J


def _grid_jacobian(F, off, l, rows, cols, h, Lz, href_fn, tol=0.3):
    """J = d(origin)/d(position) on grid cells rows x cols for one label and layer,
    from its fields F (4, Lz, ...) whose element [.., 0, 0] is cell off.  Differences
    only between cells (and layers) holding at least `tol` of the label; elsewhere
    the identity.  Returns (3, 3, nr, nc)."""
    j0, j1 = rows
    i0, i1 = cols
    n0, n1 = F.shape[2], F.shape[3]

    def take(ll):
        a = np.zeros((4, j1 - j0, i1 - i0))
        aj0, aj1 = max(j0 - off[0], 0), min(j1 - off[0], n0)
        ai0, ai1 = max(i0 - off[1], 0), min(i1 - off[1], n1)
        if aj1 > aj0 and ai1 > ai0:
            a[:, aj0 - (j0 - off[0]):aj1 - (j0 - off[0]), ai0 - (i0 - off[1]):ai1 - (i0 - off[1])] = \
                F[:, ll, aj0:aj1, ai0:ai1]
        phi = a[0]
        ok = phi > tol
        ph = np.maximum(phi, 1e-9)
        X, Y, Z = a[1] / ph, a[2] / ph, np.clip(a[3] / ph, 0, 1)
        return ok, np.stack([X, Y, Z * href_fn(X, Y)])

    ok, G = take(l)
    J = np.zeros((3, 3) + ok.shape)
    ident = np.eye(3)

    def diff(G, ok, axis):
        n = ok.shape[axis]
        sl = lambda a, b: tuple(slice(a, b) if k == axis else slice(None) for k in range(2))
        sp = np.zeros_like(ok)
        sm = np.zeros_like(ok)
        sp[sl(0, n - 1)] = ok[sl(0, n - 1)] & ok[sl(1, n)]
        sm[sl(1, n)] = ok[sl(1, n)] & ok[sl(0, n - 1)]
        Gp = np.zeros_like(G)
        Gm = np.zeros_like(G)
        Gp[(slice(None),) + sl(0, n - 1)] = G[(slice(None),) + sl(1, n)]
        Gm[(slice(None),) + sl(1, n)] = G[(slice(None),) + sl(0, n - 1)]
        d = np.where((sp & sm)[None], 0.5 * (Gp - Gm), np.where(sp[None], Gp - G, np.where(sm[None], G - Gm, 0.0)))
        return d, sp | sm

    dx = h["dx"]
    for col, axis in ((0, 1), (1, 0)):
        d, okd = diff(G, ok, axis)
        for r in range(3):
            J[r, col] = np.where(okd, d[r] / dx, ident[r, col])
    hh = h["h"][j0:j1, i0:i1]
    dz = np.maximum(hh, 1e-7) / Lz
    su = sd = None
    if l + 1 < Lz:
        oku, Gu = take(l + 1)
        su = ok & oku
    if l > 0:
        okd_, Gd = take(l - 1)
        sd = ok & okd_
    if su is None:
        su, Gu = np.zeros_like(ok), G
    if sd is None:
        sd, Gd = np.zeros_like(ok), G
    d = np.where((su & sd)[None], (Gu - Gd) / (2 * dz), np.where(su[None], (Gu - G) / dz,
                                                                 np.where(sd[None], (G - Gd) / dz, 0.0)))
    for r in range(3):
        J[r, 2] = np.where(su | sd, d[r], ident[r, 2])
    # along-layer -> constant-height horizontal derivatives: d/dx|z = d/dx|zeta - zeta h_x d/dz
    zeta = (l + 0.5) / Lz
    hx, hy = h["hx"][j0:j1, i0:i1], h["hy"][j0:j1, i0:i1]
    for r in range(3):
        J[r, 0] -= zeta * hx * J[r, 2]
        J[r, 1] -= zeta * hy * J[r, 2]
    return J


def deformation(maps, geo, h, dx):
    """Deformation since each bit of ink was laid down, per layer and pixel:
    J = d(origin)/d(position) (Lz, 3, 3, ny, nx; origin height in metres) of the label
    that dominates each pixel.  Computed on the flow grid from that label's origin
    coordinates (differences between cells and layers holding the label; elsewhere
    no deformation), turned from along-layer into constant-height derivatives, and
    interpolated to the pixels, so it varies smoothly.  For the base film the knife
    strokes are included (from the puddles), so its flakes start out laid down by
    the drag.  h: the coarse film thickness.  Also returns, per layer and pixel, the
    reference spread and lean of flake tilts."""
    from .materials import GLOBAL
    lab, X0, Y0, Z0 = geo["lab"], geo["X0"], geo["Y0"], geo["Z0"]
    jc, ic = geo["jc"], geo["ic"]
    Lz = lab.shape[0]
    shp = lab.shape[1:]
    N0, N1 = h.shape
    hy, hx = np.gradient(h, dx)
    hgrid = dict(h=h, hx=hx, hy=hy, dx=dx)
    rows = (max(int(np.floor(jc.min())) - 2, 0), min(int(np.ceil(jc.max())) + 3, N0))
    cols = (max(int(np.floor(ic.min())) - 2, 0), min(int(np.ceil(ic.max())) + 3, N1))
    J = np.zeros((Lz, 3, 3) + shp)
    J[:, 0, 0] = J[:, 1, 1] = J[:, 2, 2] = 1.0
    s_ref = np.full((Lz,) + shp, GLOBAL["pearl_tilt_drop"].value)
    lean = np.zeros((2, Lz) + shp)
    lean_amp = GLOBAL["pearl_impact_lean"].value
    patches = {P.label: P for P in maps.patches}
    for m in np.unique(lab):
        if m < 0:
            continue
        info = maps.info.get(int(m), {})
        if m == 0:
            F, off = maps.base, (0, 0)
            h0 = info.get("h0", 1e-4)
            href_fn = lambda X, Y, h0=h0: np.full_like(X, h0)
        else:
            if int(m) not in patches:
                continue
            P = patches[int(m)]
            F, off = P.f, (P.j0, P.i0)
            H, R = info.get("H", 1e-4), info.get("R", 1e-3)
            pat = maps.patterns.get(int(m))
            if hasattr(pat, "height"):               # a blob with a shape of its own (formation.py)
                href_fn = lambda X, Y, H=H, pat=pat: np.clip(pat.height(X, Y), 0.15 * H, H)
            else:
                href_fn = lambda X, Y, H=H, R=R: H * np.clip(1.0 - (X * X + Y * Y) / (R * R), 0.15, 1.0)
        for l in range(Lz):
            sel = lab[l] == m
            if not sel.any():
                continue
            Jg = _grid_jacobian(F, off, l, rows, cols, hgrid, Lz, href_fn)
            cp = np.array([jc[sel] - rows[0], ic[sel] - cols[0]])
            for a in range(3):
                for b in range(3):
                    J[l, a, b][sel] = map_coordinates(Jg[a, b], cp, order=1, mode="nearest")
            if m == 0:
                s_ref[l][sel] = GLOBAL["pearl_tilt_poured"].value
            else:
                lean[0, l][sel] = -lean_amp * X0[l][sel] / R
                lean[1, l][sel] = -lean_amp * Y0[l][sel] / R
    # the knife strokes, for the base film
    if 0 in maps.patterns and getattr(maps.patterns[0], "strokes", None):
        h0 = maps.info.get(0, {}).get("h0", 1e-4)
        for l in range(Lz):
            sel = lab[l] == 0
            if not sel.any():
                continue
            Js = _stroke_jacobian(maps.patterns[0], X0[l][sel], Y0[l][sel], Z0[l][sel], h0)
            J[l][:, :, sel] = np.einsum("abn,bcn->acn", Js, J[l][:, :, sel])
    return J, s_ref, lean
