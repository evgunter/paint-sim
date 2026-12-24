"""
Forms a moving knife gives the paint (round 16).

Up to round 15 every blob landed as round as it had formed, and what bent its outline came
later: neighbours pressing on it, its own slumping.  Two things a hand does change the form
itself:

Trailed   a drop let go while the knife is still moving: its head lands and stays, the rest is
          strung out behind the knife into a tail, straight or curling
Pull      the knife's tip drawn through the wet paint along a path: paint under the tip is
          dragged along for a while and left behind, the paint around closes in behind it

Both only move paint about: volumes are kept, and every line inside goes with its paint.
How far the knife goes, and where, are choices of the scene, not properties of the paint.
"""

import numpy as np
from numba import njit, prange
from scipy.interpolate import CubicSpline

from .formation import Blob
from .materials import GLOBAL

MM = 1e-3


# ----------------------------------------------------------------------------
# a drop let go by a moving knife
# ----------------------------------------------------------------------------


@njit(cache=True, parallel=True, fastmath=True)
def _on_curve(px, py, cx, cy, ct, ck, ds, s_out, n_out, k_out):
    """For each point, the nearest place on a curve sampled every ds (position cx, cy, heading
    ct, curvature ck): how far along it is, how far to its left, and the curvature there.
    Before its start and past its end the curve runs on straight."""
    M = cx.size
    every = max(M // 48, 1)
    for m in prange(px.size):
        x, y = px[m], py[m]
        best, b = 1e300, 0
        for i in range(0, M, every):
            d = (x - cx[i]) ** 2 + (y - cy[i]) ** 2
            if d < best:
                best, b = d, i
        for i in range(max(b - every, 0), min(b + every + 1, M)):
            d = (x - cx[i]) ** 2 + (y - cy[i]) ** 2
            if d < best:
                best, b = d, i
        c, s = np.cos(ct[b]), np.sin(ct[b])
        dx, dy = x - cx[b], y - cy[b]
        t, n = dx * c + dy * s, -dx * s + dy * c
        k = ck[b] if 0 < b < M - 1 else 0.0
        q = max(1.0 - k * n, 0.05)
        t = t / q                                    # (to second order in the sample spacing)
        s_out[m], n_out[m], k_out[m] = b * ds + t, n - 0.5 * k * t * t * q, k


class Trailed(Blob):
    """A formed blob (see formation.py) whose knife moved on while the paint was leaving it.

    What leaves first lands and stays put.  The rest is drawn out behind the knife, more and
    more toward the end: a point u of the way across the blob (0: the far side of the head, 1:
    the side the knife left on) is carried `length` * u ** power further along.  A strand of
    thick paint keeps its volume while it is drawn out, growing narrower and lower alike: where
    it is stretched a times, it is a ** -0.5 as wide and a ** -0.5 as high.  The knife's path
    is straight through the head and then turns by `turn` in all, tighter and tighter if
    `curl` > 0 (0: an arc of a circle; 1: a spiral whose curvature grows evenly).

    The paint keeps its place in the blob: a point where it lies is traced back to where it
    was in the round blob, so colours are as sharp as before."""

    def __init__(self, blob, length, heading_deg, turn_deg=0.0, curl=1.0, power=2.5):
        self.__dict__.update(blob.__dict__)
        self.info = dict(blob.info, trail=float(length), heading=float(heading_deg), turn=float(turn_deg))
        n = self.h.shape[0]
        g = ((np.arange(n) + 0.5) / n * 2 - 1) * self.half
        c, s = np.cos(np.deg2rad(heading_deg)), np.sin(np.deg2rad(heading_deg))
        on = self.h > 0.02 * self.h.max()
        along = (g[None, :] * c + g[:, None] * s)[on]
        x0, x1 = float(along.min()), float(along.max())
        self.trail = dict(c=c, s=s, x0=x0, x1=x1, T=float(length), p=float(power))
        u = np.linspace(0, 1, 4001)
        self.trail["S"] = x0 + (x1 - x0) * u + length * u ** power      # where each u ends up along the path
        start = float(np.interp(0.5, u, self.trail["S"]))               # the path turns from the middle of the blob on
        ds = 4e-6
        q = np.arange(0.0, self.trail["S"][-1] - start + ds, ds)
        L = q[-1]
        k = np.deg2rad(turn_deg) * (curl + 1) / L * (q / L) ** curl
        th = np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]) * ds)])
        mid = np.concatenate([[0.0], 0.5 * (th[1:] + th[:-1])])
        self.trail.update(start=start, ds=ds, th=th, k=k, cx=start + np.cumsum(np.r_[0.0, np.cos(mid[1:]) * ds]),
                          cy=np.cumsum(np.r_[0.0, np.sin(mid[1:]) * ds]))

    @property
    def laid(self):
        """It is laid on the wet film rather than falling into it."""
        return True

    def back(self, xr, yr):
        """Where the paint lying at (xr, yr) was in the round blob, and how much of its height is left."""
        t = self.trail
        xr, yr = np.broadcast_arrays(np.asarray(xr, float), np.asarray(yr, float))
        px, py = (xr * t["c"] + yr * t["s"]).ravel(), (yr * t["c"] - xr * t["s"]).ravel()
        S, N, K = px.copy(), py.copy(), np.zeros(px.size)
        m = px > t["start"] - 1.5 * self.half
        a, b, k = np.empty(m.sum()), np.empty(m.sum()), np.empty(m.sum())
        _on_curve(px[m], py[m], t["cx"], t["cy"], t["th"], t["k"], t["ds"], a, b, k)
        S[m], N[m], K[m] = t["start"] + a, b, k
        w = t["x1"] - t["x0"]
        tip = 1.0 + t["T"] * t["p"] / w                              # (past its end: on as at the end)
        u = np.interp(S, t["S"], np.linspace(0, 1, t["S"].size))
        X = np.where(S < t["x0"], S, np.where(S > t["S"][-1], t["x1"] + (S - t["S"][-1]) / tip, t["x0"] + w * u))
        a = 1.0 + t["T"] * t["p"] * u ** (t["p"] - 1.0) / w
        Y = N * np.sqrt(a)
        J = 1.0 / np.sqrt(a) / np.maximum(1.0 - K * N, 0.05)
        return ((X * t["c"] - Y * t["s"]).reshape(xr.shape), (X * t["s"] + Y * t["c"]).reshape(xr.shape),
                J.reshape(xr.shape))

    def height(self, xr, yr):
        X, Y, J = self.back(xr, yr)
        return super().height(X, Y) * J

    def __call__(self, xr, yr, zeta):
        X, Y, _ = self.back(xr, yr)
        return super().__call__(X, Y, zeta)


TRAIL_KEYS = ("trail_mm", "trail_deg", "trail_turn_deg", "trail_curl", "trail_power")


def trailed(blob, d):
    """The blob of a [[drip]] table with `trail_mm`, drawn out; any other as it is."""
    if not d.get("trail_mm"):
        return blob
    return Trailed(blob, d["trail_mm"] * MM, d.get("trail_deg", 0.0), d.get("trail_turn_deg", 0.0),
                   d.get("trail_curl", 1.0), d.get("trail_power", GLOBAL["trail_power"].value))


# ----------------------------------------------------------------------------
# the knife's tip drawn through wet paint
# ----------------------------------------------------------------------------


@njit(cache=True, parallel=True, fastmath=True)
def _trace_back(x, y, cx, cy, ex, ey, f, a2):
    """Trace points back through many short steps of a disc moving through the paint: inside
    it the paint goes along (f of a step's length), round it the paint makes way as in a thin
    layer between plates (a dipole).  Every step keeps areas."""
    for m in prange(x.size):
        px, py = x[m], y[m]
        for k in range(cx.size - 1, -1, -1):
            rx, ry = px - cx[k], py - cy[k]
            r2 = rx * rx + ry * ry
            if r2 <= a2:
                ux, uy = ex[k], ey[k]
            else:
                q = a2 / r2
                er = 2.0 * q * (ex[k] * rx + ey[k] * ry) / r2
                ux, uy = er * rx - q * ex[k], er * ry - q * ey[k]
            px -= f[k] * ux
            py -= f[k] * uy
        x[m], y[m] = px, py


class Pull:
    """The knife's tip (radius a) drawn through the wet paint along a path.

    Slide (scene.py) moves a drop: everything inside the disc travels with it.  A tip slips
    through the paint instead: what it touches goes along at `carry` of its speed, so it is
    dragged about 2 a carry / (1 - carry) and then left behind.  Paint high in the film goes
    further than paint near the canvas (carry * zeta ** alpha).  Over the last `lift` of the
    path the tip is lifted out.  Several `tines`, `spacing` apart across the path, make a
    fork or a nicked blade."""

    def __init__(self, path, radius, carry=None, alpha=1.0, lift=0.25, tines=1, spacing=None, step=0.15):
        carry = GLOBAL["pull_carry"].value if carry is None else carry
        p = np.asarray(path, float)
        if len(p) < 2:
            raise ValueError("a pull needs a path of at least two points")
        d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        fine = np.linspace(0, d[-1], 4001)
        q = CubicSpline(d, p)(fine) if len(p) > 2 else np.stack([np.interp(fine, d, p[:, i]) for i in (0, 1)], 1)
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        n = max(int(np.ceil(s[-1] / (step * radius))), 1)
        self.ds, self.a = s[-1] / n, float(radius)
        at = [np.interp(np.linspace(0, s[-1], n + 1), s, q[:, i]) for i in (0, 1)]
        e = np.stack([np.diff(at[0]), np.diff(at[1])], 1)
        e /= np.maximum(np.hypot(e[:, 0], e[:, 1]), 1e-30)[:, None]
        mid = np.stack([0.5 * (v[1:] + v[:-1]) for v in at], 1)
        go = np.clip((1.0 - (np.arange(n) + 0.5) / n) / max(lift, 1e-9), 0.0, 1.0)
        off = (np.arange(tines) - 0.5 * (tines - 1)) * (2.5 * radius if spacing is None else spacing)
        # the tines step in turn (each step keeps areas; all at once would not)
        self.c = np.stack([mid + o * np.stack([-e[:, 1], e[:, 0]], 1) for o in off], 1).reshape(-1, 2)
        self.e, self.go = np.repeat(e, tines, 0), np.repeat(go, tines)
        self.carry, self.alpha = float(carry), float(alpha)

    def inverse(self, X, Y, zeta):
        X, Y, z = np.broadcast_arrays(np.asarray(X, float), np.asarray(Y, float), np.asarray(zeta, float))
        x, y = X.ravel().copy(), Y.ravel().copy()
        z = z.ravel()
        a2 = self.a * self.a
        args = tuple(np.ascontiguousarray(v) for v in (self.c[:, 0], self.c[:, 1], self.e[:, 0], self.e[:, 1]))
        if z.size == 0 or np.ptp(z) == 0:
            f = self.carry * (float(z[0]) if z.size else 0.0) ** self.alpha * self.ds * self.go
            _trace_back(x, y, *args, f, a2)
        else:                                       # (as part of the ground: every point at its own height)
            for lo in np.linspace(0, 1, 33)[:-1]:
                m = (z >= lo) & (z < lo + 1 / 32) if lo < 31 / 32 else z >= lo
                if m.any():
                    xm, ym = x[m], y[m]
                    _trace_back(xm, ym, *args, self.carry * (lo + 1 / 64) ** self.alpha * self.ds * self.go, a2)
                    x[m], y[m] = xm, ym
        return x.reshape(X.shape), y.reshape(X.shape)

    def ridge(self, X, Y):
        return np.zeros_like(X)
