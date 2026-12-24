"""
The pressure solver of solver.py, leaner (scene key: [physics] solver_quick = true, together with solver_mix).

Same equations, same cycles, same mixing, so the same answer up to rounding. What is saved:

  * the one division in a cell's 2 x 2 solve is worked out once a time step, not in every half-sweep;
  * a cycle starts by solving the first colour of the checkerboard from the second one alone, so only
    the second colour of each result has to be kept and mixed;
  * residuals are worked out, stored and multiplied together in one pass over the rows, and their
    sums taken in parallel lanes (so in another order than in solver.py).
"""
import numpy as np
from numba import njit, prange

from .solver import Multigrid, _join, _open, _split

ROW = dict(cache=True, error_model="numpy", fastmath={"contract"})      # (a * b + c in one instruction)


@njit(cache=True, error_model="numpy")
def _reciprocal(X, Y, B, W):
    """W = 1 / (1 + a b) of every cell, a being the sum of its four face coefficients."""
    n = B.shape[1] - 2
    for c in range(2):
        o = 1 - c
        for j in range(n):
            r, s = j + 1, (j + c) % 2
            for m in range(1, n // 2 + 1):
                a = X[c, r, m] + X[o, r, m + s] + Y[c, r, m] + Y[o, r + 1, m]
                W[c, r, m] = 1.0 / (1.0 + a * B[c, r, m])


@njit(**ROW)
def _relax(n, xw, xe, ys, yn, sg, b, wi, f1, f2, pw, pe, ps, pn, dw, de, ds, dn, p, d):
    """New d, p of one colour along a row, exactly solving the two equations of each cell."""
    for m in range(n):
        a = xw[m] + xe[m] + ys[m] + yn[m]
        r1 = f1[m] + xw[m] * pw[m] + xe[m] * pe[m] + ys[m] * ps[m] + yn[m] * pn[m]
        r2 = f2[m] - sg[m] * (dw[m] + de[m] + ds[m] + dn[m])
        dd = (r1 - a * r2) * wi[m]
        d[m] = dd
        p[m] = r2 + b[m] * dd


@njit(**ROW)
def _relax0(n, xw, xe, ys, yn, b, wi, f1, f2, p, d):
    """The same where the other colour is still zero."""
    for m in range(n):
        a = xw[m] + xe[m] + ys[m] + yn[m]
        dd = (f1[m] - a * f2[m]) * wi[m]
        d[m] = dd
        p[m] = f2[m] + b[m] * dd


@njit(**ROW)
def _resid(n, xw, xe, ys, yn, sg, b, f1, f2, pw, pe, ps, pn, dw, de, ds, dn, p, d, r1, r2):
    for m in range(n):
        a = xw[m] + xe[m] + ys[m] + yn[m]
        r1[m] = f1[m] - d[m] + (xw[m] * pw[m] + xe[m] * pe[m] + ys[m] * ps[m] + yn[m] * pn[m] - a * p[m])
        r2[m] = f2[m] - p[m] - sg[m] * (dw[m] + de[m] + ds[m] + dn[m]) + b[m] * d[m]


@njit(**ROW)
def _add(h, a, b, a2, b2, out):
    for m in range(h):
        out[m] += 0.5625 * a[m] + 0.1875 * b[m] + 0.1875 * a2[m] + 0.0625 * b2[m]


@njit(cache=True, error_model="numpy", fastmath={"contract", "reassoc"})
def _dot(a, b):
    t = 0.0
    for m in range(a.shape[0]):
        t += a[m] * b[m]
    return t


@njit(cache=True, error_model="numpy")
def _sweep(c, j, h, X, Y, SG, B, W, F1, F2, P, D, zero):
    """Half-sweep: colour c of row j (from 0); h cells of a colour per row."""
    o, r, s = 1 - c, j + 1, (j + c) % 2
    e = h + 1
    if zero:
        _relax0(h, X[c, r, 1:e], X[o, r, 1 + s:e + s], Y[c, r, 1:e], Y[o, r + 1, 1:e], B[c, r, 1:e], W[c, r, 1:e],
                F1[c, r, 1:e], F2[c, r, 1:e], P[c, r, 1:e], D[c, r, 1:e])
    else:
        _relax(h, X[c, r, 1:e], X[o, r, 1 + s:e + s], Y[c, r, 1:e], Y[o, r + 1, 1:e], SG[c, r, 1:e], B[c, r, 1:e],
               W[c, r, 1:e], F1[c, r, 1:e], F2[c, r, 1:e],
               P[o, r, s:h + s], P[o, r, 1 + s:e + s], P[o, r - 1, 1:e], P[o, r + 1, 1:e],
               D[o, r, s:h + s], D[o, r, 1 + s:e + s], D[o, r - 1, 1:e], D[o, r + 1, 1:e], P[c, r, 1:e], D[c, r, 1:e])


@njit(cache=True, error_model="numpy")
def _residual0(j, h, X, Y, SG, B, F1, F2, P, D, r1, r2):
    """Residual of row j's first colour (the second one's is zero: it was solved last)."""
    r, s = j + 1, j % 2
    e = h + 1
    _resid(h, X[0, r, 1:e], X[1, r, 1 + s:e + s], Y[0, r, 1:e], Y[1, r + 1, 1:e], SG[0, r, 1:e], B[0, r, 1:e],
           F1[0, r, 1:e], F2[0, r, 1:e],
           P[1, r, s:h + s], P[1, r, 1 + s:e + s], P[1, r - 1, 1:e], P[1, r + 1, 1:e],
           D[1, r, s:h + s], D[1, r, 1 + s:e + s], D[1, r - 1, 1:e], D[1, r + 1, 1:e], P[0, r, 1:e], D[0, r, 1:e], r1, r2)


@njit(cache=True, error_model="numpy")
def _restrict(J, h, X, Y, SG, B, F1, F2, P, D, G1, G2, r1, r2):
    """Row J of the coarser level's right-hand sides: the residuals of the two rows it covers, averaged."""
    for u in range(2):
        _residual0(2 * J + u, h, X, Y, SG, B, F1, F2, P, D, r1[u], r2[u])
    s = J % 2
    for m in range(h // 2):                          # cells I = 2 m + s are colour 0 of row J
        G1[0, J + 1, m + 1] = 0.25 * (r1[0, 2 * m + s] + r1[1, 2 * m + s])
        G2[0, J + 1, m + 1] = 0.25 * (r2[0, 2 * m + s] + r2[1, 2 * m + s])
        G1[1, J + 1, m + 1] = 0.25 * (r1[0, 2 * m + 1 - s] + r1[1, 2 * m + 1 - s])
        G2[1, J + 1, m + 1] = 0.25 * (r2[0, 2 * m + 1 - s] + r2[1, 2 * m + 1 - s])


@njit(cache=True, error_model="numpy")
def _correct(j, h, P, D, Pc, Dc, wp, wd, have):
    """The coarser level's correction, added to the second colour of row j (the first is about to be
    solved from it). wp, wd: the last three coarse rows in their natural order, up to row `have`."""
    J = j // 2
    K = min(max(J - 1 if j % 2 == 0 else J + 1, 0), h - 1)
    while have < max(J, K):
        have += 1
        _open(Pc, have, wp[have % 3])
        _open(Dc, have, wd[have % 3])
    s = (j + 1) % 2                                  # cells i = 2 m + s, over coarse cells m
    u = 0 if s == 0 else 2                           # and their neighbours m - 1 or m + 1
    _add(h, wp[J % 3, 1:h + 1], wp[K % 3, 1:h + 1], wp[J % 3, u:h + u], wp[K % 3, u:h + u], P[1, j + 1, 1:h + 1])
    _add(h, wd[J % 3, 1:h + 1], wd[K % 3, 1:h + 1], wd[J % 3, u:h + u], wd[K % 3, u:h + u], D[1, j + 1, 1:h + 1])
    return have


@njit(cache=True, error_model="numpy")
def _down(X, Y, SG, B, W, F1, F2, P, D, zero, G1, G2):
    """Two red-black sweeps, then the residual averaged onto the coarser level's right-hand sides."""
    n = X.shape[1] - 2
    h = n // 2
    r1, r2 = np.empty((2, h)), np.empty((2, h))
    for t in range(n + 4):
        for q in range(4):
            j = t - q
            if 0 <= j < n:
                _sweep(q % 2, j, h, X, Y, SG, B, W, F1, F2, P, D, zero and q == 0)
        if t >= 4 and t % 2:
            _restrict((t - 4) // 2, h, X, Y, SG, B, F1, F2, P, D, G1, G2, r1, r2)


@njit(cache=True, error_model="numpy")
def _up(X, Y, SG, B, W, F1, F2, P, D, Pc, Dc):
    """The coarser level's correction, then two red-black sweeps."""
    n = X.shape[1] - 2
    h = n // 2
    wp, wd = np.empty((3, h + 2)), np.empty((3, h + 2))
    have = -1
    for t in range(-1, n + 3):
        if t + 1 < n:
            have = _correct(t + 1, h, P, D, Pc, Dc, wp, wd, have)
        for q in range(4):
            j = t - q
            if 0 <= j < n:
                _sweep(q % 2, j, h, X, Y, SG, B, W, F1, F2, P, D, False)


# The same two steps split over the cores, as in solver.py: every half-sweep sees exactly the
# values it would see above.

@njit(cache=True, error_model="numpy")
def _band(a, b, lo, hi, first, h, X, Y, SG, B, W, F1, F2, P, D, zero):
    for t in range(a, b + 3):
        for q in range(4):
            j = t - q
            w = q + first
            if a + (w if lo else 0) <= j < b - (w if hi else 0):
                _sweep(q % 2, j, h, X, Y, SG, B, W, F1, F2, P, D, zero and q == 0)


@njit(cache=True, error_model="numpy")
def _gap(b, first, h, X, Y, SG, B, W, F1, F2, P, D):
    for q in range(4):
        w = q + first
        for j in range(b - w, b + w):
            _sweep(q % 2, j, h, X, Y, SG, B, W, F1, F2, P, D, False)


@njit(cache=True, error_model="numpy", parallel=True)
def _down_par(X, Y, SG, B, W, F1, F2, P, D, zero, G1, G2, nb):
    n = X.shape[1] - 2
    h = n // 2
    w = n // nb                                      # (a multiple of 4)
    for k in prange(nb):
        _band(k * w, (k + 1) * w, k > 0, k < nb - 1, 0, h, X, Y, SG, B, W, F1, F2, P, D, zero)
    for k in prange(nb):
        if k > 0:
            _gap(k * w, 0, h, X, Y, SG, B, W, F1, F2, P, D)
    for k in prange(nb):
        r1, r2 = np.empty((2, h)), np.empty((2, h))
        for J in range(k * w // 2, (k + 1) * w // 2):
            _restrict(J, h, X, Y, SG, B, F1, F2, P, D, G1, G2, r1, r2)


@njit(cache=True, error_model="numpy", parallel=True)
def _up_par(X, Y, SG, B, W, F1, F2, P, D, Pc, Dc, nb):
    n = X.shape[1] - 2
    h = n // 2
    w = n // nb
    for k in prange(nb):
        wp, wd = np.empty((3, h + 2)), np.empty((3, h + 2))
        have = max(k * w // 2 - 2, -1)
        for j in range(k * w, (k + 1) * w):
            have = _correct(j, h, P, D, Pc, Dc, wp, wd, have)
        _band(k * w, (k + 1) * w, k > 0, k < nb - 1, 1, h, X, Y, SG, B, W, F1, F2, P, D, False)
    for k in prange(nb):
        if k > 0:
            _gap(k * w, 1, h, X, Y, SG, B, W, F1, F2, P, D)


@njit(cache=True, error_model="numpy", parallel=True)
def _keep(X, Y, SG, B, W, F1, F2, P, D, R, GP, GD, k, used, nb, out):
    """Store result k (its second colour) and the residuals it leaves in the first one. out[e, i]:
    scalar product of its residuals of equation e with those of stored result i."""
    n = X.shape[1] - 2
    h = n // 2
    w = n // nb
    t = np.zeros((nb, 2, used))
    for b in prange(nb):
        own = np.zeros((2, used))
        for j in range(b * w, (b + 1) * w):
            _residual0(j, h, X, Y, SG, B, F1, F2, P, D, R[k, 0, j], R[k, 1, j])
            for e in range(2):
                for i in range(used):
                    own[e, i] += _dot(R[k, e, j], R[i, e, j])
            GP[k, j] = P[1, j + 1, 1:h + 1]
            GD[k, j] = D[1, j + 1, 1:h + 1]
        t[b] = own
    for e in range(2):
        for i in range(used):
            out[e, i] = t[:, e, i].sum()


@njit(parallel=True, **ROW)
def _blend(GP, GD, a, used, P, D):
    """The second colour of (P, D) = the stored ones, mixed with the weights a."""
    n, h = GP.shape[1], GP.shape[2]
    for j in prange(n):
        for G, O in ((GP, P), (GD, D)):
            o = O[1, j + 1, 1:h + 1]
            for m in range(h):
                o[m] = a[0] * G[0, j, m]
            for i in range(1, used):
                g, f = G[i, j], a[i]
                for m in range(h):
                    o[m] += f * g[m]


@njit(cache=True, error_model="numpy")
def _bottom(X, Y, SG, B, W, F1, F2, P, D, sweeps):
    n = X.shape[1] - 2
    P[:] = 0.0
    D[:] = 0.0
    for _ in range(sweeps):
        for c in range(2):
            for j in range(n):
                _sweep(c, j, n // 2, X, Y, SG, B, W, F1, F2, P, D, False)


class QuickMultigrid(Multigrid):
    def __init__(self, n, dx, ncoarse=4):
        super().__init__(n, dx, ncoarse)
        for L in self.levels:
            L["W"] = np.zeros_like(L["B"])
        self.hist = None

    def setup(self, Mx, My, sig, beta, dt):
        super().setup(Mx, My, sig, beta, dt)
        for L in self.levels:
            _reciprocal(L["X"], L["Y"], L["B"], L["W"])

    def _args(self, L):
        return L["X"], L["Y"], L["SG"], L["B"], L["W"], L["F1"], L["F2"], L["P"], L["D"]

    def vcycle(self):
        """One V(2,2) cycle."""
        Ls = self.levels
        for k in range(len(Ls) - 1):
            a = (*self._args(Ls[k]), k > 0, Ls[k + 1]["F1"], Ls[k + 1]["F2"])
            nb = self._bands(Ls[k]["n"])
            _down(*a) if nb < 2 else _down_par(*a, nb)
        _bottom(*self._args(Ls[-1]), 60)
        for k in range(len(Ls) - 2, -1, -1):
            a = (*self._args(Ls[k]), Ls[k + 1]["P"], Ls[k + 1]["D"])
            nb = self._bands(Ls[k]["n"])
            _up(*a) if nb < 2 else _up_par(*a, nb)

    def solve(self, f1, tol=1e-6, maxcyc=12):
        return self.solve_mixed(f1, tol, maxcyc, 6)

    def solve_mixed(self, f1, tol, maxcyc, mix):
        L = self.levels[0]
        n = L["n"]
        nb = self._bands(n)
        if self.hist is None or len(self.hist[0]) != mix:
            self.hist = np.zeros((mix, 2, n, n // 2)), np.zeros((mix, n, n // 2)), np.zeros((mix, n, n // 2))
        R, GP, GD = self.hist
        n0 = np.sqrt(_split(f1, 1.0, L["F1"])) + 1e-300
        L["F2"][:] = 0.0
        L["P"][:] = 0.0
        L["D"][:] = 0.0
        G = np.zeros((mix, mix))
        out = np.zeros((2, mix))
        best, since, w = 1.0, 0, None
        for cyc in range(maxcyc):
            self.vcycle()
            k, used = cyc % mix, min(cyc + 1, mix)
            _keep(*self._args(L), R, GP, GD, k, used, nb, out)
            res = np.sqrt(out[0, k]) / n0
            if res < tol:
                break
            if res < 0.5 * best:
                best, since = res, 0
            else:
                since += 1
                if since > 6:
                    break
            if cyc == maxcyc - 1:
                break
            if w is None:                       # both equations count alike, as the first cycle left them
                w = 1.0 / np.maximum(out[:, k], 1e-300)
            G[k, :used] = G[:used, k] = w @ out[:, :used]
            q = 1.0 / np.sqrt(np.maximum(np.diag(G)[:used], 1e-300))
            A = G[:used, :used] * q[:, None] * q[None, :] + 1e-13 * np.eye(used)
            a = np.linalg.solve(A, q) * q
            a /= a.sum()
            if not np.isfinite(a).all() or np.abs(a).sum() > 1e4:       # (nearly parallel residuals)
                a = np.zeros(used)
                a[k] = 1.0
            _blend(GP, GD, a, used, L["P"], L["D"])
        _join(L["P"], self.p)
        _join(L["D"], self.d)
        return self.d, self.p, cyc + 1, res
