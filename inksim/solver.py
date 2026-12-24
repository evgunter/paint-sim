"""
2.5-D thin-film solver for several miscible inks on a flat, pre-wetted surface.

Physics (lubrication theory, film thickness h(x, y, t) << lateral scales):

  * capillary pressure  -sigma_s * lap(h)   (sigma_s = local surface tension)
  * hydrostatic + baroclinic pressure from the (depth-varying) ink density
  * Marangoni shear stress grad(sigma_s) at the free surface
  * per-layer viscosity (log-mixed from the ink fractions)
  * a weak repulsive film pressure A/h^3 so the wet film cannot rupture
  * optional drying: water evaporates from the top (rate E), the solids
    fraction s of each column rises, and the viscosity diverges as s nears the
    packing fraction s_set, which freezes the pattern.  A column concentration
    factor z (wet thickness it was deposited with / thickness now) is carried
    with the depth-integrated flow; pigment per unit area is h * z.

Colour is resolved in depth with Lz "sigma layers" (each layer is h/Lz thick).
Inside every column the horizontal velocity profile u(z) is integrated exactly
for piecewise-constant viscosity and pressure gradient, which gives the volume
flux carried by each layer; vertical exchange between layers follows from
continuity.  Inks are transported with a conservative MUSCL (MC-limited)
finite-volume scheme, so pigment never diffuses physically (as in reality,
where pigment diffusion is ~1 um over 10 s).

Time stepping: the stiff capillary/gravity part of the film equation is
treated implicitly (backward Euler on the linearised operator) with a
geometric multigrid solver for the coupled (dh, dp) system, à la Cahn-Hilliard
solvers.  Everything else is explicit, with an adaptive CFL time step.  The
film is updated from the fluxes of that solve, so its residual is an error in
h; the tolerance tightens with the stiffness dt*M*sigma/dx^4 so that grid-scale
ripples in thick drops are damped rather than fed (see ThinFilmSim.step).

Units: SI throughout.  Grid: cell-centred, N x N, closed (no-flux) walls.
"""
import numpy as np
from numba import get_num_threads, njit, prange

# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------


@njit(cache=True, inline="always")
def _mc(a, b):
    """Monotonised-central slope limiter."""
    if a * b <= 0.0:
        return 0.0
    aa = abs(a)
    bb = abs(b)
    m = min(2.0 * aa, 2.0 * bb, 0.5 * (aa + bb))
    return m if a > 0.0 else -m


@njit(cache=True, inline="always")
def _face_val(cm2, cm1, cp1, cp2, q):
    """MUSCL face value between cells m1|p1 for flux direction sign(q)."""
    if q > 0.0:
        return cm1 + 0.5 * _mc(cm1 - cm2, cp1 - cm1)
    else:
        return cp1 - 0.5 * _mc(cp2 - cp1, cp1 - cm1)


# ----------------------------------------------------------------------------
# column properties
# ----------------------------------------------------------------------------


@njit(parallel=True, cache=True, error_model="numpy")
def column_props(h, c, rho_k, lnmu_k, sig_k, sol_k, g, A_dis,
                 rhoL, lnmuL, rmu, hR, sig_top, beta, swet, body, ln_body):
    """Density, viscosity (its log, and its square root rmu), surface tension and
    solids of every column from its inks.  Drip paint (fraction body[l, j, i] of a
    layer) is ln_body thicker in log viscosity; ln_body = 0 leaves it out.  Loops run
    along rows, ink by ink, so memory is read contiguously."""
    K, Lz, n0, n1 = c.shape
    dz = 1.0 / Lz
    with_body = ln_body != 0.0
    for j in prange(n0):
        sw = np.zeros(n1)
        st = np.zeros(n1)
        acc = np.zeros(n1)
        for l in range(Lz):
            for i in range(n1):
                rhoL[l, j, i] = 0.0
                lnmuL[l, j, i] = 0.0
            for k in range(K):
                rk, mk, sk = rho_k[k], lnmu_k[k], sol_k[k]
                for i in range(n1):
                    ck = c[k, l, j, i]
                    rhoL[l, j, i] += ck * rk
                    lnmuL[l, j, i] += ck * mk
                    sw[i] += ck * sk
            if with_body:
                for i in range(n1):
                    lnmuL[l, j, i] = lnmuL[l, j, i] + ln_body * body[l, j, i]
        for i in range(n1):
            swet[j, i] = sw[i] * dz
        for l in range(Lz - 1, -1, -1):
            for i in range(n1):
                hR[l, j, i] = h[j, i] * (acc[i] + 0.5 * rhoL[l, j, i] * dz)
                acc[i] += rhoL[l, j, i] * dz
        for k in range(K):
            for i in range(n1):
                st[i] += c[k, Lz - 1, j, i] * sig_k[k]
        for i in range(n1):
            sig_top[j, i] = st[i]
            # effective density seen by the implicit gravity term: weights from
            # the unit-pressure-gradient velocity profile of this column
            hh = h[j, i]
            d = hh * dz
            ub = 0.0
            Sb = -d * Lz
            wsum = 0.0
            re = 0.0
            for l in range(Lz):
                rmu[l, j, i] = np.exp(0.5 * lnmuL[l, j, i])
                mu = rmu[l, j, i] * rmu[l, j, i]
                ql = ub * d + (Sb * d * d * 0.5 + d * d * d / 6.0) / mu
                ub += (Sb * d + d * d * 0.5) / mu
                Sb += d
                zeta = (l + 0.5) * dz
                re += -ql * (hR[l, j, i] / hh + zeta * rhoL[l, j, i])
                wsum += -ql
            re /= wsum
            beta[j, i] = g * re + 3.0 * A_dis / hh ** 4


@njit(parallel=True, cache=True)
def surface_pressure(h, sig, A_dis, dx, ps):
    n0, n1 = h.shape
    idx2 = 1.0 / (dx * dx)
    for j in prange(n0):
        for i in range(n1):
            hc = h[j, i]
            lap = 0.0
            if i > 0:
                lap += h[j, i - 1] - hc
            if i < n1 - 1:
                lap += h[j, i + 1] - hc
            if j > 0:
                lap += h[j - 1, i] - hc
            if j < n0 - 1:
                lap += h[j + 1, i] - hc
            ps[j, i] = -sig[j, i] * lap * idx2 - A_dis / hc ** 3


@njit(cache=True, error_model="numpy")
def _face_row(n, Lz, dx, g, gt, h0, h1, p0, p1, s0, s1, f0, f1, R0, R1, r0, r1, m0, m1, q, w, M, Q, Sb, G, W):
    """Layer fluxes through a row of n faces between cells 0 | 1: exact for a pressure
    gradient G and viscosity that are constant within each layer.
    In: film h, pressure p, surface tension s and its cap f; per layer hydrostatic R,
    density r and root of the viscosity m; gt: gravity along the row's faces (a tilted
    canvas).  Out: layer fluxes q (Lz, n) and their sum Q,
    pressure mobility M, each layer's share w (Lz, n) of a pressure-driven flux, and the
    shear stress on the base Sb.  G (Lz, n), W (7, n): work space."""
    d, dh, dp, tot, ub, S, ub1 = W[0], W[1], W[2], W[3], W[4], W[5], W[6]
    for i in range(n):
        d[i] = 0.5 * (h0[i] + h1[i]) / Lz
        dh[i] = g * (h1[i] - h0[i]) / dx
        dp[i] = (p1[i] - p0[i]) / dx
        tot[i] = 0.0
    for l in range(Lz):
        z = 0.5 * (l + 0.5) / Lz
        Gl, a0, a1, b0, b1 = G[l], R0[l], R1[l], r0[l], r1[l]
        for i in range(n):
            v = dp[i] + g * (a1[i] - a0[i]) / dx + z * (b0[i] + b1[i]) * dh[i]
            if gt != 0.0:
                v -= 0.5 * gt * (b0[i] + b1[i])
            Gl[i] = v
            tot[i] += v
    for i in range(n):
        S[i] = (s1[i] - s0[i]) / dx * 0.5 * (f0[i] + f1[i]) - d[i] * tot[i]
        Sb[i] = S[i]
        ub[i] = 0.0
        ub1[i] = 0.0
        Q[i] = 0.0
        M[i] = 0.0
    for l in range(Lz):
        Gl, a0, a1, ql, wl = G[l], m0[l], m1[l], q[l], w[l]
        for i in range(n):
            e = d[i]
            m = 1.0 / (a0[i] * a1[i])
            v = ub[i] * e + (S[i] * 0.5 + Gl[i] * e / 6.0) * e * e * m
            ub[i] += (S[i] + Gl[i] * e * 0.5) * e * m
            S[i] += e * Gl[i]
            ql[i] = v
            Q[i] += v
            S1 = (l - Lz) * e                        # the same for a unit pressure gradient
            v = ub1[i] * e + (S1 * 0.5 + e / 6.0) * e * e * m
            ub1[i] += (S1 + e * 0.5) * e * m
            wl[i] = v
            M[i] -= v
    for l in range(Lz):
        wl = w[l]
        for i in range(n):
            wl[i] = -wl[i] / M[i]


@njit(parallel=True, cache=True)
def face_fluxes(h, ps, sig, cap, hR, rho, rmu, dx, g, gx, gy, qx, qy, wx, wy, Mx, My, Qx, Qy, Sx, Sy):
    """_face_row on all x faces (arrays (.., n, n + 1)) and y faces ((.., n + 1, n)); the
    walls keep their zeros."""
    Lz, n, _ = hR.shape
    for j in prange(n):
        G, W = np.empty((Lz, n)), np.empty((7, n))
        _face_row(n - 1, Lz, dx, g, gx, h[j, :-1], h[j, 1:], ps[j, :-1], ps[j, 1:], sig[j, :-1], sig[j, 1:],
                  cap[j, :-1], cap[j, 1:], hR[:, j, :-1], hR[:, j, 1:], rho[:, j, :-1], rho[:, j, 1:],
                  rmu[:, j, :-1], rmu[:, j, 1:], qx[:, j, 1:n], wx[:, j, 1:n], Mx[j, 1:n], Qx[j, 1:n], Sx[j, 1:n], G, W)
        if j > 0:
            _face_row(n, Lz, dx, g, gy, h[j - 1], h[j], ps[j - 1], ps[j], sig[j - 1], sig[j], cap[j - 1], cap[j],
                      hR[:, j - 1], hR[:, j], rho[:, j - 1], rho[:, j], rmu[:, j - 1], rmu[:, j],
                      qy[:, j], wy[:, j], My[j], Qy[j], Sy[j], G, W)


@njit(parallel=True, cache=True)
def total_fluxes(qx, qy, wx, wy, Mx, My, p, dx, fx, fy, use_f, ex, ey, Ex, Ey):
    """Layer fluxes including the implicit pressure p: e = f q - w M grad p, and their
    sums E over the layers (f: the yield stress's factors, already in M)."""
    Lz, n = qx.shape[0], qx.shape[1]
    for j in prange(n):
        F = np.zeros(n + 1)
        for i in range(1, n):
            F[i] = -Mx[j, i] * (p[j, i] - p[j, i - 1]) / dx
            Ex[j, i] = 0.0
        for l in range(Lz):
            for i in range(1, n):
                v = (fx[j, i] * qx[l, j, i] if use_f else qx[l, j, i]) + wx[l, j, i] * F[i]
                ex[l, j, i] = v
                Ex[j, i] += v
        if j > 0:
            for i in range(n):
                F[i] = -My[j, i] * (p[j, i] - p[j - 1, i]) / dx
                Ey[j, i] = 0.0
            for l in range(Lz):
                for i in range(n):
                    v = (fy[j, i] * qy[l, j, i] if use_f else qy[l, j, i]) + wy[l, j, i] * F[i]
                    ey[l, j, i] = v
                    Ey[j, i] += v


@njit(parallel=True, cache=True)
def box2(a, w, out):
    """Average over w x w cells (w odd) twice, layer by layer; edge values repeat outside."""
    Lz, n0, n1 = a.shape
    r = w // 2
    for l in prange(Lz):
        t = np.empty((n0, n1))
        row = np.empty(n1)
        for j in range(n0):
            row[:] = a[l, j]
            for _ in range(2):
                s = (r + 1) * row[0]
                for i in range(1, r + 1):
                    s += row[min(i, n1 - 1)]
                for i in range(n1):
                    t[j, i] = s / w
                    s += row[min(i + r + 1, n1 - 1)] - row[max(i - r, 0)]
                row[:] = t[j]
        o = out[l]
        for k in range(2):
            x, y = (t, o) if k == 0 else (o, t)
            s_ = (r + 1) * x[0]
            for j in range(1, r + 1):
                q = x[min(j, n0 - 1)]
                for i in range(n1):
                    s_[i] += q[i]
            for j in range(n0):
                hi, lo, z = x[min(j + r + 1, n0 - 1)], x[max(j - r, 0)], y[j]
                for i in range(n1):
                    z[i] = s_[i] / w
                    s_[i] += hi[i] - lo[i]
        o[:] = t


@njit(cache=True)
def _scaled(n, f, x, out):
    for i in range(n):
        out[i] = f * x[i]


@njit(cache=True)
def _add_pair(n, f, x, y, out):
    for i in range(n):
        out[i] += f * (x[i] + y[i])


@njit(cache=True)
def _gauss_row(n, r, k, row, out):
    """One row averaged along itself; end values repeat outside."""
    b = np.empty(n + 2 * r)
    for i in range(n + 2 * r):
        b[i] = row[min(max(i - r, 0), n - 1)]
    _scaled(n, k[0], b[r:r + n], out)
    for m in range(1, r + 1):
        _add_pair(n, k[m], b[r - m:r - m + n], b[r + m:r + m + n], out)


@njit(parallel=True, cache=True)
def gauss2(a, sigma):
    """Gaussian average (sigma in cells, cut off at 4 sigma); edge values repeat outside."""
    n0, n1 = a.shape
    r = int(4.0 * sigma + 0.5)
    k = np.exp(-0.5 * (np.arange(r + 1) / sigma) ** 2)
    k /= k[0] + 2.0 * k[1:].sum()
    t, out = np.empty((n0, n1)), np.empty((n0, n1))
    for j in prange(n0):                             # down the columns, a row at a time
        _scaled(n1, k[0], a[j], t[j])
        for m in range(1, r + 1):
            _add_pair(n1, k[m], a[max(j - m, 0)], a[min(j + m, n0 - 1)], t[j])
    for j in prange(n0):
        _gauss_row(n1, r, k, t[j], out[j])
    return out


@njit(parallel=True, cache=True)
def binomial(a, out):
    """[1 2 1] / 4 along both axes; edge values repeat outside."""
    n0, n1 = a.shape
    for j in prange(n0):
        x, y, z = a[max(j - 1, 0)], a[j], a[min(j + 1, n0 - 1)]
        t = np.empty(n1 + 2)
        for i in range(n1):
            t[i + 1] = 0.25 * (x[i] + 2.0 * y[i] + z[i])
        t[0], t[n1 + 1] = t[1], t[n1]
        for i in range(n1):
            out[j, i] = 0.25 * (t[i] + 2.0 * t[i + 1] + t[i + 2])


@njit(parallel=True, cache=True, error_model="numpy")
def marangoni_cap(s, h, rmu_top, Ucap, dx, out):
    """Cell factor limiting the Marangoni surface speed |tau| h / mu_top to Ucap."""
    n0, n1 = s.shape
    for j in prange(n0):
        for i in range(n1):
            c = s[j, i]
            gx = max(abs(s[j, min(i + 1, n1 - 1)] - c), abs(c - s[j, max(i - 1, 0)])) / dx
            gy = max(abs(s[min(j + 1, n0 - 1), i] - c), abs(c - s[max(j - 1, 0), i])) / dx
            out[j, i] = 1.0 / (1.0 + np.sqrt(gx * gx + gy * gy) * h[j, i] / (rmu_top[j, i] ** 2 * Ucap))


@njit(parallel=True, cache=True, error_model="numpy")
def yield_factors(Sx, Sy, body, tau_y, fmin, fx, fy):
    """Bingham flux factors on the faces from the shear stress on the base there (Sx, Sy,
    zero on the walls): 1 - 3/2 r + 1/2 r^3, r = yield stress / stress, at least fmin."""
    Lz, n, _ = body.shape
    ty, cx, cy = np.empty((n, n)), np.empty((n, n)), np.empty((n, n))
    for j in prange(n):
        for i in range(n):
            ty[j, i] = 0.0
        for l in range(Lz):
            for i in range(n):
                ty[j, i] += body[l, j, i]
        for i in range(n):                           # in proportion to the drip paint
            ty[j, i] *= tau_y / Lz
            cx[j, i] = (Sx[j, i] + Sx[j, i + 1]) / ((i > 0) + (i < n - 1))
            cy[j, i] = (Sy[j, i] + Sy[j + 1, i]) / ((j > 0) + (j < n - 1))
    for j in prange(n):
        for i in range(1, n):
            v = 0.5 * (cy[j, i - 1] + cy[j, i])
            r = min(0.5 * (ty[j, i - 1] + ty[j, i]) / max(np.sqrt(Sx[j, i] ** 2 + v * v), 1e-30), 1.0)
            fx[j, i] = max((1.0 - r) ** 2 * (1.0 + 0.5 * r), fmin)
        if j > 0:
            for i in range(n):
                v = 0.5 * (cx[j - 1, i] + cx[j, i])
                r = min(0.5 * (ty[j - 1, i] + ty[j, i]) / max(np.sqrt(Sy[j, i] ** 2 + v * v), 1e-30), 1.0)
                fy[j, i] = max((1.0 - r) ** 2 * (1.0 + 0.5 * r), fmin)


# ----------------------------------------------------------------------------
# multigrid for   d - dt div(M grad p) = f1 ;   p + sig lap(d) - beta d = f2
# ----------------------------------------------------------------------------


# Red-black smoothing, V(2,2) cycles.  Each colour of the checkerboard has arrays of
# its own (colour, row + 1, cell + 1), with a rim of zeros, so a half-sweep reads and
# writes contiguous memory in parallel lanes; and all four half-sweeps of a cycle's leg
# run in one pass over the rows, each a row behind the one before.

@njit(cache=True, error_model="numpy")
def _relax(n, xw, xe, ys, yn, sg, b, f1, f2, pw, pe, ps, pn, dw, de, ds, dn, p, d):
    """New d, p of one colour along a row, exactly solving the two equations of each cell."""
    for m in range(n):
        a = xw[m] + xe[m] + ys[m] + yn[m]
        r1 = f1[m] + xw[m] * pw[m] + xe[m] * pe[m] + ys[m] * ps[m] + yn[m] * pn[m]
        r2 = f2[m] - sg[m] * (dw[m] + de[m] + ds[m] + dn[m])
        dd = (r1 - a * r2) / (1.0 + a * b[m])
        d[m] = dd
        p[m] = r2 + b[m] * dd


@njit(cache=True, error_model="numpy")
def _relax0(n, xw, xe, ys, yn, b, f1, f2, p, d):
    """The same where the other colour is still zero."""
    for m in range(n):
        a = xw[m] + xe[m] + ys[m] + yn[m]
        dd = (f1[m] - a * f2[m]) / (1.0 + a * b[m])
        d[m] = dd
        p[m] = f2[m] + b[m] * dd


@njit(cache=True, error_model="numpy")
def _resid(n, xw, xe, ys, yn, sg, b, f1, f2, pw, pe, ps, pn, dw, de, ds, dn, p, d, r1, r2):
    for m in range(n):
        a = xw[m] + xe[m] + ys[m] + yn[m]
        r1[m] = f1[m] - d[m] + (xw[m] * pw[m] + xe[m] * pe[m] + ys[m] * ps[m] + yn[m] * pn[m] - a * p[m])
        r2[m] = f2[m] - p[m] - sg[m] * (dw[m] + de[m] + ds[m] + dn[m]) + b[m] * d[m]


@njit(cache=True, error_model="numpy")
def _sweep(c, j, h, X, Y, SG, B, F1, F2, P, D, zero):
    """Half-sweep: colour c of row j (from 0); h cells of a colour per row."""
    o, r, s = 1 - c, j + 1, (j + c) % 2
    e = h + 1
    if zero:
        _relax0(h, X[c, r, 1:e], X[o, r, 1 + s:e + s], Y[c, r, 1:e], Y[o, r + 1, 1:e], B[c, r, 1:e],
                F1[c, r, 1:e], F2[c, r, 1:e], P[c, r, 1:e], D[c, r, 1:e])
    else:
        _relax(h, X[c, r, 1:e], X[o, r, 1 + s:e + s], Y[c, r, 1:e], Y[o, r + 1, 1:e], SG[c, r, 1:e], B[c, r, 1:e],
               F1[c, r, 1:e], F2[c, r, 1:e],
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
def _down(X, Y, SG, B, F1, F2, P, D, zero, G1, G2):
    """Two red-black sweeps, then the residual averaged onto the coarser level's right-hand sides."""
    n = X.shape[1] - 2
    h = n // 2
    r1, r2 = np.empty((2, h)), np.empty((2, h))
    for t in range(n + 4):
        for q in range(4):
            j = t - q
            if 0 <= j < n:
                _sweep(q % 2, j, h, X, Y, SG, B, F1, F2, P, D, zero and q == 0)
        j = t - 4
        if 0 <= j < n:
            _residual0(j, h, X, Y, SG, B, F1, F2, P, D, r1[j % 2], r2[j % 2])
            if j % 2:
                J = j // 2
                s = J % 2
                for m in range(h // 2):              # cells I = 2 m + s are colour 0 of row J
                    G1[0, J + 1, m + 1] = 0.25 * (r1[0, 2 * m + s] + r1[1, 2 * m + s])
                    G2[0, J + 1, m + 1] = 0.25 * (r2[0, 2 * m + s] + r2[1, 2 * m + s])
                    G1[1, J + 1, m + 1] = 0.25 * (r1[0, 2 * m + 1 - s] + r1[1, 2 * m + 1 - s])
                    G2[1, J + 1, m + 1] = 0.25 * (r2[0, 2 * m + 1 - s] + r2[1, 2 * m + 1 - s])


@njit(cache=True, error_model="numpy")
def _open(C, J, w):
    """Row J of a coarse field in its natural order, with the edge cells repeated outside."""
    h = C.shape[2] - 2
    s = J % 2
    for m in range(h):
        w[1 + 2 * m + s] = C[0, J + 1, m + 1]
        w[2 + 2 * m - s] = C[1, J + 1, m + 1]
    w[0] = w[1]
    w[2 * h + 1] = w[2 * h]


@njit(cache=True, error_model="numpy")
def _add(h, a, b, a2, b2, out):
    for m in range(h):
        out[m] += 0.5625 * a[m] + 0.1875 * b[m] + 0.1875 * a2[m] + 0.0625 * b2[m]


@njit(cache=True, error_model="numpy")
def _up(X, Y, SG, B, F1, F2, P, D, Pc, Dc, norm):
    """Add the coarser level's correction (to the second colour: the first is about to be solved
    from it), two red-black sweeps; returns the sum of the squared residuals r1 if `norm`."""
    n = X.shape[1] - 2
    h = n // 2
    wp, wd = np.empty((3, h + 2)), np.empty((3, h + 2))
    r1, r2 = np.empty(h), np.empty(h)
    have = -1
    tot = 0.0
    for t in range(-1, n + (4 if norm else 3)):
        j = t + 1
        if j < n:
            J = j // 2
            K = min(max(J - 1 if j % 2 == 0 else J + 1, 0), h - 1)
            while have < max(J, K):
                have += 1
                _open(Pc, have, wp[have % 3])
                _open(Dc, have, wd[have % 3])
            s = (j + 1) % 2                          # cells i = 2 m + s, over coarse cells m
            u = 0 if s == 0 else 2                   # and their neighbours m - 1 or m + 1
            _add(h, wp[J % 3, 1:h + 1], wp[K % 3, 1:h + 1], wp[J % 3, u:h + u], wp[K % 3, u:h + u], P[1, j + 1, 1:h + 1])
            _add(h, wd[J % 3, 1:h + 1], wd[K % 3, 1:h + 1], wd[J % 3, u:h + u], wd[K % 3, u:h + u], D[1, j + 1, 1:h + 1])
        for q in range(4):
            j = t - q
            if 0 <= j < n:
                _sweep(q % 2, j, h, X, Y, SG, B, F1, F2, P, D, False)
        j = t - 4
        if norm and 0 <= j < n:
            _residual0(j, h, X, Y, SG, B, F1, F2, P, D, r1, r2)
            for m in range(h):
                tot += r1[m] * r1[m]
    return tot


# The same two steps split over the cores. Each band of rows first does what needs nothing from the
# bands beside it (a trapezoid: one row less at each border with every half-sweep), then the gaps
# round the borders are filled in. Every half-sweep still sees exactly the values it would see in
# _down and _up, so the numbers are the same; only the residuals are summed in another order.

@njit(cache=True, error_model="numpy")
def _band(a, b, lo, hi, first, h, X, Y, SG, B, F1, F2, P, D, zero):
    """Four half-sweeps over rows a to b, as far as they go without the neighbouring bands
    (lo, hi: there is one). first: margin of the first half-sweep."""
    for t in range(a, b + 3):
        for q in range(4):
            j = t - q
            w = q + first
            if a + (w if lo else 0) <= j < b - (w if hi else 0):
                _sweep(q % 2, j, h, X, Y, SG, B, F1, F2, P, D, zero and q == 0)


@njit(cache=True, error_model="numpy")
def _gap(b, first, h, X, Y, SG, B, F1, F2, P, D):
    """The rest of the four half-sweeps round the border between two bands, at row b."""
    for q in range(4):
        w = q + first
        for j in range(b - w, b + w):
            _sweep(q % 2, j, h, X, Y, SG, B, F1, F2, P, D, False)


@njit(cache=True, error_model="numpy")
def _restrict_rows(J0, J1, h, X, Y, SG, B, F1, F2, P, D, G1, G2):
    r1, r2 = np.empty((2, h)), np.empty((2, h))
    for J in range(J0, J1):
        for u in range(2):
            _residual0(2 * J + u, h, X, Y, SG, B, F1, F2, P, D, r1[u], r2[u])
        s = J % 2
        for m in range(h // 2):
            G1[0, J + 1, m + 1] = 0.25 * (r1[0, 2 * m + s] + r1[1, 2 * m + s])
            G2[0, J + 1, m + 1] = 0.25 * (r2[0, 2 * m + s] + r2[1, 2 * m + s])
            G1[1, J + 1, m + 1] = 0.25 * (r1[0, 2 * m + 1 - s] + r1[1, 2 * m + 1 - s])
            G2[1, J + 1, m + 1] = 0.25 * (r2[0, 2 * m + 1 - s] + r2[1, 2 * m + 1 - s])


@njit(cache=True, error_model="numpy")
def _correct_rows(a, b, h, P, D, Pc, Dc):
    """The coarser level's correction, added to the second colour of rows a to b."""
    wp, wd = np.empty((3, h + 2)), np.empty((3, h + 2))
    have = max(a // 2 - 2, -1)
    for j in range(a, b):
        J = j // 2
        K = min(max(J - 1 if j % 2 == 0 else J + 1, 0), h - 1)
        while have < max(J, K):
            have += 1
            _open(Pc, have, wp[have % 3])
            _open(Dc, have, wd[have % 3])
        s = (j + 1) % 2
        u = 0 if s == 0 else 2
        _add(h, wp[J % 3, 1:h + 1], wp[K % 3, 1:h + 1], wp[J % 3, u:h + u], wp[K % 3, u:h + u], P[1, j + 1, 1:h + 1])
        _add(h, wd[J % 3, 1:h + 1], wd[K % 3, 1:h + 1], wd[J % 3, u:h + u], wd[K % 3, u:h + u], D[1, j + 1, 1:h + 1])


@njit(cache=True, error_model="numpy")
def _norm_rows(a, b, h, X, Y, SG, B, F1, F2, P, D):
    r1, r2 = np.empty(h), np.empty(h)
    tot = 0.0
    for j in range(a, b):
        _residual0(j, h, X, Y, SG, B, F1, F2, P, D, r1, r2)
        for m in range(h):
            tot += r1[m] * r1[m]
    return tot


@njit(cache=True, error_model="numpy", parallel=True)
def _down_par(X, Y, SG, B, F1, F2, P, D, zero, G1, G2, nb):
    n = X.shape[1] - 2
    h = n // 2
    w = n // nb                                  # (a multiple of 4)
    for k in prange(nb):
        _band(k * w, (k + 1) * w, k > 0, k < nb - 1, 0, h, X, Y, SG, B, F1, F2, P, D, zero)
    for k in prange(nb):
        if k > 0:
            _gap(k * w, 0, h, X, Y, SG, B, F1, F2, P, D)
    for k in prange(nb):
        _restrict_rows(k * w // 2, (k + 1) * w // 2, h, X, Y, SG, B, F1, F2, P, D, G1, G2)


@njit(cache=True, error_model="numpy", parallel=True)
def _up_par(X, Y, SG, B, F1, F2, P, D, Pc, Dc, norm, nb):
    n = X.shape[1] - 2
    h = n // 2
    w = n // nb
    for k in prange(nb):
        _correct_rows(k * w, (k + 1) * w, h, P, D, Pc, Dc)
        _band(k * w, (k + 1) * w, k > 0, k < nb - 1, 1, h, X, Y, SG, B, F1, F2, P, D, False)
    for k in prange(nb):
        if k > 0:
            _gap(k * w, 1, h, X, Y, SG, B, F1, F2, P, D)
    tot = np.zeros(nb)
    if norm:
        for k in prange(nb):
            tot[k] = _norm_rows(k * w, (k + 1) * w, h, X, Y, SG, B, F1, F2, P, D)
    return tot.sum()


@njit(cache=True, error_model="numpy", parallel=True)
def _keep(X, Y, SG, B, F1, F2, P, D, R, GP, GD, nb):
    """Store a cycle's result (P, D) and its residuals R (first colour only: the second one's are zero);
    returns the sums of their squares."""
    n = X.shape[1] - 2
    h = n // 2
    w = n // nb
    s1, s2 = np.zeros(nb), np.zeros(nb)
    for k in prange(nb):
        a1, a2 = 0.0, 0.0
        for j in range(k * w, (k + 1) * w):
            _residual0(j, h, X, Y, SG, B, F1, F2, P, D, R[0, j], R[1, j])
            for m in range(h):
                a1 += R[0, j, m] ** 2
                a2 += R[1, j, m] ** 2
            for c in range(2):
                for m in range(h):
                    GP[c, j, m] = P[c, j + 1, m + 1]
                    GD[c, j, m] = D[c, j + 1, m + 1]
        s1[k], s2[k] = a1, a2
    return s1.sum(), s2.sum()


@njit(cache=True, error_model="numpy", parallel=True)
def _products(R, k, used, w1, w2, nb, out):
    """Scalar products of residual k with every stored one."""
    n, h = R.shape[2], R.shape[3]
    w = n // nb
    t = np.zeros((nb, used))
    for b in prange(nb):
        for j in range(b * w, (b + 1) * w):
            for i in range(used):
                a = 0.0
                for m in range(h):
                    a += w1 * R[k, 0, j, m] * R[i, 0, j, m] + w2 * R[k, 1, j, m] * R[i, 1, j, m]
                t[b, i] += a
    for i in range(used):
        out[i] = t[:, i].sum()


@njit(cache=True, error_model="numpy", parallel=True)
def _blend(GP, GD, a, used, P, D):
    """(P, D) = the stored results, mixed with the weights a."""
    n, h = GP.shape[2], GP.shape[3]
    for j in prange(n):
        for c in range(2):
            for m in range(h):
                P[c, j + 1, m + 1] = a[0] * GP[0, c, j, m]
                D[c, j + 1, m + 1] = a[0] * GD[0, c, j, m]
            for i in range(1, used):
                for m in range(h):
                    P[c, j + 1, m + 1] += a[i] * GP[i, c, j, m]
                    D[c, j + 1, m + 1] += a[i] * GD[i, c, j, m]


@njit(cache=True, error_model="numpy")
def _bottom(X, Y, SG, B, F1, F2, P, D, sweeps):
    n = X.shape[1] - 2
    P[:] = 0.0
    D[:] = 0.0
    for _ in range(sweeps):
        for c in range(2):
            for j in range(n):
                _sweep(c, j, n // 2, X, Y, SG, B, F1, F2, P, D, False)


@njit(cache=True, error_model="numpy")
def _coefficients(Mx, My, sig, beta, dt, dx, X, Y, SG, B):
    """A level's coefficients, colour by colour: dt M / dx^2 on the west and south faces, sigma / dx^2,
    and what multiplies d in the second equation."""
    n = sig.shape[0]
    q = 1.0 / (dx * dx)
    for j in range(n):
        ny = (j > 0) + (j < n - 1)
        for c in range(2):
            s = (j + c) % 2
            for m in range(n // 2):
                i = 2 * m + s
                X[c, j + 1, m + 1] = dt * q * Mx[j, i] if i > 0 else 0.0
                Y[c, j + 1, m + 1] = dt * q * My[j, i] if j > 0 else 0.0
                g = sig[j, i] * q
                SG[c, j + 1, m + 1] = g
                B[c, j + 1, m + 1] = g * (ny + (i > 0) + (i < n - 1)) + beta[j, i]


@njit(cache=True, error_model="numpy")
def _coarsen(sig, beta, Mx, My, sigc, betac, Mxc, Myc):
    n = sigc.shape[0]
    for J in range(n):
        for I in range(n):
            a, b = 2 * J, 2 * I
            sigc[J, I] = 0.25 * (sig[a, b] + sig[a, b + 1] + sig[a + 1, b] + sig[a + 1, b + 1])
            betac[J, I] = 0.25 * (beta[a, b] + beta[a, b + 1] + beta[a + 1, b] + beta[a + 1, b + 1])
            if I > 0:
                Mxc[J, I] = 0.5 * (Mx[a, b] + Mx[a + 1, b])
            if J > 0:
                Myc[J, I] = 0.5 * (My[a, b] + My[a, b + 1])


@njit(cache=True, error_model="numpy")
def _split(a, scale, C):
    n = a.shape[0]
    tot = 0.0
    for j in range(n):
        for c in range(2):
            s = (j + c) % 2
            for m in range(n // 2):
                v = scale * a[j, 2 * m + s]
                C[c, j + 1, m + 1] = v
                tot += v * v
    return tot


@njit(cache=True, error_model="numpy")
def _join(C, a):
    n = a.shape[0]
    for j in range(n):
        for c in range(2):
            s = (j + c) % 2
            for m in range(n // 2):
                a[j, 2 * m + s] = C[c, j + 1, m + 1]


class Multigrid:
    def __init__(self, n, dx, ncoarse=4):
        self.levels = []
        nn, h = n, dx
        while True:
            L = dict(n=nn, dx=h, Mx=np.zeros((nn, nn + 1)), My=np.zeros((nn + 1, nn)),
                     sig=np.zeros((nn, nn)), beta=np.zeros((nn, nn)))
            for k in ("X", "Y", "SG", "B", "F1", "F2", "P", "D"):       # a rim of zeros round each colour
                L[k] = np.zeros((2, nn + 2, nn // 2 + 2))
            self.levels.append(L)
            if nn % 4 or nn // 2 < ncoarse:     # every level needs an even number of cells
                break
            nn //= 2
            h *= 2.0
        if nn % 2 or nn > 14:       # (the coarsest level is only relaxed: it must be small)
            raise ValueError(f"{n} cells won't do: use a power of two, or 3, 5 or 7 times one"
                             " (256, 384, 512, 640, 768, 896, 1024)")
        self.d, self.p = np.zeros((n, n)), np.zeros((n, n))

    def setup(self, Mx, My, sig, beta, dt):
        self.dt = dt
        self.levels[0].update(Mx=Mx, My=My, sig=sig, beta=beta)
        for a, b in zip(self.levels[:-1], self.levels[1:]):
            _coarsen(a["sig"], a["beta"], a["Mx"], a["My"], b["sig"], b["beta"], b["Mx"], b["My"])
        for L in self.levels:
            _coefficients(L["Mx"], L["My"], L["sig"], L["beta"], dt, L["dx"], L["X"], L["Y"], L["SG"], L["B"])

    def _args(self, L):
        return L["X"], L["Y"], L["SG"], L["B"], L["F1"], L["F2"], L["P"], L["D"]

    def vcycle(self, norm=True):
        """One V(2,2) cycle; returns the sum of the squared residuals of the first equation (0 without norm)."""
        Ls = self.levels
        for k in range(len(Ls) - 1):
            a = (*self._args(Ls[k]), k > 0, Ls[k + 1]["F1"], Ls[k + 1]["F2"])
            nb = self._bands(Ls[k]["n"])
            _down(*a) if nb < 2 else _down_par(*a, nb)
        _bottom(*self._args(Ls[-1]), 60)
        for k in range(len(Ls) - 2, -1, -1):
            a = (*self._args(Ls[k]), Ls[k + 1]["P"], Ls[k + 1]["D"], norm and k == 0)
            nb = self._bands(Ls[k]["n"])
            tot = _up(*a) if nb < 2 else _up_par(*a, nb)
        return tot

    @staticmethod
    def _bands(n):
        """Into how many bands of rows a level is split: one a thread, at least 32 rows each."""
        nb = 1
        while 2 * nb <= get_num_threads() and n % (8 * nb) == 0 and n // (2 * nb) >= 32:
            nb *= 2
        return nb

    def solve_mixed(self, f1, tol, maxcyc, mix):
        """Like solve, but each cycle starts from the mixture of the last `mix` results with the least
        residual (Anderson mixing). Plain cycles crawl where the mobility jumps, at the rims of thick
        paint; mixed ones reach the same tolerance in far fewer. The answer is still the result of a
        cycle, checked by its own residual."""
        L = self.levels[0]
        n = L["n"]
        nb = self._bands(n)
        if getattr(self, "mixR", None) is None or len(self.mixR) != mix:
            self.mixR = np.zeros((mix, 2, n, n // 2))
            self.mixP, self.mixD = np.zeros((mix, 2, n, n // 2)), np.zeros((mix, 2, n, n // 2))
        n0 = np.sqrt(_split(f1, 1.0, L["F1"])) + 1e-300
        L["F2"][:] = 0.0
        L["P"][:] = 0.0
        L["D"][:] = 0.0
        G = np.zeros((mix, mix))
        row = np.zeros(mix)
        best, since, w = 1.0, 0, None
        for cyc in range(maxcyc):
            self.vcycle(norm=False)
            k = cyc % mix
            s1, s2 = _keep(*self._args(L), self.mixR[k], self.mixP[k], self.mixD[k], nb)
            res = np.sqrt(s1) / n0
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
                w = 1.0 / max(s1, 1e-300), 1.0 / max(s2, 1e-300)
            used = min(cyc + 1, mix)
            _products(self.mixR, k, used, w[0], w[1], nb, row)
            G[k, :used] = G[:used, k] = row[:used]
            q = 1.0 / np.sqrt(np.maximum(np.diag(G)[:used], 1e-300))
            A = G[:used, :used] * q[:, None] * q[None, :] + 1e-13 * np.eye(used)
            a = np.linalg.solve(A, q) * q
            a /= a.sum()
            if not np.isfinite(a).all() or np.abs(a).sum() > 1e4:       # (nearly parallel residuals)
                a = np.zeros(used)
                a[k] = 1.0
            _blend(self.mixP, self.mixD, a, used, L["P"], L["D"])
        _join(L["P"], self.p)
        _join(L["D"], self.d)
        return self.d, self.p, cyc + 1, res

    def solve(self, f1, tol=1e-6, maxcyc=12):
        L = self.levels[0]
        n0 = np.sqrt(_split(f1, 1.0, L["F1"])) + 1e-300
        L["F2"][:] = 0.0
        L["P"][:] = 0.0
        L["D"][:] = 0.0
        res = best = 1.0
        since = 0
        for cyc in range(maxcyc):
            res = np.sqrt(self.vcycle()) / n0
            if res < tol:
                break
            # stiff solves converge unevenly (the residual can rise for a cycle);
            # give up only after 4 cycles without halving it (round-off floor)
            if res < 0.5 * best:
                best, since = res, 0
            else:
                since += 1
                if since >= 4:
                    break
        _join(L["D"], self.d)
        _join(L["P"], self.p)
        return self.d, self.p, cyc + 1, res


# ----------------------------------------------------------------------------
# colour transport
# ----------------------------------------------------------------------------


@njit(cache=True, inline="always")
def _mcs(a, b):
    """Monotonised-central slope, without branches (so that rows run in parallel lanes)."""
    aa = abs(a)
    bb = abs(b)
    x = 2.0 * aa
    y = 2.0 * bb
    z = 0.5 * (aa + bb)
    m = x if x < y else y
    m = m if m < z else z
    m = m if a * b > 0.0 else 0.0
    return m if a > 0.0 else -m


@njit(cache=True, error_model="numpy")
def _flux_row(cm2, cm1, cp1, cp2, q, n, F):
    """Upwinded MUSCL flux q * c through n faces, between cells m1|p1."""
    for i in range(n):
        up = cm1[i] + 0.5 * _mcs(cm1[i] - cm2[i], cp1[i] - cm1[i])
        dn = cp1[i] - 0.5 * _mcs(cp2[i] - cp1[i], cp1[i] - cm1[i])
        F[i] = q[i] * (up if q[i] > 0.0 else dn)


@njit(cache=True, error_model="numpy")
def _combine_row(cc, clo, cup, wb, wt, FL, FB, FT, vo, vn, dt, dx, n, has_lo, has_up, out):
    for i in range(n):
        net = 0.0 + FL[i]
        net -= FL[i + 1]
        net += FB[i]
        net -= FT[i]
        net /= dx
        if has_lo:
            net += wb[i] * (clo[i] if wb[i] > 0.0 else cc[i])
        if has_up:
            net -= wt[i] * (cc[i] if wt[i] > 0.0 else cup[i])
        out[i] = (cc[i] * vo[i] + dt * net) / vn[i]


@njit(parallel=True, cache=True, error_model="numpy")
def transport(c, h, hn, qx, qy, dt, dx, cn, rate):
    """Conservative update of ink fractions c[k, l, j, i] given effective layer
    fluxes qx (Lz, n0, n1+1), qy (Lz, n0+1, n1) and film thickness h -> hn.
    Also returns per-cell outflow rate (1/s) for the CFL control.

    Loops run along rows (i innermost) so memory is read contiguously, without
    branches in the innermost ones; rows an ink has not reached are skipped."""
    K, Lz, n0, n1 = c.shape
    for j in prange(n0):
        W = np.empty((Lz + 1, n1))          # vertical volume flux through layer interfaces
        vo = np.empty(n1)
        vn = np.empty(n1)
        for i in range(n1):
            dh = hn[j, i] - h[j, i]
            W[0, i] = 0.0
            for l in range(Lz):
                div = (qx[l, j, i + 1] - qx[l, j, i] + qy[l, j + 1, i] - qy[l, j, i]) / dx
                W[l + 1, i] = W[l, i] - div - dh / (Lz * dt)
            W[Lz, i] = 0.0
            vo[i] = h[j, i] / Lz
            vn[i] = hn[j, i] / Lz
            rmax = 0.0
            for l in range(Lz):
                out = (max(-qx[l, j, i], 0.0) + max(qx[l, j, i + 1], 0.0)
                       + max(-qy[l, j, i], 0.0) + max(qy[l, j + 1, i], 0.0)) / dx \
                    + max(W[l + 1, i], 0.0) + max(-W[l, i], 0.0)
                r = out / vo[i]
                if r > rmax:
                    rmax = r
            rate[j, i] = rmax
        FL = np.zeros(n1 + 1)
        FB = np.zeros(n1)
        FT = np.zeros(n1)
        pad = np.empty(n1 + 4)              # a row with its end values repeated
        for k in range(K):
            for l in range(Lz):
                row = c[k, l, j]
                empty = True                # nothing of this ink in reach: nothing to carry
                for jj in range(max(j - 1, 0), min(j + 2, n0)):
                    r_ = c[k, l, jj]
                    for i in range(n1):
                        if r_[i] != 0.0:
                            empty = False
                            break
                    if not empty:
                        break
                if empty and (l == 0 or not c[k, l - 1, j].any()) and (l == Lz - 1 or not c[k, l + 1, j].any()):
                    cn[k, l, j, :] = 0.0
                    continue
                pad[2:n1 + 2] = row
                pad[1] = row[0]
                pad[0] = row[0]
                pad[n1 + 2] = row[n1 - 1]
                pad[n1 + 3] = row[n1 - 1]
                _flux_row(pad[1:n1], pad[2:n1 + 1], pad[3:n1 + 2], pad[4:n1 + 3], qx[l, j, 1:n1], n1 - 1, FL[1:n1])
                if j > 0:
                    _flux_row(c[k, l, max(j - 2, 0)], c[k, l, j - 1], row, c[k, l, min(j + 1, n0 - 1)],
                              qy[l, j], n1, FB)
                else:
                    FB[:] = 0.0
                if j < n0 - 1:
                    _flux_row(c[k, l, max(j - 1, 0)], row, c[k, l, j + 1], c[k, l, min(j + 2, n0 - 1)],
                              qy[l, j + 1], n1, FT)
                else:
                    FT[:] = 0.0
                lo, up = max(l - 1, 0), min(l + 1, Lz - 1)
                _combine_row(row, c[k, lo, j], c[k, up, j], W[l], W[l + 1], FL, FB, FT, vo, vn,
                             dt, dx, n1, l > 0, l < Lz - 1, cn[k, l, j])


@njit(parallel=True, cache=True)
def transport_scalar(z, h, hn, Qx, Qy, dt, dx, zn):
    """Carry a column-averaged scalar z with the depth-integrated flux (Qx, Qy):
    z*h is conserved; same MUSCL faces as the colour transport."""
    n0, n1 = z.shape
    for j in prange(n0):
        for i in range(n1):
            zc = z[j, i]
            net = 0.0
            qL = Qx[j, i]
            if qL != 0.0:
                zm1 = z[j, i - 1]
                zm2 = z[j, i - 2] if i >= 2 else zm1
                zp2 = z[j, i + 1] if i + 1 < n1 else zc
                net += qL * _face_val(zm2, zm1, zc, zp2, qL)
            qR = Qx[j, i + 1]
            if qR != 0.0:
                zp1 = z[j, i + 1]
                zm2 = z[j, i - 1] if i >= 1 else zc
                zp2 = z[j, i + 2] if i + 2 < n1 else zp1
                net -= qR * _face_val(zm2, zc, zp1, zp2, qR)
            qB = Qy[j, i]
            if qB != 0.0:
                zm1 = z[j - 1, i]
                zm2 = z[j - 2, i] if j >= 2 else zm1
                zp2 = z[j + 1, i] if j + 1 < n0 else zc
                net += qB * _face_val(zm2, zm1, zc, zp2, qB)
            qT = Qy[j + 1, i]
            if qT != 0.0:
                zp1 = z[j + 1, i]
                zm2 = z[j - 1, i] if j >= 1 else zc
                zp2 = z[j + 2, i] if j + 2 < n0 else zp1
                net -= qT * _face_val(zm2, zc, zp1, zp2, qT)
            zn[j, i] = (zc * h[j, i] + dt * net / dx) / hn[j, i]


@njit(parallel=True, cache=True, error_model="numpy")
def renormalise(c):
    """Clip negative fractions and rescale each cell-layer to sum to one."""
    K, Lz, n0, n1 = c.shape
    for j in prange(n0):
        s = np.empty(n1)
        for l in range(Lz):
            for i in range(n1):
                s[i] = 0.0
            for k in range(K):
                for i in range(n1):
                    v = c[k, l, j, i]
                    if v < 0.0:
                        v = 0.0
                        c[k, l, j, i] = 0.0
                    s[i] += v
            for k in range(K):
                for i in range(n1):
                    if s[i] > 0.0:
                        c[k, l, j, i] /= s[i]


@njit(parallel=True, cache=True)
def hydrostatic(h, rho, hR):
    """Weight of the ink above the middle of each layer, over g."""
    Lz, n0, n1 = rho.shape
    for j in prange(n0):
        acc = np.zeros(n1)
        for l in range(Lz - 1, -1, -1):
            for i in range(n1):
                acc[i] += rho[l, j, i]
                hR[l, j, i] = h[j, i] / Lz * (acc[i] - 0.5 * rho[l, j, i])


@njit(parallel=True, cache=True, error_model="numpy")
def setting_factor(swet, z, s_set, n, lncap, lnf):
    """ln of the viscosity's rise since the ink was laid, from its solids fraction."""
    n0, n1 = z.shape
    for j in prange(n0):
        for i in range(n1):
            sw = min(swet[j, i], 0.98 * s_set)
            s = min(sw * z[j, i], s_set * (1 - 1e-9))
            lnf[j, i] = min(max(n * np.log((s_set - sw) / (s_set - s)), 0.0), lncap)


@njit(parallel=True, cache=True, error_model="numpy")
def stretch_drag(h, body, lnmuL, rmu, c, h0):
    """Thick paint on wet ink resists being stretched (see enable_stretch): the ink under
    it is made to hold it back by c mu_p h_p^3 / (h_p^2 + h0^2)^2 (Pa s/m) more, by
    raising the viscosity of the layers it glides on.  mu_p, h_p: the paint's own
    viscosity and thickness in the column."""
    Lz, n0, n1 = lnmuL.shape
    for j in prange(n0):
        for i in range(n1):
            B = ln = most = 0.0
            for l in range(Lz):
                b = body[l, j, i]
                B += b
                ln += b * lnmuL[l, j, i]
                most = max(most, 1.0 - b)
            if B < 1e-4 or most < 1e-4:
                continue                             # no paint here, or nothing but paint
            dz = h[j, i] / Lz
            hp = B * dz
            drag = c * np.exp(ln / B) * hp * hp * hp / (hp * hp + h0 * h0) ** 2
            add = drag * dz * (Lz - B) / most        # shared by the layers of ink, in series
            for l in range(Lz):
                mu = np.exp(lnmuL[l, j, i]) + add * (1.0 - body[l, j, i]) / most
                lnmuL[l, j, i] = np.log(mu)
                rmu[l, j, i] = np.sqrt(mu)


@njit(parallel=True, cache=True)
def thicken(lnmuL, rmu, lnf):
    """Raise the viscosity of every column by its setting factor."""
    Lz, n0, n1 = lnmuL.shape
    for j in prange(n0):
        f = np.empty(n1)
        for i in range(n1):
            f[i] = np.exp(0.5 * lnf[j, i])
        for l in range(Lz):
            for i in range(n1):
                lnmuL[l, j, i] += lnf[j, i]
                rmu[l, j, i] *= f[i]


@njit(cache=True, error_model="numpy")
def evaporate(h, z, swet, hn, zn, evap, keep, dt, rate, s_set, ramp, hmin):
    """Water lost in a step: hn, zn after it, in place (`keep`: add it to evap).  The rate
    fades over the last `ramp` of the way to s_set.  Returns the shortest time in which a
    column would lose all its film."""
    n0, n1 = h.shape
    tmin = np.inf
    for j in range(n0):
        for i in range(n1):
            E = 0.0
            if h[j, i] > hmin:
                E = rate * min(max((s_set - swet[j, i] * z[j, i]) / (ramp * s_set), 0.0), 1.0)
            a = hn[j, i]
            b = max(a - dt * E, min(a, hmin))
            if keep:
                evap[j, i] += a - b
            zn[j, i] = a * zn[j, i] / b
            hn[j, i] = b
            if E > 0.0:
                tmin = min(tmin, b / E)
    return tmin


# ----------------------------------------------------------------------------
# simulation object
# ----------------------------------------------------------------------------


class ThinFilmSim:
    def __init__(self, inks, N=256, L=16e-3, Lz=6, g=9.81, A_dis=2e-14,
                 marangoni_cap=0.12, sigma_smooth_passes=1, h_floor=2e-6, rt_filter=0.6,
                 dt_max=4e-3):
        self.inks = inks
        self.K = len(inks)
        self.N, self.L, self.Lz = N, L, Lz
        self.dx = L / N
        self.g = self.g0 = g              # (g: its share across the canvas, if that is tilted)
        self.A_dis = A_dis
        self.Ucap = marangoni_cap
        self.sigma_smooth_passes = sigma_smooth_passes
        self.h_floor = h_floor
        # The hydrostatic thin-film model cannot select a Rayleigh-Taylor cell size
        # (growth rate keeps rising with wavenumber), so densities driving internal
        # (baroclinic) flow are smoothed over ~rt_filter * film thickness, mimicking
        # the real non-hydrostatic cutoff near k*h ~ 1.
        self.rt_filter = rt_filter
        self.rho_k = np.array([ink.density.value for ink in inks], float)
        self.lnmu_k = np.log(np.array([ink.viscosity.value for ink in inks], float))
        self.sig_k = np.array([ink.surface_tension.value for ink in inks], float)
        self.sol_k = np.array([0.3 if getattr(ink, "solids", None) is None else ink.solids.value
                               for ink in inks], float)
        self.h = np.full((N, N), 2e-4)
        self.z = np.ones((N, N))          # concentration factor (1 = as deposited)
        self.dry = None                   # drying parameters, see enable_drying()
        self.dt_evap = np.inf
        self.c = np.zeros((self.K, Lz, N, N))
        self.c[0] = 1.0
        self.t = 0.0
        self.dt = 1e-5
        self.dt_max = dt_max
        self.cfl = 0.35
        self.mg_mix = 0                              # > 0: Multigrid.solve_mixed with this many results
        self.stretch = None                          # (see enable_stretch)
        self.steps = 0
        self.mg = Multigrid(N, self.dx)
        self.last_mg = (0, 0.0)
        # work arrays
        sh = (Lz, N, N)
        self.rhoL = np.zeros(sh)
        self.lnmuL = np.zeros(sh)
        self.rmu = np.zeros(sh)           # sqrt(viscosity)
        self.hR = np.zeros(sh)
        self.rhoF = np.zeros(sh)          # density smoothed for the internal flow
        self.sig_s = np.zeros((N, N))
        self.capfac = np.ones((N, N))
        self.sig_top = np.zeros((N, N))
        self.beta = np.zeros((N, N))
        self.swet = np.zeros((N, N))
        self.lnf = np.zeros((N, N))
        self.ps = np.zeros((N, N))
        self.cn = np.zeros_like(self.c)
        self.rate = np.zeros((N, N))
        self.maps = None                  # optional MaterialMaps (inksim/maps.py): fine colour
        self.tilt = None                  # optional t -> (angle, downhill direction), radians: a tilted canvas
        self.body = None                  # optional drip-paint fraction per layer, see enable_body()
        self.ln_body = 0.0
        self.tau_y = 0.0                  # optional yield stress of the drip paint, see enable_yield()
        self.yield_floor = 0.01           # unyielded paint creeps this much (regularised Bingham)
        self.yield_smooth = 0.0           # width the stress is averaged over before the yield test (m)
        self.evap = None                  # optional evaporated depth per column, see track_evaporation()
        # on the x and y faces, walls included: layer fluxes q, shares w of the pressure-driven
        # flux, total layer fluxes e, sums Q and E over the layers, mobility M, basal shear
        # stress S, yield stress factor f
        fx, fy = (N, N + 1), (N + 1, N)
        self.fx = {k: np.zeros(((Lz,) + fx) if k in "qwe" else fx) for k in "qweQEMSf"}
        self.fy = {k: np.zeros(((Lz,) + fy) if k in "qwe" else fy) for k in "qweQEMSf"}

    # -- geometry helpers --------------------------------------------------
    def grid(self):
        x = (np.arange(self.N) + 0.5) * self.dx
        return np.meshgrid(x, x)          # X[j, i], Y[j, i]

    def volume(self):
        return self.h.sum() * self.dx ** 2

    def ink_volumes(self):
        return (self.c * self.h[None, None] / self.Lz).sum(axis=(1, 2, 3)) * self.dx ** 2

    # -- drying -------------------------------------------------------------
    def enable_drying(self, rate, s_set=0.62, exponent=2.0, cap=1e5, start=0.0,
                      ramp=0.08, h_dry_min=3e-6):
        """Evaporate water at `rate` (m/s, per unit area) from time `start`.

        The solids fraction of a column is s = s_wet * z, where s_wet is that of
        the inks as deposited.  Viscosity is multiplied by
        ((s_set - s_wet) / (s_set - s))**exponent (capped), so a column stops
        flowing as s -> s_set; evaporation fades out over the last `ramp`
        (fraction of s_set) and stops in columns thinner than h_dry_min."""
        self.dry = dict(rate=rate, s_set=s_set, n=exponent, lncap=np.log(cap), start=start,
                        ramp=ramp, hmin=h_dry_min)

    def enable_body(self, factor):
        """Carry, per layer, the fraction of paint that came from drips, and make it
        `factor` times as viscous as the same inks laid as the ground (the paint on
        a palette knife is heavier than the ground's fluid ink)."""
        self.body = np.zeros((1, self.Lz, self.N, self.N))
        self.bodyn = np.zeros_like(self.body)
        self.rate_b = np.zeros((self.N, self.N))
        self.ln_body = float(np.log(factor))

    def enable_yield(self, tau_y, floor=0.01, smooth=0.0):
        """Give the drip paint a yield stress tau_y (Pa): a Bingham film.  The stress
        the flow puts on the base of a column, |tau_b| (pressure gradient x depth,
        plus any Marangoni stress), must exceed tau_y x the column's share of drip
        paint for it to flow at all; above that its fluxes are scaled by
        1 - 3/2 r + 1/2 r^3, r = tau_y_eff / |tau_b|: the depth-integrated flux of a
        Bingham film over that of a Newtonian one (e.g. Balmforth & Craster 1999), the
        part of the column above the yield surface riding along as a plug.  A dome
        stops spreading where its weight can no longer shear the paint under it.
        Regularised: below the yield stress the fluxes keep `floor` of their
        Newtonian value (the paint creeps, 1/floor times slower), which keeps the
        pressure solve well conditioned.
        `smooth` (m): the stress is averaged over this width (Gaussian) before the
        test.  The film model knows nothing of stresses varying within less than about
        the film's thickness; tested cell by cell they flip between flowing and still
        paint every few cells, in rings (round 10).  Needs enable_body()."""
        if self.body is None:
            raise ValueError("enable_yield needs the drip-paint tracer (enable_body)")
        self.tau_y = float(tau_y)
        self.yield_floor = float(floor)
        self.yield_smooth = float(smooth)

    def enable_quick(self):
        """The same pressure solver, leaner: see quick.py (with mg_mix > 0)."""
        from .quick import QuickMultigrid
        self.mg = QuickMultigrid(self.N, self.dx)

    def enable_stretch(self, c, h0=0.1e-3):
        """Make the drip paint resist being stretched as it glides on the wet ink.
        Lubrication theory leaves this out: a slab of paint h thick (viscosity mu) on a
        film of runny ink (d, mu_i) slides as if only the ink held it back, mu_i / d per
        unit speed.  But to spread, the slab must be pulled longer and thinner, which
        takes a further 4 mu h k^2 for motion that varies over a length 1/k: for features
        that are not much wider than thick, c mu / h with c = 4 (h k)^2 of a few.  For
        paint 1000 times thicker than the ink that is ~100 times the ink's own drag.
        With c = 3, ridges spread as by the full equation (mu_i / d) u - (4 mu h u')'
        = -h p' to within 14% from 0.2 s on (25% for a 0.5 mm thread); without it such
        a thread is 3 times too wide 0.05 s after it lands (spread_test.py).  Smears of
        paint thinner than about h0 hardly feel it.  Needs enable_body()."""
        if self.body is None:
            raise ValueError("enable_stretch needs the drip-paint tracer (enable_body)")
        self.stretch = (float(c), float(h0))

    def _yield_factors(self):
        """Bingham flux factors on the faces (see enable_yield), from the basal stress of
        the current state."""
        Sx, Sy = self.fx["S"], self.fy["S"]
        if self.yield_smooth > 0:
            w = self.yield_smooth / self.dx
            Sx[:, 1:-1] = gauss2(np.ascontiguousarray(Sx[:, 1:-1]), w)
            Sy[1:-1] = gauss2(Sy[1:-1], w)
        yield_factors(Sx, Sy, self.body[0], self.tau_y, self.yield_floor, self.fx["f"], self.fy["f"])

    def track_evaporation(self):
        """Keep the depth evaporated from each column so far (a surface skin forms
        after about the same exposure whatever the depth below)."""
        self.evap = np.zeros((self.N, self.N))

    def solids(self):
        """Current solids volume fraction per column."""
        return self.swet * self.z

    def set_fraction(self):
        """0 (as deposited) .. 1 (set) per column, from the viscosity factor."""
        if self.dry is None:
            return np.zeros_like(self.h)
        return np.clip(self.lnf / self.dry["lncap"], 0.0, 1.0)

    def _viscosity_factor(self):
        d = self.dry
        setting_factor(self.swet, self.z, d["s_set"], d["n"], d["lncap"], self.lnf)

    # -- fluxes -------------------------------------------------------------
    def _filter_density(self):
        if self.rt_filter <= 0:
            self.rhoF = self.rhoL
            return
        sig_cells = max(1.0, self.rt_filter * np.median(self.h) / self.dx)
        w = max(3, int(round(sig_cells * np.sqrt(6.0))) | 1)    # 2 box passes ~ Gaussian(sig)
        box2(self.rhoL, w, self.rhoF)
        hydrostatic(self.h, self.rhoF, self.hR)

    def _column_props(self):
        body = self.rhoL if self.body is None else self.body[0]      # (not read when ln_body = 0)
        column_props(self.h, self.c, self.rho_k, self.lnmu_k, self.sig_k, self.sol_k, self.g,
                     self.A_dis, self.rhoL, self.lnmuL, self.rmu, self.hR, self.sig_top, self.beta,
                     self.swet, body, self.ln_body if self.body is not None else 0.0)
        if self.stretch is not None:
            stretch_drag(self.h, self.body[0], self.lnmuL, self.rmu, *self.stretch)

    def refresh(self):
        """Recompute the per-column properties (density, viscosity, solids, how far
        each column has set) from h, c and z, e.g. after loading a saved state; a
        step does this itself."""
        self._column_props()
        if self.dry is not None:
            self._viscosity_factor()

    # -- one time step -----------------------------------------------------
    def step(self, dt=None):
        dx = self.dx
        dt = self.dt if dt is None else dt
        pull = (0.0, 0.0)
        if self.tilt is not None:         # gravity's share along the canvas, and what is left across it
            a, b = self.tilt(self.t + 0.5 * dt)
            pull = (self.g0 * np.sin(a) * np.cos(b), self.g0 * np.sin(a) * np.sin(b))
            self.g = self.g0 * np.cos(a)
        self._column_props()
        if self.dry is not None:
            self._viscosity_factor()
            thicken(self.lnmuL, self.rmu, self.lnf)
        self._filter_density()
        self.sig_s[:] = self.sig_top
        for _ in range(self.sigma_smooth_passes):
            binomial(self.sig_s.copy(), self.sig_s)
        surface_pressure(self.h, self.sig_s, self.A_dis, dx, self.ps)
        marangoni_cap(self.sig_s, self.h, self.rmu[-1], self.Ucap, dx, self.capfac)

        X, Y = self.fx, self.fy
        face_fluxes(self.h, self.ps, self.sig_s, self.capfac, self.hR, self.rhoF, self.rmu, dx, self.g, *pull,
                    X["q"], Y["q"], X["w"], Y["w"], X["M"], Y["M"], X["Q"], Y["Q"], X["S"], Y["S"])
        plastic = self.tau_y > 0
        if plastic:                       # the drip paint flows only where it is pushed hard enough
            self._yield_factors()
            for F in (X, Y):
                F["M"] *= F["f"]
                F["Q"] *= F["f"]
        Mx, My, Qx, Qy = X["M"], Y["M"], X["Q"], Y["Q"]
        divQ = (Qx[:, 1:] - Qx[:, :-1] + Qy[1:, :] - Qy[:-1, :]) / dx

        while True:
            self.mg.setup(Mx, My, self.sig_s, self.beta, dt)
            # h is updated from the fluxes of p below, so the multigrid residual r1 IS
            # an error in h.  A grid-scale bump dh makes f1 ~ lam * dh, with
            # lam = dt * M * sigma * 64 / dx^4 (up to ~1e9 for thick, runny ink at
            # large dt), so a residual of tol * |f1| feeds tol * lam * dh back each
            # step: keep tol * lam well below 1 or a checkerboard ripple grows.
            lam = dt * max(Mx.max(), My.max()) * float(self.sig_s.max()) * 64.0 / dx ** 4
            tol = min(1e-6, max(0.02 / max(lam, 1e-30), 1e-13))
            if self.mg_mix:
                d, p, ncyc, res = self.mg.solve_mixed(-dt * divQ, tol, 40, self.mg_mix)
            else:
                d, p, ncyc, res = self.mg.solve(-dt * divQ, tol=tol, maxcyc=40)
            self.last_mg = (ncyc, res)
            qxe, qye, Ex, Ey = X["e"], Y["e"], X["E"], Y["E"]
            total_fluxes(X["q"], Y["q"], X["w"], Y["w"], Mx, My, p, dx, X["f"], Y["f"], plastic, qxe, qye, Ex, Ey)
            hn = self.h - dt * (Ex[:, 1:] - Ex[:, :-1] + Ey[1:, :] - Ey[:-1, :]) / dx
            if hn.min() < self.h_floor:
                if dt > 1e-7:
                    dt *= 0.5
                    continue
                hn = np.maximum(hn, self.h_floor)
            transport(self.c, self.h, hn, qxe, qye, dt, dx, self.cn, self.rate)
            cfl_used = self.rate.max() * dt
            if cfl_used > 0.9 and dt > 1e-7:
                dt *= 0.5
                continue
            break

        if self.maps is not None:         # origin coordinates ride the same fluxes as the colour
            self.maps.transport(self.h, hn, qxe, qye, dt, dx)
        if self.body is not None:         # so does the drip paint
            transport(self.body, self.h, hn, qxe, qye, dt, dx, self.bodyn, self.rate_b)
            np.clip(self.bodyn, 0.0, 1.0, out=self.bodyn)
            self.body, self.bodyn = self.bodyn, self.body
        renormalise(self.cn)
        self.c, self.cn = self.cn, self.c
        dt_evap = np.inf
        if self.dry is not None:
            y = self.dry
            zn = np.empty_like(self.z)
            transport_scalar(self.z, self.h, hn, Ex, Ey, dt, dx, zn)
            np.maximum(zn, 1.0, out=zn)
            if self.t >= y["start"]:
                keep = self.evap is not None
                dt_evap = 0.05 * evaporate(self.h, self.z, self.swet, hn, zn, self.evap if keep else zn, keep, dt,
                                           y["rate"], y["s_set"], y["ramp"], y["hmin"])
            self.z = zn
        self.h = hn
        self.t += dt
        self.steps += 1
        rmax = max(self.rate.max(), 1e-12)
        self.dt_evap = dt_evap
        self.dt = min(self.cfl / rmax, 1.25 * dt, self.dt_max, dt_evap)
        return dt

    def advance_to(self, t_end, callback=None):
        while self.t < t_end - 1e-12:
            dt_want = self.dt
            dt = min(dt_want, t_end - self.t)
            taken = self.step(dt)
            if dt < dt_want and taken == dt:
                # the step was only shortened to land on t_end: do not let that
                # short step throttle the next one (stability limit still applies)
                rmax = max(self.rate.max(), 1e-12)
                self.dt = max(self.dt, min(dt_want, self.cfl / rmax, self.dt_max, self.dt_evap))
            if callback is not None:
                callback(self)
