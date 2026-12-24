"""
lookup.py: values between grid points, sooner.

`map_coordinates` is scipy's for every case but two, which take most of the time of a
drawing with material maps: a 2-D grid read linearly (edges held, or zero outside), and a
2-D grid of cubic-spline coefficients that repeats (the knife strokes of a ground).  Those
are compiled here, with the operations in scipy's own order, so the numbers are the same
to the last bit.
"""
from math import floor

import numpy as np
from numba import njit
from scipy import ndimage


@njit(cache=True, nogil=True, error_model="numpy")
def _linear(a, cj, ci, hold, out):
    nj, ni = a.shape
    A = a.ravel()
    for n in range(out.size):
        y, x = cj[n], ci[n]
        if not hold and not (0.0 <= y <= nj - 1 and 0.0 <= x <= ni - 1):
            out[n] = 0.0
            continue
        fy, fx = floor(y), floor(x)
        v0, w0 = 1.0 - (y - fy), 1.0 - (x - fx)
        v1, w1 = 1.0 - v0, 1.0 - w0
        j, i = int(fy), int(fx)
        r0 = min(max(j, 0), nj - 1) * ni                 # beyond the edge: the edge's value
        r1 = min(max(j + 1, 0), nj - 1) * ni
        i0 = min(max(i, 0), ni - 1)
        i1 = min(max(i + 1, 0), ni - 1)
        t = A[np.uint64(r0 + i0)] * v0 * w0
        t += A[np.uint64(r0 + i1)] * v0 * w1
        t += A[np.uint64(r1 + i0)] * v1 * w0
        t += A[np.uint64(r1 + i1)] * v1 * w1
        out[n] = t


@njit(cache=True, nogil=True, error_model="numpy")
def _linear3(a, b, c, cj, ci, hold, oa, ob, oc):
    """_linear in three grids at the same points."""
    nj, ni = a.shape
    A, B, C = a.ravel(), b.ravel(), c.ravel()
    for n in range(oa.size):
        y, x = cj[n], ci[n]
        if not hold and not (0.0 <= y <= nj - 1 and 0.0 <= x <= ni - 1):
            oa[n] = ob[n] = oc[n] = 0.0
            continue
        fy, fx = floor(y), floor(x)
        v0, w0 = 1.0 - (y - fy), 1.0 - (x - fx)
        v1, w1 = 1.0 - v0, 1.0 - w0
        j, i = int(fy), int(fx)
        r0 = min(max(j, 0), nj - 1) * ni
        r1 = min(max(j + 1, 0), nj - 1) * ni
        i0 = min(max(i, 0), ni - 1)
        i1 = min(max(i + 1, 0), ni - 1)
        p, q, r, u = np.uint64(r0 + i0), np.uint64(r0 + i1), np.uint64(r1 + i0), np.uint64(r1 + i1)
        t = A[p] * v0 * w0
        t += A[q] * v0 * w1
        t += A[r] * v1 * w0
        t += A[u] * v1 * w1
        oa[n] = t
        t = B[p] * v0 * w0
        t += B[q] * v0 * w1
        t += B[r] * v1 * w0
        t += B[u] * v1 * w1
        ob[n] = t
        t = C[p] * v0 * w0
        t += C[q] * v0 * w1
        t += C[r] * v1 * w0
        t += C[u] * v1 * w1
        oc[n] = t


def linear3(a, b, c, coords, mode):
    """map_coordinates(..., order=1, mode=mode) in three like grids at the same (finite) points, 1-D."""
    y, x = np.ascontiguousarray(coords[0], float), np.ascontiguousarray(coords[1], float)
    if mode in ("nearest", "constant") and a.ndim == 2 and a.dtype in (np.float64, np.float32) and min(a.shape) > 3:
        g = [np.ascontiguousarray(v) for v in (a, b, c)]
        o = [np.empty(y.size, a.dtype) for _ in g]
        _linear3(*g, y, x, mode == "nearest", *o)
        return o
    return [map_coordinates(v, (y, x), order=1, mode=mode) for v in (a, b, c)]


@njit(cache=True, nogil=True, error_model="numpy", inline="always")
def _wrap(x, n):
    if x < 0.0:
        x += n * (int((-1.0 - x) / n) + 1)
    elif x > n - 1:
        x -= n * int(x / n)
    return x


@njit(cache=True, nogil=True, error_model="numpy", inline="always")
def _row(A, p, i0, i1, i2, i3, v, w0, w1, w2, w3, t):
    t += A[np.uint64(p + i0)] * v * w0
    t += A[np.uint64(p + i1)] * v * w1
    t += A[np.uint64(p + i2)] * v * w2
    t += A[np.uint64(p + i3)] * v * w3
    return t


@njit(cache=True, nogil=True, error_model="numpy")
def _cubic(a, cj, ci, out):
    nj, ni = a.shape
    A = a.ravel()
    for n in range(out.size):
        y, x = _wrap(cj[n], nj), _wrap(ci[n], ni)
        fy, fx = floor(y), floor(x)
        t, s = y - fy, 1.0 - (y - fy)
        v1 = (t * t * (t - 2.0) * 3.0 + 4.0) / 6.0
        v2 = (s * s * (s - 2.0) * 3.0 + 4.0) / 6.0
        v0 = s * s * s / 6.0
        v3 = 1.0 - v0 - v1 - v2
        t, s = x - fx, 1.0 - (x - fx)
        w1 = (t * t * (t - 2.0) * 3.0 + 4.0) / 6.0
        w2 = (s * s * (s - 2.0) * 3.0 + 4.0) / 6.0
        w0 = s * s * s / 6.0
        w3 = 1.0 - w0 - w1 - w2
        j1, i1 = int(fy), int(fx)
        j1 = j1 if j1 < nj else j1 - nj                   # (a hair below zero wraps to n itself)
        i1 = i1 if i1 < ni else i1 - ni
        j0 = j1 - 1 if j1 > 0 else nj - 1
        i0 = i1 - 1 if i1 > 0 else ni - 1
        j2 = j1 + 1 if j1 + 1 < nj else j1 + 1 - nj
        i2 = i1 + 1 if i1 + 1 < ni else i1 + 1 - ni
        j3 = j1 + 2 if j1 + 2 < nj else j1 + 2 - nj
        i3 = i1 + 2 if i1 + 2 < ni else i1 + 2 - ni
        t = _row(A, j0 * ni, i0, i1, i2, i3, v0, w0, w1, w2, w3, 0.0)
        t = _row(A, j1 * ni, i0, i1, i2, i3, v1, w0, w1, w2, w3, t)
        t = _row(A, j2 * ni, i0, i1, i2, i3, v2, w0, w1, w2, w3, t)
        out[n] = _row(A, j3 * ni, i0, i1, i2, i3, v3, w0, w1, w2, w3, t)


@njit(cache=True, nogil=True, error_model="numpy")
def _add_at(comp, at, w, v):
    for k in range(v.shape[0]):
        for n in range(at.size):
            comp[k, np.uint64(at[n])] += w[n] * v[k, n]


def add_flat(comp, at, w, v):
    """comp[:, at] += w * v, for the indices `at` (each once)."""
    if comp.flags.c_contiguous and v.shape[0] == comp.shape[0] and v.dtype == np.float64 == comp.dtype:
        _add_at(comp, at, np.ascontiguousarray(w), np.ascontiguousarray(v))
    else:
        comp[:, at] += w * v


@njit(cache=True, nogil=True, error_model="numpy")
def keep_heaviest(at, w, best, label, lab, X, Y, Z, x, y, z):
    """Where w is more than the best so far: the label and the origin of this body (z held to 0..1)."""
    for n in range(at.size):
        k = np.uint64(at[n])
        if w[n] > best[k]:
            best[k] = w[n]
            lab[k] = label
            X[k], Y[k], Z[k] = x[n], y[n], min(max(z[n], 0.0), 1.0)


def add_at(comp, sel, w, v):
    """comp[:, sel] += w * v, for a mask `sel` over all but comp's first axis."""
    if comp.flags.c_contiguous and v.shape[0] == comp.shape[0] and v.dtype == np.float64 == comp.dtype:
        _add_at(comp.reshape(comp.shape[0], -1), np.flatnonzero(sel), np.ascontiguousarray(w), np.ascontiguousarray(v))
    else:
        comp[:, sel] += w * v


@njit(cache=True, nogil=True, error_model="numpy")
def _add_ramp(c, ramp, wt, k0, f):
    R = ramp.size
    for n in range(k0.size):
        r = k0[n]
        c[ramp[r], n] += wt[n] * (1.0 - f[n])
        if r + 1 < R:
            c[ramp[r + 1], n] += wt[n] * f[n]


def add_ramp(c, ramp, wt, k0, f):
    """For every entry r of the ramp (rows of c): c[ramp[r]] += wt * ((k0 == r) * (1 - f) + (k0 + 1 == r) * f)."""
    if c.flags.c_contiguous and c.dtype == np.float64 and c.shape[1:] == k0.shape:
        flat = lambda a, t: np.ascontiguousarray(np.broadcast_to(np.asarray(a, t), k0.shape)).ravel()
        _add_ramp(c.reshape(c.shape[0], -1), np.asarray(ramp, np.int64), flat(wt, float), flat(k0, np.int64), flat(f, float))
        return
    for r, k in enumerate(ramp):
        c[k] += wt * ((k0 == r) * (1.0 - f) + (k0 + 1 == r) * f)


def map_coordinates(a, coords, output=None, order=3, mode="constant", cval=0.0, prefilter=True):
    """scipy.ndimage.map_coordinates."""
    a = np.asarray(a)
    fast = a.ndim == 2 and output is None and a.dtype in (np.float64, np.float32) and min(a.shape) > 3
    if fast and ((order == 1 and (mode == "nearest" or (mode == "constant" and cval == 0.0)))
                 or (order == 3 and mode == "grid-wrap" and not prefilter)):
        cj, ci = np.asarray(coords[0], float), np.asarray(coords[1], float)
        if cj.shape == ci.shape and np.isfinite(cj).all() and np.isfinite(ci).all():
            out = np.empty(cj.size, a.dtype)
            a = np.ascontiguousarray(a)
            y, x = np.ascontiguousarray(cj).ravel(), np.ascontiguousarray(ci).ravel()
            if order == 1:
                _linear(a, y, x, mode == "nearest", out)
            else:
                _cubic(a, y, x, out)
            return out.reshape(cj.shape)
    return ndimage.map_coordinates(a, coords, output=output, order=order, mode=mode, cval=cval, prefilter=prefilter)


@njit(cache=True, nogil=True, error_model="numpy")
def _blur(v, w):
    n, m, r, B = v.shape[0], v.shape[1], w.size - 1, 512
    a, acc, x = v.copy(), np.empty(max(m, B)), np.empty(m + 2 * r)
    for b in range(0, m, B):                         # down the columns, 512 at a time
        e = min(b + B, m)
        for i in range(n):
            row, out = a[i, b:e], v[i, b:e]
            for l in range(e - b):
                acc[l] = row[l] * w[0]
            for j in range(r, 0, -1):
                up, down, f = a[max(i - j, 0), b:e], a[min(i + j, n - 1), b:e], w[j]
                for l in range(e - b):
                    acc[l] += (np.float64(up[l]) + np.float64(down[l])) * f
            for l in range(e - b):
                out[l] = acc[l]
    for i in range(n):                               # along the rows
        row = v[i]
        x[:r], x[r + m:] = row[0], row[m - 1]
        for l in range(m):
            x[r + l] = row[l]
        for b in range(0, m, B):
            e = min(b + B, m)
            mid = x[r + b:r + e]
            for l in range(e - b):
                acc[l] = mid[l] * w[0]
            for j in range(r, 0, -1):
                left, right, f = x[r + b - j:r + e - j], x[r + b + j:r + e + j], w[j]
                for l in range(e - b):
                    acc[l] += (left[l] + right[l]) * f
            out = row[b:e]
            for l in range(e - b):
                out[l] = acc[l]


def blur(v, s, truncate=3.0):
    """gaussian_filter(v, s, mode="nearest", truncate=truncate, output=v) for a 2-D float32 array."""
    if v.ndim != 2 or v.dtype != np.float32 or not v.flags.c_contiguous or s <= 1e-15:
        return ndimage.gaussian_filter(v, s, mode="nearest", truncate=truncate, output=v)
    x = np.arange(int(truncate * float(s) + 0.5) + 1)
    w = np.exp(-0.5 / (s * s) * x ** 2)
    _blur(v, w / np.concatenate([w[:0:-1], w]).sum())
