#!/usr/bin/env python
"""
How fast does thick paint spread on wet ink?  Checks the drag that stands in for the
paint's resistance to being stretched ([drips] stretch_drag, round 12) against the
equation it replaces, in one dimension (about 10 s):

    python spread_test.py

A long ridge of paint, h thick (viscosity mu), lies on a film of runny ink (d, mu_i).
Its weight and surface tension pull it flat, p = rho g h - gamma h''.  How fast it can
slide, u, follows from

  exact   (mu_i / d) u - (4 mu h u')' = - h p'          the paint must be stretched to spread
  drag    (mu_i / d + c mu h^3 / (h^2 + h0^2)^2) u = - h p'     what the film solver uses
  none    (mu_i / d) u = - h p'                          lubrication alone (up to round 11)

(plus the shear inside the paint, h^2 / 3 mu, in all three).  No yield stress and no
drying, so the ridges go on spreading; in the pieces they come to rest.
"""
import numpy as np
from multiprocessing import get_context
from numba import njit

G, RHO, GAMMA = 9.81, 1050.0, 0.035        # m/s2, kg/m3, N/m
MU, MU_I, D_I = 54.0, 0.06, 0.1e-3         # Pa s (drip paint), Pa s and m (the ink under it)
H_MIN = 0.02e-3
TIMES = np.array([0.05, 0.2, 1.0, 3.0])


@njit(cache=True, fastmath=True)
def spread(rule, h, dx, times, c, h0, rho, g, gamma, mu, mui, d, hmin):
    """Width (m) of the ridge at each of `times`: that of a parabola with its variance."""
    n = h.size
    h, t, k = h.copy(), 0.0, 0
    out, u, p = np.zeros(times.size), np.zeros(n + 1), np.zeros(n)
    a, b, e, r = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1)
    z = mui / d
    while k < times.size:
        for i in range(n):
            p[i] = rho * g * h[i] - gamma * (h[max(i - 1, 0)] - 2 * h[i] + h[min(i + 1, n - 1)]) / dx ** 2
        fast, stiff = 1e-12, 0.0
        for i in range(1, n):
            hf = 0.5 * (h[i - 1] + h[i])
            s = -hf * (p[i] - p[i - 1]) / dx
            if rule == 0:                            # exact: a tridiagonal system for u
                a[i], e[i], r[i] = -4 * mu * h[i - 1] / dx ** 2, -4 * mu * h[i] / dx ** 2, s
                b[i] = z - a[i] - e[i]
                stiff = max(stiff, 16 * gamma / dx ** 4 * hf ** 3 / (3 * mu) + gamma * hf / (mu * dx ** 2))
            else:
                q = max(hf - hmin, 0.0)
                w = z + (c * mu * q ** 3 / (q * q + h0 * h0) ** 2 if rule == 1 else 0.0)
                u[i] = s / w + s * hf / (3 * mu)
                stiff = max(stiff, 16 * gamma / dx ** 4 * hf * (hf / w + hf * hf / (3 * mu)))
        if rule == 0:
            for i in range(2, n):
                m = a[i] / b[i - 1]
                b[i] -= m * e[i - 1]
                r[i] -= m * r[i - 1]
            u[n - 1] = r[n - 1] / b[n - 1]
            for i in range(n - 2, 0, -1):
                u[i] = (r[i] - e[i] * u[i + 1]) / b[i]
            for i in range(1, n):
                hf = 0.5 * (h[i - 1] + h[i])
                u[i] += -hf * (p[i] - p[i - 1]) / dx * hf / (3 * mu)
        for i in range(1, n):
            fast = max(fast, abs(u[i]))
        dt = min(0.3 * dx / fast, 0.9 / stiff, times[k] - t + 1e-12)
        left = 0.0
        for i in range(n):
            right = 0.0 if i == n - 1 else u[i + 1] * (h[i] if u[i + 1] > 0 else h[i + 1])
            r[i] = (right - left) / dx
            left = right
        for i in range(n):
            h[i] = max(h[i] - dt * r[i], 0.2 * hmin)
        t += dt
        if t >= times[k] - 1e-9:
            s = v = 0.0
            for i in range(n):
                q = max(h[i] - hmin, 0.0)
                s += q
                v += q * ((i + 0.5 - 0.5 * n) * dx) ** 2
            out[k] = 2 * np.sqrt(5 * v / s)
            k += 1
    return out


def case(job):
    (name, height, width, dx), (rule, c, h0), times = job
    n = int(8 * width / dx) // 2 * 2
    x = (np.arange(n) + 0.5 - n / 2) * dx
    h = H_MIN + np.maximum(height * (1 - (2 * x / width) ** 2), 0)
    return spread(rule, h, dx, times, c, h0, RHO, G, GAMMA, MU, MU_I, D_I, H_MIN) / width


SHAPES = [("a 0.5 mm thread", 0.47e-3, 0.625e-3, 42e-6), ("a 1 mm thread", 0.94e-3, 1.25e-3, 70e-6),
          ("a drop, 3 x 5.5 mm", 3e-3, 5.5e-3, 240e-6)]


def main():
    from inksim.materials import GLOBAL
    from inksim.solver import ThinFilmSim
    c = GLOBAL["drip_paint_stretch"].value
    h0 = ThinFilmSim.enable_stretch.__defaults__[0]
    case((SHAPES[1], (0, 0.0, 1.0), np.array([1e-4])))          # compile once, before the workers
    jobs = [(s, r, t) for s in SHAPES for r, t in (((0, 0.0, 1.0), TIMES), ((1, c, h0), TIMES),
                                                   ((2, 0.0, 1.0), TIMES[:1]))]
    with get_context("spawn").Pool(3) as pool:
        w = pool.map(case, jobs, 1)
    print(f"how many times wider than laid, after {', '.join(f'{t:g}' for t in TIMES)} s "
          f"(c = {c:g}, h0 = {1e3 * h0:g} mm)")
    worst = 0.0
    for k, s in enumerate(SHAPES):
        exact, drag, none = w[3 * k:3 * k + 3]
        worst = max(worst, float(np.abs(drag[1:] / exact[1:] - 1).max()))
        print(f"  {s[0]}\n    exact " + "  ".join(f"{v:.2f}" for v in exact)
              + "\n    drag  " + "  ".join(f"{v:.2f}" for v in drag) + f"\n    none  {none[0]:.2f}  ...")
    print(f"the drag's widths are within {100 * worst:.0f}% of the exact ones from {TIMES[1]:g} s on")


if __name__ == "__main__":
    main()
