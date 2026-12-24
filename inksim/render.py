"""
Macro-photo renderer for the layered thin-film ink state.

Per pixel (camera looking straight down, near-orthographic macro view):

  body colour  spectral Kubelka-Munk through the ink column: each sigma layer
               has its own pigment mix (K, S mixed linearly by volume fraction,
               Duncan's rule) and thickness h/Lz; layers are combined with the
               K-M adding formula over the substrate, then the Saunderson
               correction accounts for the air/ink interface.
  lensing      the body colour is looked up along the refracted view ray, so
               domes magnify / shift what is beneath them.
  specular     Fresnel reflection of a studio environment: a rectangular
               softbox, a dim overhead diffuser ring and the dark lens/camera
               directly above (flat wet areas therefore look dark-glossy).
  substrate    white card, paper (warm, fibre texture and relief) or brushed
               metal (dark diffuse part plus a specular part seen through the
               ink: light refracts in, reflects off the brushed metal, is
               filtered by the ink on the way down and up, and refracts out).
  mica         pearlescent inks carry flakes: tiny tilted mirrors inside the
               ink (one random tilt per flake, ~30 um across) that reflect the
               studio with an interference colour, so they sparkle.
  opacity      an artistic dial adding a TiO2-like opacifier to the pigmented
               inks (scattering up, absorption up so colours stay saturated).
  drying       pigment per unit area is h * z (z = concentration factor from
               the solver), so dried films keep their colour while thinning.
  camera       depth of field from surface height (macro f-number), gentle
               vignette, filmic tone curve, sRGB encoding.  Large images are
               rendered in tiles with margins, so print sizes fit in memory.

All optical constants live in materials.py (most are assumptions).
"""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numba
import numpy as np
from scipy.ndimage import gaussian_filter, spline_filter
from scipy.spatial import cKDTree

from .lookup import map_coordinates
from .materials import WAVELENGTHS, GLOBAL
from .maps import fine_composition

_WORK = None          # what the helpers of in_parallel do; they are copies of this process, so they have it too


def _do(i):
    return _WORK(i)


def in_parallel(work, items, jobs):
    """work(i) for every i in items, in order, shared among `jobs` copies of this process (they
    share its memory).  Needs a threading layer of numba's that survives a fork: set
    NUMBA_THREADING_LAYER=forksafe before anything has run in parallel (render_stills.py does).
    Where a process can't be copied like that (Windows), one item after the other."""
    global _WORK
    if "fork" not in multiprocessing.get_all_start_methods():
        yield from map(work, items)
        return
    _WORK = work
    try:
        with ProcessPoolExecutor(jobs, multiprocessing.get_context("fork"),
                                 initializer=numba.set_num_threads, initargs=(1,)) as pool:
            yield from pool.map(_do, items)
    finally:
        _WORK = None

# ----------------------------------------------------------------------------
# colour science
# ----------------------------------------------------------------------------
_D65 = np.array([82.75, 93.43, 104.86, 117.81, 115.92, 109.35, 104.79, 104.41,
                 100.00, 95.79, 90.01, 87.70, 83.70, 80.21, 78.28, 71.61])


def _g(lam, mu, s1, s2):
    s = np.where(lam < mu, s1, s2)
    return np.exp(-0.5 * ((lam - mu) / s) ** 2)


def cie_cmf(lam):
    """CIE 1931 2-degree colour matching functions, multi-lobe fit of
    Wyman, Sloan & Shirley (JCGT 2013)."""
    x = 1.056 * _g(lam, 599.8, 37.9, 31.0) + 0.362 * _g(lam, 442.0, 16.0, 26.7) \
        - 0.065 * _g(lam, 501.1, 20.4, 26.2)
    y = 0.821 * _g(lam, 568.8, 46.9, 40.5) + 0.286 * _g(lam, 530.9, 16.3, 31.1)
    z = 1.217 * _g(lam, 437.0, 11.8, 36.0) + 0.681 * _g(lam, 459.0, 26.0, 13.8)
    return np.stack([x, y, z], axis=1)


_M_XYZ2RGB = np.array([[3.2406, -1.5372, -0.4986],
                       [-0.9689, 1.8758, 0.0415],
                       [0.0557, -0.2040, 1.0570]])


def spectral_to_rgb_matrix():
    """(n_lambda, 3) matrix taking a reflectance spectrum to linear sRGB under D65,
    white-balanced so that a perfect white reflector maps to (1, 1, 1)."""
    cmf = cie_cmf(WAVELENGTHS)                      # (nl, 3)
    w = _D65[:, None] * cmf                         # illuminant-weighted
    M = w @ _M_XYZ2RGB.T                            # (nl, 3): R(lam) -> RGB
    white = M.sum(0)
    return M / white[None, :]


_SPEC2RGB = spectral_to_rgb_matrix()


def aces_filmic(x):
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def gamut_map(rgb):
    """Bring out-of-gamut (negative) linear sRGB back in by desaturating toward
    luminance, which keeps the hue (saturated phthalo blue is outside sRGB)."""
    Y = (rgb @ np.array([0.2126, 0.7152, 0.0722]))[..., None]
    Y = np.maximum(Y, 0.0)
    mn = rgb.min(axis=-1, keepdims=True)
    t = np.where(mn < 0.0, Y / np.maximum(Y - mn, 1e-9), 1.0)
    return Y + t * (rgb - Y)


def tonemap(rgb, exposure=1.0, black_point=0.0):
    """Light to display values.  black_point: how much light (white = 1) shows as black."""
    x = aces_filmic(1.6 * exposure * gamut_map(rgb))
    return srgb_encode((x - black_point) / (1.0 - black_point) if black_point > 0 else x)


def srgb_encode(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


# ----------------------------------------------------------------------------
# Kubelka-Munk
# ----------------------------------------------------------------------------


def km_layer(K, S, d):
    """Reflectance R and transmittance T of a K-M layer of thickness d."""
    S = np.maximum(S, 1e-3)
    K = np.maximum(K, 1e-6)
    a = 1.0 + K / S
    b = np.sqrt(a * a - 1.0)
    x = b * S * d
    em = -np.expm1(-2.0 * x)            # 1 - exp(-2x), accurate for small x
    ep = 2.0 - em                       # 1 + exp(-2x)
    den = a * em + b * ep
    R = em / den
    T = 2.0 * b * np.exp(-x) / den
    return R, T


def ink_optics(K, S, opacity):
    """Absorption and scattering an ink is drawn with, after the opacity dial.

    The opaque version of an ink scatters strongly, and its absorption is chosen so
    that a thick layer has the colour the transparent ink shows at d0 over white;
    the dial blends K and S between the two versions."""
    S_op = GLOBAL["opacifier_scattering"].value
    d0 = GLOBAL["opaque_reference_thickness"].value
    Rt = np.clip(np.exp(-2.0 * K * d0), 0.03, 0.95)
    K_op = S_op * (1.0 - Rt) ** 2 / (2.0 * Rt)
    return (1.0 - opacity) * K + opacity * K_op, (1.0 - opacity) * S + opacity * np.maximum(S, S_op)


def swatch_rgb(K, S, d, Rg=None, exposure=1.0, studio=None):
    """sRGB (0-1) of a flat, even layer of one ink, d metres thick (pigment
    equivalent), as MacroRenderer draws it: K and S after ink_optics, over white
    card unless Rg (reflectance spectrum) is given.  Works on stacks of spectra
    (..., n_lambda), for fitting colours."""
    Rg = GLOBAL["substrate_reflectance"].value if Rg is None else Rg
    n = GLOBAL["ink_refractive_index"].value
    r_i = GLOBAL["internal_diffuse_reflectance"].value
    r_e = ((n - 1) / (n + 1)) ** 2
    Rl, Tl = km_layer(K, S + 50.0, d)                          # + binder haze, as body_rgb
    R = Rl + Tl * Tl * Rg / (1.0 - Rl * Rg)
    Rs = (1 - r_e) * (1 - r_i) * R / (1 - r_i * R)
    studio = Studio() if studio is None else studio
    up = float(studio.radiance(np.array([0.0, 0.0, 1.0])))
    return tonemap((Rs @ _SPEC2RGB) * (1 - r_e) + r_e * up, exposure)


# ----------------------------------------------------------------------------
# environment (studio lighting) for specular reflections
# ----------------------------------------------------------------------------


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


class Studio:
    def __init__(self, key_polar_deg=38.0, key_azimuth_deg=225.0, key_half_w_deg=20.0,
                 key_half_h_deg=13.0, key_radiance=9.0, ring_radiance=1.3,
                 ring_inner_deg=6.0, ring_outer_deg=24.0, ambient=0.035, lens_deg=5.0,
                 key_soft=0.15):
        self.kp = np.deg2rad(key_polar_deg)
        self.ka = np.deg2rad(key_azimuth_deg)
        self.hw = np.deg2rad(key_half_w_deg)
        self.hh = np.deg2rad(key_half_h_deg)
        self.Lk = key_radiance
        self.Lr = ring_radiance
        self.ri = np.deg2rad(ring_inner_deg)
        self.ro = np.deg2rad(ring_outer_deg)
        self.amb = ambient
        self.lens = np.deg2rad(lens_deg)
        self.soft = key_soft          # share of the softbox's half-width that fades (0.15: crisp)
        c = np.array([np.sin(self.kp) * np.cos(self.ka), np.sin(self.kp) * np.sin(self.ka),
                      np.cos(self.kp)])
        self.kdir = c
        up = np.array([0.0, 0.0, 1.0])
        e1 = np.cross(up, c)
        self.e1 = e1 / np.linalg.norm(e1)
        self.e2 = np.cross(c, self.e1)

    def radiance(self, r):
        """r: (..., 3) unit directions (z up). Returns scalar radiance."""
        polar = np.arccos(np.clip(r[..., 2], -1, 1))
        L = np.full(polar.shape, self.amb)
        # overhead diffuser ring around the lens, a little brighter on the key side
        az = np.arctan2(r[..., 1], r[..., 0])
        ring = _smoothstep(self.ri - 0.03, self.ri + 0.03, polar) * \
            (1 - _smoothstep(self.ro - 0.05, self.ro + 0.05, polar))
        L += self.Lr * ring * (0.75 + 0.25 * np.cos(az - self.ka))
        # dark lens / camera directly overhead
        L *= np.where(polar < self.lens, 0.3, 1.0)
        # rectangular softbox
        cosang = r @ self.kdir
        u = np.arctan2(r @ self.e1, np.maximum(cosang, 1e-6))
        v = np.arctan2(r @ self.e2, np.maximum(cosang, 1e-6))
        e = 1.0 - self.soft                       # the outer part of the box that fades out
        box = (1 - _smoothstep(self.hw * e, self.hw, np.abs(u))) * \
              (1 - _smoothstep(self.hh * e, self.hh, np.abs(v))) * (cosang > 0)
        # softboxes are slightly brighter in the middle
        box *= 0.8 + 0.2 * np.cos(np.clip(u / self.hw, -1, 1) * np.pi / 2)
        L += self.Lk * box
        return L


# ----------------------------------------------------------------------------
# textures (functions of position in the output image, so tiles match)
# ----------------------------------------------------------------------------


def _filtered_noise(shape, scale_px, rng):
    """Gaussian-filtered white noise, unit std; scale in pixels."""
    w = rng.standard_normal(shape)
    ky = np.fft.fftfreq(shape[0])[:, None]
    kx = np.fft.rfftfreq(shape[1])[None, :]
    f = np.fft.irfft2(np.fft.rfft2(w) * np.exp(-2 * (np.pi * scale_px) ** 2 * (kx ** 2 + ky ** 2)),
                      s=shape)
    return (f - f.mean()) / (f.std() + 1e-12)


def paper_texture(shape, px, rng):
    """(reflectance modulation, relief) for a mixed-media paper; unit-std fields."""
    a = (0.5 * _filtered_noise(shape, 12e-6 / px, rng) + 0.8 * _filtered_noise(shape, 45e-6 / px, rng)
         + 0.5 * _filtered_noise(shape, 200e-6 / px, rng))
    r = 0.4 * _filtered_noise(shape, 20e-6 / px, rng) + 0.9 * _filtered_noise(shape, 70e-6 / px, rng)
    return a / a.std(), r / r.std()


def flake_field(shape, px, size_um, tilt_deg, rng):
    """Mica flakes as jittered-grid Voronoi cells: per pixel a flake tilt
    (2 slopes) and a uniform random number used to thin the flakes out."""
    ny, nx = shape
    sp = size_um * 1e-6 / px                      # flake spacing, pixels
    gy = np.arange(-1, ny / sp + 1)
    gx = np.arange(-1, nx / sp + 1)
    GY, GX = np.meshgrid(gy, gx, indexing="ij")
    seeds = np.stack([(GY + rng.uniform(0, 1, GY.shape)) * sp,
                      (GX + rng.uniform(0, 1, GX.shape)) * sp], -1).reshape(-1, 2)
    tree = cKDTree(seeds)
    yy, xx = np.mgrid[0:ny, 0:nx]
    _, idx = tree.query(np.stack([yy.ravel() + 0.5, xx.ravel() + 0.5], -1), workers=-1)
    n = len(seeds)
    tilt = np.tan(np.deg2rad(tilt_deg)) * rng.standard_normal((2, n))
    u = rng.uniform(0, 1, n)
    return (tilt[:, idx].reshape(2, ny, nx).astype(np.float32),
            u[idx].reshape(ny, nx).astype(np.float32))


def brushed_texture(shape, px, brush_deg, rng):
    """Brushing streaks: fine noise across the grooves, nearly constant along them."""
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    a = np.deg2rad(brush_deg)
    s = -xx * np.sin(a) + yy * np.cos(a)          # across-groove coordinate, pixels
    t = xx * np.cos(a) + yy * np.sin(a)
    out = np.zeros(shape)
    for scale_um, amp in ((3.0, 0.5), (9.0, 0.8), (30.0, 0.5)):
        n = 1 << 15
        length = (np.abs(s).max() + 2) * 2
        w = rng.standard_normal(n)
        k = np.fft.rfftfreq(n, d=length / n)
        sc = scale_um * 1e-6 / px
        v = np.fft.irfft(np.fft.rfft(w) * np.exp(-2 * (np.pi * sc * k) ** 2), n)
        v = (v - v.mean()) / (v.std() + 1e-12)
        u = (s + length / 2) / length * n
        i0 = np.floor(u).astype(int) % n
        f = u - np.floor(u)
        out += amp * ((1 - f) * v[i0] + f * v[(i0 + 1) % n])
    # slow mottling along the grooves
    out += 0.3 * _filtered_noise(shape, 300e-6 / px, rng) * (1 + 0.0 * t)
    return out / out.std()


# ----------------------------------------------------------------------------
# renderer
# ----------------------------------------------------------------------------


def _refract(I, N, eta):
    """Refract unit directions I at normals N (N facing the incident side).
    Returns (T, ok); ok is False for total internal reflection."""
    cosi = -(I * N).sum(-1)
    k = 1.0 - eta * eta * (1.0 - cosi * cosi)
    ok = k > 0
    T = eta * I + (eta * cosi - np.sqrt(np.maximum(k, 0.0)))[..., None] * N
    return T, ok


def _stack_bead(cu, hopt, hb, comp, sel, top=2):
    """Put a layer of ink (fractions comp, pigment-equivalent thickness hb) on top of
    the film's column where sel.  The column keeps Lz layers (0 lies on the substrate):
    the bead takes the top ones, `top` of them, and the film is re-cut into the rest, so
    the bead covers what is under it even where it is thin.  Returns the fractions, the
    column's thickness and each layer's share of it."""
    K, Lz = cu.shape[:2]
    H = hopt + hb
    f = (hopt / np.maximum(H, 1e-12))[sel]          # the film's share of the new column
    cf, n = cu[:, :, sel], Lz - top
    new = np.empty((K, Lz, f.size))
    new[:, n:] = comp[:, None, sel]
    for l in range(n):                               # the film's Lz equal layers, in n
        w = np.clip(np.minimum((l + 1) / n, np.arange(1, Lz + 1) / Lz) - np.maximum(l / n, np.arange(Lz) / Lz), 0.0, None)
        new[:, l] = np.tensordot(w * n, cf, axes=(0, 1))
    out = cu.copy()
    out[:, :, sel] = new
    share = np.full((Lz,) + hopt.shape, 1.0 / Lz)
    share[:n, sel] = f / n
    share[n:, sel] = (1.0 - f) / top
    return out, np.where(sel, H, hopt), share


def bead_light(theta, studio, slope=(0.0, 0.0), n=1.34, opaque=False, extent=2.8, grid=224, dirs=(7, 5)):
    """How a bead redistributes the key light on the paint it sits on: the light that
    reaches the paint, relative to the same spot without the bead, on a grid x grid map
    of the plan from -extent to extent bead radii (row = y, column = x).

    The bead is a spherical cap of contact angle theta (rad) and radius 1 on a plane of
    the given slope (dh/dx, dh/dy).  Parallel rays from dirs directions across the
    softbox are refracted into it, followed down to the plane, or out again through its
    far side, and counted where they land.  A clear bead gathers the light into a bright
    crescent on the side away from the lamp; its shadow lies beyond.  An opaque one
    (ink) only casts the shadow, and the map is 1 under it.  Light reflected inside the
    bead is not followed."""
    cell = 2.0 * extent / grid
    R = 1.0 / np.sin(theta)
    d = R * np.cos(theta)                                # the sphere's centre is d below the plane
    Nz = 1.0 / np.sqrt(1.0 + slope[0] ** 2 + slope[1] ** 2)
    N = np.array([-slope[0], -slope[1], 1.0]) * Nz
    vx = np.array([[0.0, 0.0, -N[0]], [0.0, 0.0, -N[1]], [N[0], N[1], 0.0]])
    rot = np.eye(3) + vx + vx @ vx / (1.0 + N[2])        # turns the plane's normal upright
    fres = lambda ci, ct, a, b: 0.5 * (((a * ci - b * ct) / (a * ci + b * ct)) ** 2
                                       + ((a * ct - b * ci) / (a * ct + b * ci)) ** 2)
    acc, total = np.zeros(grid * grid), 0.0
    for iu in range(dirs[0]):
        for iv in range(dirs[1]):
            u = ((iu + 0.5) / dirs[0] * 2 - 1) * studio.hw
            v = ((iv + 0.5) / dirs[1] * 2 - 1) * studio.hh
            k = studio.kdir + np.tan(u) * studio.e1 + np.tan(v) * studio.e2
            k /= np.linalg.norm(k)
            w = float(studio.radiance(k[None])[0])
            k = rot @ k
            if k[2] < 0.1 or w <= 0:                     # that part of the lamp is at or below the horizon
                continue
            w *= k[2]
            total += w
            # rays named by where they would land without the bead, evenly over the plane
            tan = np.hypot(k[0], k[1]) / k[2]
            ext = min(max(extent, 1.0 + (R - d) * tan), 7.0)
            step = 0.5 * cell
            m = int(np.ceil(ext / step))
            x = (np.arange(-m, m) + 0.5) * step
            X, Y = np.meshgrid(x, x)
            X, Y = X.ravel(), Y.ravel()
            b = k[0] * X + k[1] * Y + k[2] * d
            c = X * X + Y * Y + d * d - R * R
            disc = b * b - c
            s = -b + np.sqrt(np.maximum(disc, 0.0))      # up the ray to where it meets the cap
            hit = (disc > 0) & (s > 1e-9)
            wt = np.full(X.shape, step * step / cell ** 2)
            F0 = fres(k[2], np.sqrt(1.0 - (1.0 - k[2] ** 2) / n ** 2), 1.0, n)
            if opaque:
                wt[hit] = 0.0
            else:
                Q = np.stack([X[hit] + s[hit] * k[0], Y[hit] + s[hit] * k[1], s[hit] * k[2]], -1)
                nq = Q.copy(); nq[:, 2] += d; nq /= R    # outward normal of the sphere
                ci = np.clip(nq @ k, 0.0, 1.0)
                ct = np.sqrt(1.0 - (1.0 - ci * ci) / n ** 2)
                t = -k[None] / n + (ci / n - ct)[:, None] * nq
                tr = 1.0 - fres(ci, ct, 1.0, n)
                L = Q + (Q[:, 2] / np.maximum(-t[:, 2], 1e-9))[:, None] * t
                inside = (t[:, 2] < 0) & (L[:, 0] ** 2 + L[:, 1] ** 2 <= 1.0)
                out = ~inside                            # meets the cap again before the plane
                if out.any():
                    to, no, qo = t[out], nq[out], Q[out]
                    E = qo - 2.0 * R * (to * no).sum(-1)[:, None] * to
                    ne = E.copy(); ne[:, 2] += d; ne /= R
                    ce = np.clip((to * ne).sum(-1), 0.0, 1.0)
                    kk = 1.0 - n * n * (1.0 - ce * ce)
                    go = np.sqrt(np.maximum(kk, 0.0))
                    te = n * to + (go - n * ce)[:, None] * ne
                    ok = (kk > 0) & (te[:, 2] < -1e-6)
                    L[out] = E + (E[:, 2] / np.maximum(-te[:, 2], 1e-6))[:, None] * te
                    tr[out] *= np.where(ok, 1.0 - fres(ce, go, n, 1.0), 0.0)
                    # it enters the bare paint like any other light there
                    tr[out] *= 1.0 - fres(np.clip(-te[:, 2], 0, 1), np.sqrt(1.0 - (1.0 - np.clip(-te[:, 2], 0, 1) ** 2) / n ** 2), 1.0, n)
                X = X.copy(); Y = Y.copy()
                X[hit], Y[hit] = L[:, 0], L[:, 1]
                wt[hit] *= tr / (1.0 - F0)
            fx, fy = (X + extent) / cell - 0.5, (Y + extent) / cell - 0.5
            i, j = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
            keep = (wt > 0) & (i >= -1) & (i < grid) & (j >= -1) & (j < grid)
            i, j, fx, fy, wt = i[keep], j[keep], fx[keep] - i[keep], fy[keep] - j[keep], wt[keep]
            for dj, wy in ((0, 1.0 - fy), (1, fy)):
                for di, wx in ((0, 1.0 - fx), (1, fx)):
                    jj, ii = j + dj, i + di
                    g = (ii >= 0) & (ii < grid) & (jj >= 0) & (jj < grid)
                    acc += w * np.bincount(jj[g] * grid + ii[g], (wt * wx * wy)[g], grid * grid)
    if total <= 0:
        return np.ones((grid, grid))
    E = acc.reshape(grid, grid) / total
    x = (np.arange(grid) + 0.5) * cell - extent
    r = np.hypot(x[None, :], x[:, None])
    if opaque:                                           # blur the shadow only over what is outside
        o = (r > 1.0).astype(float)
        E = np.where(r > 1.0, gaussian_filter(E * o, 0.7) / np.maximum(gaussian_filter(o, 0.7), 1e-3), 1.0)
    else:
        E = gaussian_filter(E, 0.7, mode="nearest")
    edge = np.maximum(np.abs(x)[None, :], np.abs(x)[:, None])
    return 1.0 + (E - 1.0) * np.clip((extent - edge) / (0.15 * extent), 0.0, 1.0)    # joins the bare paint at the map's edge


class MacroRenderer:
    """substrate: "white" (card / acetate), "paper", "metal" (brushed aluminium),
    or a number (flat white-ish reflectance).  opacity: 0 (as the inks are) .. 1
    (very opaque), a scalar or one value per ink; clear inks are never opacified."""

    def __init__(self, inks, studio=None, upsample=2, f_number=5.6, magnification=1.0,
                 focus_height=None, focus_stack=1, exposure=1.0, vignette=0.12, substrate="white",
                 opacity=0.0, brush_deg=20.0, texture_seed=3, tile=320, fine_aa=2, fine_sharpen=None,
                 fine_smooth=0.0, shading=0.38, grains=None, bead_light=False, particles=None, lens=0.0,
                 black_point=0.0, jobs=1):
        self.jobs = int(jobs)               # processes that share the tiles of a picture
        self.shading = shading              # how strongly the key light models the relief (0: flat)
        self.bead_light = bool(bead_light)  # beads gather the key light and cast shadows (bead_light above)
        self.grains = list(grains or [])    # dark particles carried by some inks (see _grains)
        self.particles = particles or None  # every mix drawn as its particles (paint.Grains)
        self.lens = float(lens)             # the lens's own softness: width of a point, m
        self.black_point = float(black_point)    # developing the picture: what shows as black (tonemap)
        K_k = np.stack([np.asarray(ink.K.value, float) for ink in inks])    # (K, nl)
        S_k = np.stack([np.asarray(ink.S.value, float) for ink in inks])
        op = np.broadcast_to(np.asarray(opacity, float), (len(inks),)).copy()
        op[[ink.pigment == "none" for ink in inks]] = 0.0
        self.K_k, self.S_k = ink_optics(K_k, S_k, op[:, None])
        self.n_ink = GLOBAL["ink_refractive_index"].value
        self.r_i = GLOBAL["internal_diffuse_reflectance"].value
        self.r_e = ((self.n_ink - 1) / (self.n_ink + 1)) ** 2
        self.kind = substrate if isinstance(substrate, str) else "white"
        lam = WAVELENGTHS
        self.metal = None
        self.tex_amp = 0.0
        self.relief = 0.0
        if not isinstance(substrate, str):
            Rg = substrate
        elif substrate == "white":
            Rg = GLOBAL["substrate_reflectance"].value
        elif substrate == "paper":
            Rg = GLOBAL["paper_reflectance"].value * (0.95 + 0.05 * (lam - 400.0) / 300.0)
            self.tex_amp = 0.04
            self.relief = 1.0e-6
        elif substrate == "metal":
            Rg = 0.10
            self.metal = GLOBAL["metal_reflectance"].value
        else:
            raise ValueError(f"unknown substrate {substrate!r}")
        self.Rg = np.full(len(lam), Rg) if np.isscalar(Rg) else np.asarray(Rg, float)
        self.studio = Studio() if studio is None else studio
        self.up = upsample
        self.f_number = f_number
        self.m = magnification
        self.focus_height = focus_height
        self.focus_stack = max(1, int(focus_stack))   # frames of a focus stack (1: a single shot)
        self.exposure = exposure
        self.vignette = vignette
        self.brush_deg = brush_deg
        self.seed = texture_seed
        self.tile = tile
        self.fine_aa = fine_aa              # material-map colour: samples per pixel side
        self.fine_sharpen = (GLOBAL["fine_lines_sharpen"].value if fine_sharpen is None
                             else fine_sharpen)    # how crisp edges between labels are (phi ** this)
        self.fine_smooth = float(fine_smooth or 0.0)    # maps averaged over this many cells first (MaterialMaps.smoothed)
        # pearlescent (mica) inks
        self.flakes = []
        for k, ink in enumerate(inks):
            fl = getattr(ink, "flakes", None)
            if fl is None:
                continue
            f = fl.value
            if f.get("peak_nm") is None:
                Rf = np.full(len(lam), f["reflectance"])
            else:
                Rf = 0.06 + f["reflectance"] * np.exp(-0.5 * ((lam - f["peak_nm"]) / 45.0) ** 2)
            self.flakes.append(dict(k=k, rgb=Rf @ _SPEC2RGB, size=f["size_um"], tilt=f["tilt_deg"],
                                    dens=f["density_per_um"] * 1e6))
        # mean collimated extinction of each ink (for how deep flakes are seen)
        self.ext_k = (0.5 * self.K_k + self.S_k).mean(1)
        # tint of light reflected by flakes inside each ink: they are seen through a
        # little of its pigment, so their reflection takes a paler version of the
        # ink's own colour (and a dimmer one in dark inks)
        K = len(inks)
        body = np.zeros((K, 3))
        for k in range(K):
            ck = np.zeros((K, 1, 1, 1))
            ck[k] = 1.0
            body[k] = self.body_rgb(np.full((1, 1), 1e-4), ck)[0, 0]       # 0.1 mm of ink k, linear
        ref = np.full(3, 0.75)                     # about a thick white ink on white card
        w0 = GLOBAL["pearl_tint_white"].value
        self.flake_tint = w0 + (1.0 - w0) * np.sqrt(np.clip(body / ref, 0.0, 1.0))

    # -- body colour -------------------------------------------------------
    def body_rgb(self, h, c, tex=None, want_trans=False, chunk=40000, share=None):
        """K-M reflectance of the ink column over the substrate, as linear RGB.
        h is the optical (pigment-equivalent) thickness.  With want_trans, also the
        RGB tint of light passing straight down and back up through the ink.
        share: the layers' shares of the thickness (default: all alike)."""
        K, Lz = c.shape[:2]
        shp = h.shape
        P = h.size
        hf = h.reshape(P)
        cf = c.reshape(K, Lz, P)
        tf = None if tex is None else tex.reshape(P)
        wf = None if share is None else share.reshape(Lz, P)
        out = np.empty((P, 3))
        tr = np.empty((P, 3)) if want_trans else None
        for s in range(0, P, chunk):
            e = min(P, s + chunk)
            d = (hf[s:e] / Lz)[:, None]                         # (p, 1)
            R = np.broadcast_to(self.Rg, (e - s, self.Rg.size)).copy()
            if tf is not None:
                R *= (1.0 + self.tex_amp * tf[s:e])[:, None]
            tau = np.zeros((e - s, self.Rg.size)) if want_trans else None
            for l in range(Lz):
                if wf is not None:
                    d = (hf[s:e] * wf[l, s:e])[:, None]
                frac = cf[:, l, s:e].T                          # (p, K)
                Kl = frac @ self.K_k
                Sl = frac @ self.S_k + 50.0                     # binder haze
                Rl, Tl = km_layer(Kl, Sl, d)
                R = Rl + Tl * Tl * R / (1.0 - Rl * R)
                if want_trans:
                    tau += (0.5 * Kl + Sl) * d
            Rs = (1 - self.r_e) * (1 - self.r_i) * R / (1 - self.r_i * R)
            out[s:e] = Rs @ _SPEC2RGB
            if want_trans:
                tr[s:e] = np.exp(-2.0 * tau) @ _SPEC2RGB
        out = out.reshape(shp + (3,))
        return (out, tr.reshape(shp + (3,))) if want_trans else out

    def _seen_depth(self, h, c, share=None):
        """Mean depth the colour of a column comes from, as a share of its thickness: a view
        ray goes down until it meets a pigment particle.  Half of it for a thin translucent
        film (the light comes back off the ground through all of it), the top few hundredths
        of a millimetre of an opaque paint however thick it stands.  h: optical thickness;
        share: the layers' shares of it (default: all alike)."""
        Lz = c.shape[1]
        T, g, x = np.ones(h.shape), np.zeros(h.shape), 0.0   # light left, depth so far, layer's top
        for l in range(Lz - 1, -1, -1):
            w = 1.0 / Lz if share is None else share[l]
            tau = np.maximum(np.tensordot(self.ext_k, c[:, l], axes=(0, 0)) * h * w, 1e-6)
            stop = -np.expm1(-tau)
            g += T * (x * stop + w * (stop / tau - (1.0 - stop)))
            T = T * (1.0 - stop)
            x = x + w
        return g + 0.5 * T

    # -- full render --------------------------------------------------------
    def render(self, sim, window=None, h=None, c=None, z=None, maps=None, beads=None):
        """Render sim (or explicit h, c, z) to an sRGB uint8 image.

        window: (x0, x1, y0, y1) in metres, the field of view (default: middle 80%).
        Output is (y1 - y0) / dx * upsample pixels tall; rendered in tiles.
        maps: material maps (inksim/maps.py; default sim.maps if it has them): the
        colour is then drawn from the inks' original patterns at print resolution.
        beads: drops sitting on skinned ink (inksim.scene.Beads; default sim.beads)."""
        dx = sim.dx
        self._dx = dx
        h = sim.h if h is None else h
        c = sim.c if c is None else c
        if z is None:
            z = getattr(sim, "z", None)
        if maps is None:
            maps = getattr(sim, "maps", None)
        if maps is not None and self.fine_smooth > 0:
            maps = maps.smoothed(self.fine_smooth)
        self._maps = maps
        if beads is None:
            beads = getattr(sim, "beads", None)
        self._beads = None
        if beads is not None and len(beads):
            ar = beads.arrays()
            rows, comp = ar["beads"], ar["bead_comp"].astype(float)
            K = c.shape[0]
            if comp.shape[1] < K:                     # made before the flow aid was loaded
                comp = np.pad(comp, ((0, 0), (0, K - comp.shape[1])))
            self._beads = dict(xy=rows[:, :2], a=rows[:, 2], th=rows[:, 3],
                               label=rows[:, 4].astype(int), comp=comp[:, :K],
                               inked=comp.sum(1) > 1e-6)
        self._h = np.asarray(h, float)
        self._bead_maps = self._make_bead_maps() if self._beads is not None and self.bead_light else []
        N = h.shape[0]
        if window is None:
            m = 0.1 * N * dx
            window = (m, N * dx - m, m, N * dx - m)
        x0, x1, y0, y1 = window
        up = self.up
        px = dx / up
        nh = int(round((y1 - y0) / px))
        nw = int(round((x1 - x0) / px))
        # focus on the median surface height in view (global, so tiles agree)
        j0, j1 = max(int(y0 / dx), 0), min(int(np.ceil(y1 / dx)), N)
        i0, i1 = max(int(x0 / dx), 0), min(int(np.ceil(x1 / dx)), N)
        zf = float(np.median(h[j0:j1, i0:i1])) if self.focus_height is None else self.focus_height
        if self.focus_stack > 1:
            # a focus stack: frames focused evenly from there up to the tallest ink in view;
            # each pixel is taken from the frame it is sharpest in
            zf = np.linspace(zf, max(zf, float(np.max(h[j0:j1, i0:i1]))), self.focus_stack)
        M = 48                                     # tile margin, output pixels
        rng = np.random.default_rng(self.seed)
        tex = rel = met = None
        if self.kind == "paper":
            tex, rel = paper_texture((nh + 2 * M, nw + 2 * M), px, rng)
        if self.metal is not None:
            met = brushed_texture((nh + 2 * M, nw + 2 * M), px, self.brush_deg, rng)
        fl = None
        if self.flakes:
            f0 = self.flakes[0]
            # with material maps the flakes' tilts come from the flow: here only their
            # random part (unit normal deviates) and presence numbers
            fl = flake_field((nh + 2 * M, nw + 2 * M), px, f0["size"],
                             45.0 if maps is not None else f0["tilt"], rng)
        h_spl = spline_filter(np.asarray(h, float), order=3)
        img = np.zeros((nh, nw, 3), np.float32)
        T = self.tile
        spots = [(ty, tx) for ty in range(0, nh, T) for tx in range(0, nw, T)]

        def one(spot):
            ty, tx = spot
            th, tw = min(T, nh - ty), min(T, nw - tx)
            sl = (slice(ty, ty + th + 2 * M), slice(tx, tx + tw + 2 * M))
            # absolute cell coordinates of the padded tile's pixel centres
            yy = y0 + (np.arange(ty - M, ty + th + M) + 0.5) * px
            xx = x0 + (np.arange(tx - M, tx + tw + M) + 0.5) * px
            jc = (yy / dx - 0.5)[:, None] * np.ones((1, xx.size))
            ic = np.ones((yy.size, 1)) * (xx / dx - 0.5)[None, :]
            out = self._tile(h_spl, c, z, jc, ic, px, zf,
                             None if tex is None else tex[sl],
                             None if rel is None else rel[sl],
                             None if met is None else met[sl],
                             None if fl is None else (fl[0][:, sl[0], sl[1]], fl[1][sl]))
            return out[M:M + th, M:M + tw].astype(np.float32)

        if self.jobs > 1 and len(spots) > 1:          # the tiles don't depend on one another
            if maps is not None:
                maps.get_ready()
            done = in_parallel(one, spots, min(self.jobs, len(spots)))
        else:
            done = map(one, spots)
        for (ty, tx), part in zip(spots, done):
            img[ty:ty + part.shape[0], tx:tx + part.shape[1]] = part
        yy, xx = np.mgrid[0:nh, 0:nw]
        rr = ((xx - nw / 2) ** 2 + (yy - nh / 2) ** 2) / (0.5 * max(nh, nw)) ** 2
        img = img * (1 - self.vignette * rr)[..., None]
        if self.lens > 0:                             # diffraction and the sensor: nothing is sharper than this
            s = self.lens / 2.355 / px
            img = np.stack([gaussian_filter(img[..., ch], s, mode="nearest") for ch in range(3)], -1)
        out = tonemap(img, self.exposure, self.black_point)
        return (out * 255 + 0.5).astype(np.uint8)

    def _tile(self, h_spl, c, z, jc, ic, px, zf, tex, rel, met, fl=None):
        coords = np.array([jc, ic])
        hu = map_coordinates(h_spl, coords, order=3, mode="nearest", prefilter=False)
        hu = np.maximum(hu, 1e-6)
        if z is not None:
            zu = np.maximum(map_coordinates(np.asarray(z, float), coords, order=1, mode="nearest"), 1.0)
        else:
            zu = 1.0
        K, Lz = c.shape[:2]
        geo = None
        sheen = getattr(self, "_maps", None) is not None and bool(self.flakes)
        if getattr(self, "_maps", None) is not None:
            if sheen:
                cu, geo = self._fine_colour(c, jc, ic, px, geometry=True)
            else:
                cu = self._fine_colour(c, jc, ic, px)
        else:
            cu = np.empty((K, Lz) + hu.shape)
            for k in range(K):
                for l in range(Lz):
                    cu[k, l] = map_coordinates(c[k, l], coords, order=1, mode="nearest")
        cu = np.clip(cu, 0, None)
        cu /= np.maximum(cu.sum(0, keepdims=True), 1e-9)
        if self.grains:
            cu = self._grains(cu, jc, ic, px)
        if self.particles:
            cu = self._as_particles(cu, c, jc, ic, px)
        hopt = hu * zu                                  # pigment-equivalent thickness
        share = None                                    # the layers' shares of it (None: all alike)
        hb = None
        if getattr(self, "_beads", None) is not None:
            hb, bidx = self._bead_fields(jc, ic)
            if (bidx >= 0).any():
                inked = (bidx >= 0) & self._beads["inked"][np.maximum(bidx, 0)]
                clear = (bidx >= 0) & ~inked
                if inked.any():                          # a dome of fresh ink on the film
                    cu, hopt, share = _stack_bead(cu, hopt, hb, self._bead_comp(bidx, inked, jc, ic, K), inked)
            else:
                hb = None
        # paper relief shows through only where the film is thin (a wet film levels it)
        hg = hu if rel is None else hu + self.relief * rel * np.clip(15e-6 / hu, 0.0, 1.0)
        # surface normals
        gy, gx = np.gradient(hg if hb is None else hg + hb, px)
        nrm = np.stack([-gx, -gy, np.ones_like(hu)], axis=-1)
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        # body colour (pigment amount h*z) and lensing along the refracted ray
        want = self.metal is not None
        res = self.body_rgb(hopt, cu, tex=tex, want_trans=want, share=share)
        body, trans = res if want else (res, None)
        eta = 1.0 / self.n_ink
        view = np.array([0.0, 0.0, -1.0])
        cosi = nrm[..., 2]
        t, _ = _refract(np.broadcast_to(view, nrm.shape), nrm, eta)
        seen = self._seen_depth(hopt, cu, share)              # how deep the colour comes from, as a share
        depth = seen * hu if hb is None else np.where(clear, seen * hu + hb, seen * (hu + hb))
        off = depth[..., None] * t[..., :2] / np.maximum(-t[..., 2:3], 1e-3)   # metres
        jj, ii = np.mgrid[0:hu.shape[0], 0:hu.shape[1]].astype(float)
        lc = np.array([jj + off[..., 1] / px, ii + off[..., 0] / px])
        body = np.stack([map_coordinates(body[..., ch], lc, order=1, mode="nearest")
                         for ch in range(3)], axis=-1)
        # illumination of the body (gentle relief from the key direction); under a
        # clear bead the ink is lit through it as if the bead were not there
        key = self.studio.kdir
        nl = nrm
        if hb is not None and clear.any():
            gy, gx = np.gradient(hg, px)
            nf = np.stack([-gx, -gy, np.ones_like(hu)], axis=-1)
            nl = np.where(clear[..., None], nf / np.linalg.norm(nf, axis=-1, keepdims=True), nrm)
        lam = np.clip(nl @ key, 0, 1) / max(key[2], 1e-3)
        for (xb, yb), a, m, ext in getattr(self, "_bead_maps", []):    # the light where the colour is seen
            u = ((ic + 0.5) * self._dx + off[..., 0] - xb) / a
            v = ((jc + 0.5) * self._dx + off[..., 1] - yb) / a
            near = (np.abs(u) < ext) & (np.abs(v) < ext)
            if near.any():
                g = m.shape[0] / (2.0 * ext)
                lam[near] *= map_coordinates(m, [(v[near] + ext) * g - 0.5, (u[near] + ext) * g - 0.5],
                                             order=1, mode="nearest")
        illum = (1.0 - self.shading) + self.shading * lam
        # Fresnel specular reflection of the studio
        r = view + 2.0 * cosi[..., None] * nrm
        F0 = self.r_e
        F = F0 + (1 - F0) * (1 - cosi) ** 5
        spec = F * self.studio.radiance(r)
        img = body * illum[..., None] * (1 - F[..., None])           # light from inside the ink
        if self.metal is not None:
            trans = np.stack([map_coordinates(trans[..., ch], lc, order=1, mode="nearest")
                              for ch in range(3)], axis=-1)
            img += self._metal(t, nrm, met)[..., None] * trans * (1 - F[..., None]) ** 2
        if fl is not None and sheen:
            img = self._sheen(img, cu, hu, hopt, t, nrm, F, geo, fl, px, share)
        elif fl is not None:
            img = self._flake_glints(img, cu, hopt, t, nrm, F, fl, share)
        img += spec[..., None]                                        # surface reflection on top
        return self._dof(img, hu if hb is None else hu + hb, px, zf)

    def _as_particles(self, cu, c, jc, ic, px):
        """The mixes at the surface as the particles they consist of (see paint.Grains);
        what lies under a particle is hidden by it."""
        dx, Lz = self._dx, cu.shape[1]
        X0, Y0 = (ic[0, 0] + 0.5) * dx, (jc[0, 0] + 0.5) * dx

        def look(x, y, sx, sy):
            v = fine_composition(self._maps, c, (y / dx - 0.5)[None], (x / dx - 0.5)[None],
                                 sharpen=self.fine_sharpen, layers=(Lz - 1,), shift=(sx[None], sy[None]))
            return v[:, 0, 0]

        top, G, A = self.particles.over(cu[:, -1], look, X0, Y0, px, (int(round(X0 / px)), int(round(Y0 / px))))
        out = cu * (1.0 - A)[None, None] + G[:, None]
        out[:, -1] = top
        return out

    def _grains(self, cu, jc, ic, px):
        """Particles: some paints carry coarse dark grains (pigment agglomerates, a
        granulating pigment, flecks of dried paint).  Each spec g puts grains of ink
        g["ink"] wherever its host inks are: a hashed grid of cells g["cell"] wide
        (canvas coordinates, so every crop and tile agrees), each holding one grain
        with probability sum_h load_h * phi_h, phi_h the host's share near the
        surface (the top layers weigh most: deeper grains are hidden by the paint
        over them).  So the grains thin out with their paint: dense enough to merge
        where it is concentrated, scattered dots where it is spread thin.  Grains
        keep their size (radius log-uniform in r_lo..r_hi) and are drawn
        anti-aliased; under a grain, `strength` of the mix is the grain's ink.
        With tint < 1 the hosts keep only that share of their smooth colour (the
        column is renormalised): their colour then lives mostly in the grains, as
        in a paint whose pigment is coarse, so it reads as particles of varying
        density rather than a tint."""
        from .scene import _hash_uniforms
        K, Lz = cu.shape[:2]
        dx = self._dx
        X = (ic + 0.5) * dx
        Y = (jc + 0.5) * dx
        w = np.arange(1, Lz + 1, dtype=float) ** 2          # top-heavy weights over the layers
        w /= w.sum()
        surf = np.tensordot(w, cu, axes=([0], [1]))          # (K, H, W)
        out = cu
        for g in self.grains:
            p = np.zeros(X.shape)
            for k, load in g["hosts"].items():
                if k < K:
                    p += load * surf[k]
            p = np.clip(p, 0.0, 1.0)
            if not p.any():
                continue
            cell = g["cell"]
            r_hi = min(g["r_hi"], 0.5 * cell)
            r_lo = min(g["r_lo"], r_hi)
            # each cell's grain sits anywhere in it, so it may reach into the neighbours:
            # with r <= cell / 2 a pixel can only see the four cells around its nearest corner
            i0 = np.floor(X / cell - 0.5).astype(np.int64)
            j0 = np.floor(Y / cell - 0.5).astype(np.int64)
            a = np.zeros(X.shape)
            for di in (0, 1):
                for dj in (0, 1):
                    i, j = i0 + di, j0 + dj
                    u1, u2, u3, u4 = _hash_uniforms(i, j, g["seed"], 4)
                    r = np.exp(np.log(r_lo) + u4 * (np.log(r_hi) - np.log(r_lo)))
                    d = np.hypot(X - (i + u2) * cell, Y - (j + u3) * cell)
                    edge = np.maximum(0.35 * r, 0.8 * px)     # at least ~a pixel of anti-aliasing
                    ak = np.clip((r - d) / edge + 0.5, 0.0, 1.0) * np.minimum(1.0, (r / (0.5 * px)) ** 2)
                    a = np.maximum(a, np.where(u1 < p, ak, 0.0))
            a = a * g.get("strength", 0.9)
            tint = g.get("tint", 1.0)
            if tint < 1.0:
                out = out.copy()
                for k in g["hosts"]:
                    if k < K:
                        out[k] *= tint
                out /= np.maximum(out.sum(0, keepdims=True), 1e-9)
            if not a.any():
                continue
            out = out * (1.0 - a)[None, None]
            out[g["ink"]] += a[None]
        return out

    def _make_bead_maps(self):
        """The key light's redistribution round each bead (bead_light), on the slope of the
        film it sits on: [(centre, radius, map, extent), ...]."""
        B, dx, h = self._beads, self._dx, self._h
        N, out = h.shape[0], []
        for q in range(len(B["a"])):
            (xb, yb), a = B["xy"][q], B["a"][q]
            i0, i1 = max(int((xb - a) / dx), 0), min(int(np.ceil((xb + a) / dx)) + 1, N)
            j0, j1 = max(int((yb - a) / dx), 0), min(int(np.ceil((yb + a) / dx)) + 1, N)
            if i1 - i0 < 2 or j1 - j0 < 2:
                continue
            x = (np.arange(i0, i1) + 0.5) * dx - xb
            y = (np.arange(j0, j1) + 0.5) * dx - yb
            X, Y = np.meshgrid(x, y)
            sel = X * X + Y * Y <= max(a, 1.5 * dx) ** 2          # the plane that fits the film under it
            A = np.stack([X[sel], Y[sel], np.ones(sel.sum())], -1)
            sx, sy, _ = np.linalg.lstsq(A, h[j0:j1, i0:i1][sel], rcond=None)[0]
            m = bead_light(B["th"][q], self.studio, (sx, sy), self.n_ink, bool(B["inked"][q]))
            out.append(((xb, yb), a, m, 2.8))
        return out

    def _bead_fields(self, jc, ic):
        """Height (m) of the beads over the film at the pixel centres, and which
        bead each pixel shows (-1: none)."""
        B, dx = self._beads, self._dx
        y = (jc[:, 0] + 0.5) * dx
        x = (ic[0, :] + 0.5) * dx
        hb = np.zeros(jc.shape)
        idx = np.full(jc.shape, -1, np.int32)
        for n in range(len(B["a"])):
            (xb, yb), a, th = B["xy"][n], B["a"][n], B["th"][n]
            c0, c1 = np.searchsorted(x, [xb - a, xb + a])
            r0, r1 = np.searchsorted(y, [yb - a, yb + a])
            if c1 <= c0 or r1 <= r0:
                continue
            r2 = (x[c0:c1][None, :] - xb) ** 2 + (y[r0:r1][:, None] - yb) ** 2
            Rs = a / np.sin(th)                       # the cap's sphere
            hh = np.where(r2 < a * a, np.sqrt(np.maximum(Rs * Rs - r2, 0.0)) - Rs * np.cos(th), 0.0)
            sub, sid = hb[r0:r1, c0:c1], idx[r0:r1, c0:c1]
            take = hh > sub
            sub[take] = hh[take]
            sid[take] = n
        if (idx >= 0).any():          # round the crease at the contact line over ~1 pixel
            hb = gaussian_filter(hb, 0.8, mode="nearest")
        return hb, idx

    def _bead_comp(self, bidx, inked, jc, ic, K):
        """Ink fractions of the ink beads: their drip's own pattern where the run
        kept it (material maps), else its mean."""
        B, dx = self._beads, self._dx
        comp = np.zeros((K,) + bidx.shape)
        pats = getattr(self._maps, "patterns", {}) if getattr(self, "_maps", None) is not None else {}
        for n in np.unique(bidx[inked]):
            sel = inked & (bidx == n)
            pat = pats.get(int(B["label"][n])) if B["label"][n] >= 0 else None
            if pat is None:
                comp[:, sel] = B["comp"][n][:, None]
                continue
            xr = (ic[sel] + 0.5) * dx - B["xy"][n][0]
            yr = (jc[sel] + 0.5) * dx - B["xy"][n][1]
            if getattr(pat, "paint", None) is not None:       # painted: the blob's skin, drawn over the cap
                k = pat.info.get("R", 0.9 * pat.half) / B["a"][n]
                v = pat(k * xr, k * yr, np.ones(xr.shape))
            else:
                v = pat(xr, yr, np.full(xr.shape, 0.5))
            comp[:v.shape[0], sel] = v[:K]
        return comp

    def _fine_colour(self, c, jc, ic, px, geometry=False):
        """Ink fractions from the material maps, averaged over fine_aa x fine_aa
        points per pixel (so fine lines are smooth-edged rather than jagged).  With
        geometry, also the labels and origins at the pixel centres (for the sheen)."""
        n = self.fine_aa
        cell = px / self._dx
        acc = 0.0
        geo = None
        if geometry:
            acc, geo = fine_composition(self._maps, c, jc, ic, sharpen=self.fine_sharpen, geometry=True, colour=n == 1)
            if n == 1:
                return acc, geo
            acc = 0.0
        for a in range(n):
            for b in range(n):
                oj = ((a + 0.5) / n - 0.5) * cell
                oi = ((b + 0.5) / n - 0.5) * cell
                acc = acc + fine_composition(self._maps, c, jc + oj, ic + oi, sharpen=self.fine_sharpen)
        return (acc / (n * n), geo) if geometry else acc / (n * n)

    def _sheen(self, img, cu, hu, hopt, t, nrm, F, geo, fl, px, share=None):
        """Pearl flakes aligned by the flow (with material maps).

        Each flake is a tiny mirror inside the ink.  Flakes are material surface
        elements: their normals turn with the deformation since the ink was laid
        down, n ~ J^T n_ref (J = d origin / d position, from the maps).  Shear lays
        them down, tilted a little the way the ink moved; a dome tilts them with its
        surface.  Their reflection of the studio, refracted out through the ink
        surface, is drawn as a satin lobe (averaged over the local spread of
        orientations) plus grain (one orientation drawn per flake), tinted by the
        pigment on the way in and out."""
        from .maps import deformation
        g, u = fl
        K, Lz = cu.shape[:2]
        shp = hu.shape
        d = hopt[None] / Lz if share is None else hopt[None] * share     # each layer's thickness
        ext_l = np.tensordot(self.ext_k, cu, axes=(0, 0))            # (Lz, ny, nx)
        tau_above = np.cumsum((ext_l * d)[::-1], axis=0)[::-1] - ext_l * d
        vis_l = np.zeros((Lz,) + shp)
        rgb = np.zeros(shp + (3,))
        # visible depth of each layer: flakes deeper in it are hidden by its own pigment
        seen = -np.expm1(-ext_l * d) / np.maximum(ext_l, 1e-9)
        for f in self.flakes:
            a_l = cu[f["k"]] * seen * np.exp(-tau_above)              # visible flake ink per layer, m
            vis_l += f["dens"] * a_l
            rgb += (f["dens"] * a_l.sum(0))[..., None] * f["rgb"][None, None, :]
        n_vis = vis_l.sum(0)
        if n_vis.max() < 1e-4:
            return img
        cover = 1.0 - np.exp(-n_vis)
        rgb /= np.maximum(n_vis, 1e-12)[..., None]
        ls = np.argmax(vis_l, axis=0)                                # layer most flakes are seen in
        J, s_ref, lean = deformation(self._maps, geo, self._h, self._dx)
        take = lambda a: np.take_along_axis(a, ls[None], axis=0)[0]
        Jl = np.take_along_axis(J, ls[None, None, None], axis=0)[0]   # (3, 3, ny, nx)
        s, lx, ly = take(s_ref), take(lean[0]), take(lean[1])
        sf = GLOBAL["pearl_tilt_floor"].value
        # pigment around the flakes tints their reflection
        cl = np.take_along_axis(cu, ls[None, None], axis=1)[:, 0]         # (K, ny, nx)
        tint = np.einsum("kc,k...->...c", self.flake_tint, cl)

        def reflected(g1, g2):
            N = np.stack([s * g1 + lx, s * g2 + ly, np.ones(shp)])        # reference normal
            n = np.einsum("ba...,b...->a...", Jl, N)                      # J^T N
            n = n * np.where(n[2] < 0, -1.0, 1.0)
            n = n / np.maximum(np.sqrt((n * n).sum(0)), 1e-12)
            n = np.stack([n[0] + sf * g1, n[1] + sf * g2, n[2]], -1)      # tumbling, jostling
            n /= np.linalg.norm(n, axis=-1, keepdims=True)
            r = t - 2.0 * (t * n).sum(-1)[..., None] * n
            out, ok = _refract(r, -nrm, self.n_ink)
            return np.where(ok & (r[..., 2] > 0), self.studio.radiance(out), 0.0)

        nodes = ((0.0, 2.0 / 3.0), (np.sqrt(3.0), 1.0 / 6.0), (-np.sqrt(3.0), 1.0 / 6.0))
        satin = np.zeros(shp)
        for a, wa in nodes:
            for b, wb in nodes:
                satin += wa * wb * reflected(a, b)
        grain = reflected(g[0], g[1])
        present = u < cover
        bright = 0.25 + 0.75 * np.mod(u * 7.31, 1.0)                 # flakes differ in size / depth
        beta = GLOBAL["pearl_sparkle"].value
        L = (1.0 - beta) * cover * satin + beta * present * bright * grain
        img = img * (1.0 - 0.6 * cover)[..., None]                    # light the flakes take
        return img + (L * (1 - F) ** 2)[..., None] * rgb * tint

    def _flake_glints(self, img, cu, hopt, t, nrm, F, fl, share=None):
        """Mica flakes: each flake is a small mirror tilted from the local surface;
        it reflects the studio (through the ink surface) with its interference
        colour and partly hides the ink beneath it."""
        tilt, u = fl
        K, Lz = cu.shape[:2]
        d = hopt[None] / Lz if share is None else hopt[None] * share     # each layer's thickness
        ext_l = np.tensordot(self.ext_k, cu, axes=(0, 0))            # (Lz, ny, nx)
        tau_above = np.cumsum((ext_l * d)[::-1], axis=0)[::-1] - ext_l * d
        nf = nrm + np.stack([tilt[1], tilt[0], np.zeros_like(tilt[0])], -1)
        nf /= np.linalg.norm(nf, axis=-1, keepdims=True)
        r = t - 2.0 * (t * nf).sum(-1)[..., None] * nf
        out, ok = _refract(r, -nrm, self.n_ink)
        L = np.where(ok & (r[..., 2] > 0), self.studio.radiance(out), 0.0)
        for f in self.flakes:
            a = (cu[f["k"]] * d * np.exp(-tau_above)).sum(0)   # visible flake ink, m
            cover = 1.0 - np.exp(-f["dens"] * a)
            vis = (u < cover).astype(float) * np.clip(cover * 3.0, 0.0, 1.0)
            bright = 0.25 + 0.75 * np.mod(u * 7.31, 1.0)     # flakes differ in size / burial
            img = img * (1.0 - 0.4 * vis)[..., None] \
                + (vis * bright * L * (1 - F) ** 2)[..., None] * f["rgb"][None, None, :]
        return img

    def _metal(self, t, nrm, met, sig_deg=9.0):
        """Studio radiance reflected by the brushed metal under the ink, seen
        through the ink surface: a fan of metal normals tilted across the grooves."""
        a = np.deg2rad(self.brush_deg)
        g = np.array([-np.sin(a), np.cos(a), 0.0])          # across the grooves
        acc = np.zeros(t.shape[:-1])
        wsum = 0.0
        for u in (-2.0, -1.0, 0.0, 1.0, 2.0):
            phi = np.deg2rad(sig_deg) * u
            w = np.exp(-0.5 * u * u)
            m = np.array([0.0, 0.0, 1.0]) * np.cos(phi) + g * np.sin(phi)
            tr = t - 2.0 * (t @ m)[..., None] * m            # reflected, going up
            out, ok = _refract(tr, -nrm, self.n_ink)
            acc += w * np.where(ok, self.studio.radiance(out), 0.0)
            wsum += w
        L = acc / wsum
        if met is not None:
            L = L * np.clip(1.0 + 0.25 * met, 0.2, None)
        return self.metal * L

    def _dof(self, img, hu, px, zf):
        if self.f_number is None:
            return img
        # object-side blur diameter ~ |dz| / N_eff, N_eff = N (1 + m)
        n_eff = self.f_number * (1 + self.m)
        zs = np.atleast_1d(zf)
        dz = np.abs(hu - zs[0])
        for zk in zs[1:]:                                       # focus stack: the nearest frame
            np.minimum(dz, np.abs(hu - zk), out=dz)
        sig = dz / n_eff / 2.355 / px                           # gaussian sigma, pixels
        levels = [0.0, 0.7, 1.4, 2.8, 5.6]
        if sig.max() < 0.35:
            return img
        stack = [img] + [np.stack([gaussian_filter(img[..., ch], s) for ch in range(3)], -1)
                         for s in levels[1:]]
        out = np.zeros_like(img)
        sig = np.clip(sig, 0, levels[-1])
        for a in range(len(levels) - 1):
            lo, hi = levels[a], levels[a + 1]
            w = np.clip((sig - lo) / (hi - lo), 0, 1)
            sel = (sig >= lo) & (sig <= hi)
            blend = stack[a] * (1 - w)[..., None] + stack[a + 1] * w[..., None]
            out[sel] = blend[sel]
        return out
