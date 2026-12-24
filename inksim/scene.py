"""
Scene construction: the knife-dragged base film and drips landing on it.

Knife drag
    Inks start as soft, irregular puddles.  Dragging a palette knife through
    them is modelled as a shear displacement along the drag direction whose
    amplitude varies from lane to lane across the blade (streaks) and grows
    with height in the film (fluid touching the blade moves most, fluid on the
    substrate least).  This is the "tine stroke" of mathematical marbling
    (Lu, Jaffer et al. 2012) extended to depth; it is exactly invertible, so
    colours are sampled analytically with no interpolation blur.

Drip impact (phenomenological, calibrated against the Basilisk runs)
    A drop of volume V lands and, within ~15-20 ms, becomes a thin flat puddle
    of radius R ~ 1.6-2.4 D lying on top of a thin residual layer of the
    original film.  The rest of the film is pushed radially outward with the
    area-preserving marbling map r' = sqrt(r^2 + Rp^2).  Edges get a lobed
    perturbation (impact crowns break into fingers).
"""
import numpy as np

from .lookup import add_ramp, map_coordinates


def smooth_noise2d(n, scale_cells, rng):
    w = rng.standard_normal((n, n))
    k = np.fft.fftfreq(n)
    filt = np.exp(-2 * (np.pi * scale_cells) ** 2 * (k[None, :] ** 2 + k[:, None] ** 2))
    f = np.real(np.fft.ifft2(np.fft.fft2(w) * filt))
    return (f - f.mean()) / (f.std() + 1e-12)


class Noise1D:
    """Smooth 1-D random function on [0, length] (periodic), unit std."""

    def __init__(self, length, scale, rng, n=4096):
        self.length = length
        w = rng.standard_normal(n)
        k = np.fft.fftfreq(n, d=length / n)
        f = np.real(np.fft.ifft(np.fft.fft(w) * np.exp(-2 * (np.pi * scale * k) ** 2)))
        self.v = (f - f.mean()) / (f.std() + 1e-12)
        self.n = n

    def __call__(self, s):
        u = np.mod(s / self.length, 1.0) * self.n
        i0 = np.floor(u).astype(int) % self.n
        t = u - np.floor(u)
        return (1 - t) * self.v[i0] + t * self.v[(i0 + 1) % self.n]


class Puddles:
    """Soft, domain-warped Voronoi puddles of different inks."""

    def __init__(self, K, L, seeds, ink_ids, softness, rng, warp_amp=0.0, warp_scale=1e-3):
        self.K, self.L = K, L
        self.seeds = np.asarray(seeds, float)
        self.ids = np.asarray(ink_ids, int)
        self.soft = softness
        self.warp_amp = warp_amp
        self.wx = Noise1D(L, warp_scale, rng)
        self.wy = Noise1D(L, warp_scale, rng)
        self.wx2 = Noise1D(L, warp_scale, rng)
        self.wy2 = Noise1D(L, warp_scale, rng)

    def weights(self, X, Y):
        """Each puddle's share at the points (M, ...), summing to 1."""
        Xw = X + self.warp_amp * (self.wx(Y) + 0.5 * self.wx2(X + Y))
        Yw = Y + self.warp_amp * (self.wy(X) + 0.5 * self.wy2(X - Y))
        sh = (-1,) + (1,) * np.ndim(X)                 # works for points of any shape
        d2 = ((Xw[None] - self.seeds[:, 0].reshape(sh)) ** 2
              + (Yw[None] - self.seeds[:, 1].reshape(sh)) ** 2)
        w = np.exp(-(d2 - d2.min(0)) / self.soft ** 2)
        return w / w.sum(0)

    def __call__(self, X, Y):
        w = self.weights(X, Y)
        c = np.zeros((self.K,) + X.shape)
        for m, k in enumerate(self.ids):
            c[k] += w[m]
        return c / c.sum(0)


class SmoothField2D:
    """Smooth random field over the canvas (periodic, unit std, Gaussian-smoothed
    white noise with std `scale`), held as cubic-spline coefficients on a coarse
    grid so it can be evaluated anywhere, at print resolution too."""

    def __init__(self, L, scale, rng, n=256):
        from scipy.ndimage import spline_filter
        self.L, self.n = float(L), int(n)
        v = smooth_noise2d(self.n, scale / (self.L / self.n), rng)
        self.coef = spline_filter(v, order=3, mode="grid-wrap")

    def __call__(self, X, Y):
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        cj = (Y / self.L * self.n - 0.5).ravel()
        ci = (X / self.L * self.n - 0.5).ravel()
        v = map_coordinates(self.coef, [cj, ci], order=3, mode="grid-wrap", prefilter=False)
        return v.reshape(X.shape)


def _smoothstep(t):
    """0 below t = -1, 1 above t = 1, smooth (cubic) in between."""
    u = np.clip(0.5 * (t + 1.0), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


class GradedBands:
    """Inks laid side by side before the drips and partly blended: graded bands.

    A painter lays the inks down in broad bands and works the joins with the knife,
    so the surface grades from one ink into the next, still streaked.  Here the
    bands run across `direction`: the coordinate s = (x, y) . u + warp(x, y) (a
    smooth random warp, `warp_amp` strong over `warp_scale`, so the bands bend,
    swell and close into islands) is cut at random intervals (mean `band` times
    each ink's width factor), and the bands take the inks of `order` by a random
    walk along it (onward with probability `persist`, else back), so neighbours are
    neighbours in the ramp.  Each join blends its two inks over its own half-width,
    drawn from `blend` (m); a share `sharp` of the joins stay sharp.  The knife
    strokes laid over the bands then streak each blend into striations.

    `accents`: an optional Puddles whose ink id -1 means "the bands show here";
    the others are crisp puddles of accent inks on top.

    Finely striated stretches (off by default, which keeps the earlier layouts):
    with `fine_share` > 0, a smooth random function m(s) with correlation length
    `stretch` marks a share `fine_share` of the way across the bands as fine.
    There the bands are `fine_band` = (min, max) wide (drawn log-uniformly), walk
    the ramp with `fine_persist` (low: they alternate between neighbouring inks)
    and their joins stay sharp with probability `fine_sharp`; elsewhere the bands
    are as before, so the ground alternates between wide bands (near-monochrome
    sweeps, or gradients) and stretches of fine striations.  `blend_rel` = (a, b):
    a join blends over at least U(a, b) times the narrower band (capped at 0.45),
    so a wide band can grade all the way across.  The new draws come from
    `srng`, so the earlier stream is unchanged."""

    def __init__(self, K, L, order, band, width_factor, blend, sharp, direction_deg,
                 warp_amp, warp_scale, rng, persist=0.7, jitter=0.5, accents=None,
                 fine_share=0.0, stretch=1e-3, fine_band=(3e-5, 2e-4), fine_persist=0.3,
                 fine_sharp=0.7, blend_rel=None, srng=None):
        self.K, self.L = K, float(L)
        a = np.deg2rad(direction_deg)
        self.u = np.array([np.cos(a), np.sin(a)])
        self.warp_amp = float(warp_amp)
        self.warp = SmoothField2D(L, warp_scale, rng)
        order = [int(k) for k in order]
        n = len(order)
        lo = -1.5 * L - 6.0 * warp_amp            # every value s takes on the canvas
        hi = 2.5 * L + 6.0 * warp_amp
        pos = int(rng.integers(n))
        step = 1 if rng.uniform() < 0.5 else -1
        if fine_share > 0:                        # where the fine stretches are
            from statistics import NormalDist
            regime = Noise1D(hi - lo, stretch, srng, n=int(2 ** np.ceil(np.log2((hi - lo) / (0.1 * stretch)))))
            q = NormalDist().inv_cdf(min(max(fine_share, 1e-6), 1 - 1e-6))
            lf0, lf1 = np.log(fine_band[0]), np.log(fine_band[1])
        inks, edges, fine = [], [lo], []
        while edges[-1] < hi:
            inks.append(order[pos])
            w = band * width_factor.get(order[pos], 1.0) * float(rng.uniform(1.0 - jitter, 1.0 + jitter))
            w = max(w, 0.05 * band)
            t = 0.0
            if fine_share > 0:                    # 1 inside a fine stretch, 0 outside, soft between
                t = 1.0 / (1.0 + np.exp((float(regime(np.array(edges[-1] - lo))) - q) / 0.12))
                wf = np.exp(srng.uniform(lf0, lf1))
                w = float(np.exp((1.0 - t) * np.log(w) + t * np.log(wf)))
            if fine_share > 0 and t <= 0.5:      # a wide band ends where a fine stretch begins
                ds = min(5e-5, 0.05 * stretch)
                ss = edges[-1] + ds * np.arange(1, int(w / ds) + 1)
                if len(ss):
                    tt = 1.0 / (1.0 + np.exp((regime(ss - lo) - q) / 0.12))
                    k = int(np.argmax(tt > 0.5))
                    if tt[k] > 0.5:
                        w = max(float(ss[k] - edges[-1]), fine_band[0])
            fine.append(t > 0.5)
            edges.append(edges[-1] + w)
            if n > 1:
                if rng.uniform() > (fine_persist if fine[-1] else persist):
                    step = -step
                if not 0 <= pos + step < n:
                    step = -step
                pos += step
        self.inks = np.array(inks, int)
        self.edges = np.array(edges, float)
        widths = np.diff(self.edges)
        hw = np.zeros(len(self.edges))            # blend half-width at each join (0: sharp)
        for e in range(1, len(self.edges) - 1):
            narrow = min(widths[e - 1], widths[e])
            if rng.uniform() < (fine_sharp if fine[e - 1] and fine[e] else sharp):
                continue
            h = rng.uniform(*blend)
            if blend_rel is not None:
                h = max(h, srng.uniform(*blend_rel) * narrow)
            hw[e] = min(h, 0.45 * narrow)
        self.hw = hw
        self.accents = accents

    def coordinate(self, X, Y):
        return X * self.u[0] + Y * self.u[1] + self.warp_amp * self.warp(X, Y)

    def bands(self, X, Y):
        s = self.coordinate(X, Y)
        nb = len(self.inks)
        i = np.clip(np.searchsorted(self.edges, s, side="right") - 1, 0, nb - 1)
        e_lo, e_hi = self.edges[i], self.edges[i + 1]
        w_lo, w_hi = self.hw[i], self.hw[i + 1]
        a_lo = np.where(w_lo > 0, 1.0 - _smoothstep((s - e_lo) / np.maximum(w_lo, 1e-12)), 0.0)
        a_hi = np.where(w_hi > 0, _smoothstep((s - e_hi) / np.maximum(w_hi, 1e-12)), 0.0)
        k_mid = self.inks[i]
        k_lo = self.inks[np.maximum(i - 1, 0)]
        k_hi = self.inks[np.minimum(i + 1, nb - 1)]
        c = np.zeros((self.K,) + s.shape)
        mid = 1.0 - a_lo - a_hi
        for k in np.unique(self.inks):
            c[k] = (k_mid == k) * mid + (k_lo == k) * a_lo + (k_hi == k) * a_hi
        return c

    def __call__(self, X, Y):
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        c = self.bands(X, Y)
        if self.accents is None:
            return c
        w = self.accents.weights(X, Y)
        out = np.zeros_like(c)
        through = np.zeros(X.shape)
        for m, k in enumerate(self.accents.ids):
            if k < 0:
                through += w[m]
            else:
                out[k] += w[m]
        return out + through[None] * c


def _hash_uniforms(i, j, seed, n):
    """n uniform numbers in [0, 1) for each integer cell (i, j): a stateless hash
    (splitmix64), so the same cell always gets the same numbers wherever it is
    evaluated (grid, print, any order)."""
    i = np.asarray(i, np.int64).astype(np.uint64)
    j = np.asarray(j, np.int64).astype(np.uint64)
    s = np.uint64((int(seed) * 0x165667B19E3779F9) & 0xFFFFFFFFFFFFFFFF)
    h = (i * np.uint64(0x9E3779B97F4A7C15)) ^ (j * np.uint64(0xC2B2AE3D27D4EB4F)) ^ s
    out = []
    for _ in range(n):
        h = h + np.uint64(0x9E3779B97F4A7C15)
        z = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        out.append((z >> np.uint64(11)).astype(np.float64) / float(1 << 53))
    return out


def speck_field(X, Y, seed, cell, density, r_lo, r_hi, soft=0.35):
    """Specks (grains) at the points: 1 inside a speck, 0 outside, soft-edged.  Each
    square of side `cell` holds one speck with probability `density`, of radius
    log-uniform in [r_lo, r_hi] (r_hi < cell / 2), placed inside its square."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    i = np.floor(X / cell).astype(np.int64)
    j = np.floor(Y / cell).astype(np.int64)
    u1, u2, u3, u4 = _hash_uniforms(i, j, seed, 4)
    r = np.exp(np.log(r_lo) + u4 * (np.log(r_hi) - np.log(r_lo)))
    m = min(r_hi / cell, 0.49)
    cx = (i + m + u2 * (1.0 - 2.0 * m)) * cell
    cy = (j + m + u3 * (1.0 - 2.0 * m)) * cell
    d = np.hypot(X - cx, Y - cy)
    a = np.clip((r - d) / (soft * r) + 0.5, 0.0, 1.0)
    return np.where(u1 < density, a, 0.0)


def apply_specks(c, X, Y, sp):
    """Grains of ink sp["ink"] in the inks sp["hosts"] (a granulating pigment, or
    dried flecks stirred in): where a speck falls, that share of its host inks
    turns into the speck ink.  `sp`: ink, hosts, density, cell, r_lo, r_hi, seed,
    strength."""
    a = speck_field(X, Y, sp["seed"], sp["cell"], sp["density"], sp["r_lo"], sp["r_hi"])
    if not np.any(a):
        return c
    host = 0.0
    for k in sp["hosts"]:
        host = host + c[k]
    amt = sp.get("strength", 1.0) * a * host
    c = c * (1.0 - amt)[None]
    c[sp["ink"]] += amt
    return c


class Clouds:
    """Uneven clouds of one ink worked into the ground before the drips (a paint
    dabbed or dragged in unevenly, the way a granulating brown sits in patches).
    A smooth random field m (unit std, correlation length `scale`, plus a finer
    one `mottle` times as strong at a quarter of the scale, so the clouds are
    patchy inside) is cut at the level that leaves a share `share` of the canvas
    above it; the ink grades in over `soft` (in units of m's std) to at most
    `amount` of the mix.  With `stretch` > 1 and a ground that has a direction
    (ToneBands), m is drawn in the bands' own frame, `stretch` times longer along
    them than across, so a cloud follows the bands' bends and catches some lines
    more than their neighbours.  With `at` and `radius` (m) the clouds keep
    within a disc whose edge fades over `edge`.  Laid into the ground, the clouds are then
    carried, stretched and streaked by the knife and the flow like the rest of
    it; drawn as particles they need [[render.grains]] with the ink as host."""

    def __init__(self, L, ink, rng, share=0.5, scale=1e-3, amount=0.8, soft=1.0, mottle=0.5,
                 at=None, radius=None, edge=None, stretch=1.0):
        from scipy.special import ndtri
        self.ink = int(ink)
        self.f = SmoothField2D(L, scale, rng)
        self.mottle = float(mottle)
        self.g = SmoothField2D(L, 0.25 * scale, rng) if self.mottle > 0 else None
        self.level = float(ndtri(1.0 - float(share)))
        self.amount, self.soft = float(amount), float(soft)
        self.at = None if at is None else (float(at[0]), float(at[1]))
        self.radius = None if radius is None else float(radius)
        self.edge = float(edge) if edge is not None else (0.3 * self.radius if self.radius else None)
        self.stretch = float(stretch)

    def share(self, X, Y, frame=None):
        """The cloud ink's share of the mix at (X, Y), in [0, amount]; frame: the
        ground's (across, along) coordinates there, if it has a direction."""
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        P, Q = (X, Y) if frame is None or self.stretch == 1.0 else (frame[0], frame[1] / self.stretch)
        P, Q = np.broadcast_to(P, X.shape), np.broadcast_to(Q, X.shape)
        a = np.zeros(X.shape)
        if self.at is not None and self.radius:
            d = np.hypot(X - self.at[0], Y - self.at[1])
            inside = d < self.radius + self.edge           # the disc and its fading edge
            if not inside.any():
                return a
            fade = 1.0 - _smoothstep((d[inside] - self.radius) / max(self.edge, 1e-9))
        else:
            inside, fade = np.ones(X.shape, bool), 1.0
        p, q = P[inside], Q[inside]
        m = self.f(p, q)
        if self.g is not None:
            m = (m + self.mottle * self.g(p, q)) / np.sqrt(1.0 + self.mottle ** 2)
        a[inside] = self.amount * _smoothstep((m - self.level) / self.soft) * fade
        return a

    def __call__(self, c, X, Y, frame=None):
        a = self.share(X, Y, frame)
        if not np.any(a > 0):
            return c
        c = c * (1.0 - a)[None]
        c[self.ink] += a
        return c


class ToneBands:
    """Ground laid in fields of graded tone, some of them finely lined.

    The inks of `ramp` run from dark to light; a tone t in [0, n-1] is a mix of
    the two ramp inks either side of it (t = 2.3: 70 % ramp[2], 30 % ramp[3]), so
    a few inks give a continuum of shades.  Across `direction` (bent by a smooth
    random warp, as GradedBands) the ground is cut into fields `field` = (min,
    max) wide (log-uniform); their tones wander along the ramp (steps of std
    `field_step`, drawn so that tones are visited in proportion to
    `tone_weights`).  A share `lined_share` of the fields are finely lined: lines
    `line` = (min, max) wide (log-uniform), each a shade of its field (std
    `line_spread` about the field's tone), now and then a contrasting line
    (`contrast_rate`: a light line in a dark field, a dark one in a light field)
    or an accent ink (`accent_rate`, inks `accent_inks` with `accent_weights`).
    The other fields are calm: one tone, or a gradient between two (share
    `gradient_share`, up to `gradient_span` ramp steps), crossed by a few thin
    lines (`calm_lines` per mm).  So neighbours are mostly shades of one another,
    widths vary by a factor of ten and nothing repeats: tonal, irregular
    striations, not alternating colour bands.

    Joins: between lines, a share `line_sharp` stay sharp, the others grade over
    U(line_soft) times the narrower line; between fields over U(field_soft) (m),
    at most 0.45 of the narrower.  A share `snap` of lines take the nearest pure
    ramp ink instead of a mix.

    Within a lined field the shade wanders from line to line (AR(1) with
    coefficient `line_corr`, std `line_spread`, plus `line_jitter` per line), so
    the lines come in darker and lighter packets; their widths wander the same
    way (`width_corr`), so hairlines come in packets too.

    `plan`: explicit fields, laid from s = `plan_start` on (each a dict with w (m),
    tone = t or (t_a, t_b), lined (bool), and optional spread / contrast_rate /
    accent_rate / calm_lines overrides, or ink = an ink id for a field of one ink
    off the ramp, crossed by lines of shades about `tone`); random fields before
    and after.
    `speckle`: dark grains in the light inks (see apply_specks).
    `clouds`: Clouds laid into the ground before the specks (see Clouds).
    """

    def __init__(self, K, L, ramp, rng, direction_deg=0.0, warp_amp=0.0, warp_scale=2.5e-3,
                 field=(1e-3, 5e-3), field_step=1.2, tone_weights=None, lined_share=0.45,
                 line=(2e-5, 2.5e-4), line_spread=0.45, contrast_rate=0.08, accent_rate=0.03,
                 accent_inks=(), accent_weights=None, gradient_share=0.5, gradient_span=1.5,
                 calm_lines=0.4, line_sharp=0.35, line_soft=(0.05, 0.4), field_soft=(1e-4, 8e-4),
                 snap=0.3, line_corr=0.8, line_jitter=0.15, width_corr=0.6, plan=None, plan_start=0.0,
                 speckle=None, clouds=None):
        self.K, self.L = K, float(L)
        a = np.deg2rad(direction_deg)
        self.u = np.array([np.cos(a), np.sin(a)])
        self.warp_amp = float(warp_amp)
        self.warp = SmoothField2D(L, warp_scale, rng)
        self.ramp = np.array([int(k) for k in ramp], int)
        n = len(self.ramp)
        self.tmax = float(n - 1)
        acc_inks = [int(k) for k in accent_inks]
        if acc_inks:
            aw = np.ones(len(acc_inks)) if accent_weights is None else np.asarray(accent_weights, float)
            aw = aw / aw.sum()
        tw = np.ones(n) if tone_weights is None else np.asarray(tone_weights, float)
        pdf = lambda t: float(np.interp(t, np.arange(n), tw)) + 1e-9
        lo = -1.5 * L - 6.0 * warp_amp            # every value s takes on the canvas
        hi = 2.5 * L + 6.0 * warp_amp
        segs = []                                 # [w, t_a, t_b, accent (-1: tone), hw at the lower join]
        state = dict(t=float(rng.uniform(0, self.tmax)))

        def new_tone():
            for _ in range(20):                   # Metropolis: steps of std field_step, visits ~ tone_weights
                t = state["t"] + rng.normal(0.0, field_step)
                t = abs(t) if t < 0 else (2 * self.tmax - t if t > self.tmax else t)
                t = min(max(t, 0.0), self.tmax)
                if rng.uniform() < pdf(t) / pdf(state["t"]):
                    state["t"] = t
                    break
            return state["t"]

        def line_tone(tf, spread, crate, arate, dev=None):
            r = rng.uniform()
            if acc_inks and r < arate:
                return tf, tf, acc_inks[int(rng.choice(len(acc_inks), p=aw))]
            if r < arate + crate:                 # a contrasting line
                t = rng.uniform(0.75, 1.0) * self.tmax if tf < 0.5 * self.tmax else rng.uniform(0.0, 0.25) * self.tmax
            elif dev is None:
                t = min(max(tf + rng.normal(0.0, spread), 0.0), self.tmax)
            else:
                t = min(max(tf + dev + rng.normal(0.0, line_jitter), 0.0), self.tmax)
            if rng.uniform() < snap:
                t = float(np.round(t))
            return t, t, -1

        l0, l1 = np.log(line[0]), np.log(line[1])

        def lay_field(w, ta, tb, lined, spread, crate, arate, calm, ink=-1):
            first = len(segs)
            if ink >= 0:                          # a field of one ink, crossed by a few lines
                m = int(rng.poisson(calm * w / 1e-3))
                cuts = np.sort(rng.uniform(0.0, w, m))
                x = 0.0
                for cpos in cuts:
                    lw = float(np.exp(rng.uniform(l0, np.log(0.5 * line[1]))))
                    if cpos - x < line[0] or cpos + lw > w - line[0]:
                        continue
                    segs.append([cpos - x, ta, ta, ink, -1.0])
                    t0, t1, ak = line_tone(ta, 1.5 * spread, crate, arate)
                    segs.append([lw, t0, t1, ak, -1.0])
                    x = cpos + lw
                segs.append([w - x, ta, ta, ink, -1.0])
                segs[first][4] = -2.0
                state["t"] = ta
                return
            if lined:
                # the lines' shade drifts about the field's tone (darker and lighter
                # packets of lines), and their widths drift too (packets of hairlines)
                x = 0.0
                dev = rng.normal(0.0, spread)
                zw = rng.normal()
                while x < w - 1e-12:
                    dev = line_corr * dev + rng.normal(0.0, spread * np.sqrt(1.0 - line_corr ** 2))
                    zw = width_corr * zw + rng.normal(0.0, np.sqrt(1.0 - width_corr ** 2))
                    u = 0.5 * (1.0 + np.tanh(0.8 * zw))            # ~uniform in (0, 1)
                    lw = float(np.exp(l0 + u * (l1 - l0)))
                    if w - x - lw < line[0]:
                        lw = w - x
                    tf = ta + (tb - ta) * (x + 0.5 * lw) / w
                    t0, t1, ak = line_tone(tf, spread, crate, arate, dev)
                    segs.append([lw, t0, t1, ak, -1.0])
                    x += lw
            else:
                m = int(rng.poisson(calm * w / 1e-3))
                cuts = np.sort(rng.uniform(0.0, w, m))
                x = 0.0
                for cpos in cuts:
                    lw = float(np.exp(rng.uniform(np.log(line[0]), np.log(0.5 * line[1]))))
                    if cpos - x < line[0] or cpos + lw > w - line[0]:
                        continue
                    segs.append([cpos - x, ta + (tb - ta) * x / w, ta + (tb - ta) * cpos / w, -1, -1.0])
                    tf = ta + (tb - ta) * (cpos + 0.5 * lw) / w
                    t0, t1, ak = line_tone(tf, 1.5 * spread, crate, arate)
                    segs.append([lw, t0, t1, ak, -1.0])
                    x = cpos + lw
                segs.append([w - x, ta + (tb - ta) * x / w, tb, -1, -1.0])
            segs[first][4] = -2.0                 # marks a join between fields
            state["t"] = tb

        def random_field():
            w = float(np.exp(rng.uniform(np.log(field[0]), np.log(field[1]))))
            lined = rng.uniform() < lined_share
            ta = new_tone()
            tb = ta
            if not lined and rng.uniform() < gradient_share:
                tb = min(max(ta + rng.uniform(-gradient_span, gradient_span), 0.0), self.tmax)
            lay_field(w, ta, tb, lined, line_spread, contrast_rate, accent_rate, calm_lines)
            return w

        pos = lo
        plan = list(plan or [])
        while pos < hi:
            if plan and pos + field[1] >= plan_start:     # lay the plan from plan_start on
                if pos < plan_start - 1e-6:
                    w = plan_start - pos
                    ta = new_tone()
                    lay_field(w, ta, ta, rng.uniform() < lined_share, line_spread, contrast_rate,
                              accent_rate, calm_lines)
                    pos += w
                for f in plan:
                    tone = f["tone"]
                    ta, tb = (float(tone[0]), float(tone[1])) if np.ndim(tone) else (float(tone), float(tone))
                    lay_field(float(f["w"]), ta, tb, bool(f.get("lined", False)),
                              f.get("spread", line_spread), f.get("contrast_rate", contrast_rate),
                              f.get("accent_rate", accent_rate), f.get("calm_lines", calm_lines),
                              int(f.get("ink", -1)))
                    pos += float(f["w"])
                plan = []
                continue
            pos += random_field()
        S = np.array(segs, float)
        w = S[:, 0]
        self.edges = np.concatenate([[lo], lo + np.cumsum(w)])
        self.ta, self.tb, self.acc = S[:, 1], S[:, 2], S[:, 3].astype(int)
        hw = np.zeros(len(self.edges))            # blend half-width at each join (0: sharp)
        for e in range(1, len(segs)):
            narrow = min(w[e - 1], w[e])
            if S[e, 4] == -2.0:                   # between fields
                hw[e] = min(rng.uniform(*field_soft), 0.45 * narrow)
            elif rng.uniform() >= line_sharp:
                hw[e] = min(rng.uniform(*line_soft) * narrow, 0.45 * narrow)
        self.hw = hw
        self.speckle = speckle
        self.clouds = list(clouds or [])

    def coordinate(self, X, Y):
        return X * self.u[0] + Y * self.u[1] + self.warp_amp * self.warp(X, Y)

    def _add(self, c, wgt, t, acc):
        """c += wgt * (the ink mix of tone t, or accent ink acc where acc >= 0)."""
        tonal = acc < 0
        tt = np.clip(t, 0.0, self.tmax)
        k0 = np.clip(np.floor(tt).astype(int), 0, max(len(self.ramp) - 2, 0))
        f = tt - k0
        wt = wgt * tonal
        add_ramp(c, self.ramp, wt, k0, f)       # c[ramp[k0]] += wt * (1 - f), c[ramp[k0 + 1]] += wt * f
        if (~tonal).any():
            for a in np.unique(acc[~tonal]):
                c[a] += wgt * (acc == a)

    def __call__(self, X, Y):
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        s = self.coordinate(X, Y)
        nb = len(self.ta)
        i = np.clip(np.searchsorted(self.edges, s, side="right") - 1, 0, nb - 1)
        e_lo, e_hi = self.edges[i], self.edges[i + 1]
        w_lo, w_hi = self.hw[i], self.hw[i + 1]
        a_lo = np.where(w_lo > 0, 1.0 - _smoothstep((s - e_lo) / np.maximum(w_lo, 1e-12)), 0.0)
        a_hi = np.where(w_hi > 0, _smoothstep((s - e_hi) / np.maximum(w_hi, 1e-12)), 0.0)
        frac = np.clip((s - e_lo) / np.maximum(e_hi - e_lo, 1e-15), 0.0, 1.0)
        il, ih = np.maximum(i - 1, 0), np.minimum(i + 1, nb - 1)
        c = np.zeros((self.K,) + s.shape)
        self._add(c, 1.0 - a_lo - a_hi, self.ta[i] + (self.tb[i] - self.ta[i]) * frac, self.acc[i])
        self._add(c, a_lo, self.tb[il], self.acc[il])
        self._add(c, a_hi, self.ta[ih], self.acc[ih])
        clouds = getattr(self, "clouds", [])         # (pickles from before the clouds have none)
        if clouds:
            frame = (s, Y * self.u[0] - X * self.u[1])   # across (warped, as the bands) and along
            for cl in clouds:
                c = cl(c, X, Y, frame)
        if self.speckle:
            c = apply_specks(c, X, Y, self.speckle)
        return c


class Stir:
    """The ground stirred as it was laid (worked with the knife, tilted, poured
    over): a smooth random area-preserving flow, so stripes bend, fold, thin out
    where the flow stretches them and crowd where it converges, as in marbling.

    Stream function psi: smooth random field (periodic, correlation scale
    `scale`); velocity (dpsi/dy, -dpsi/dx), scaled so the fastest point moves
    `amplitude` over the stir.  The inverse map is traced back through the flow
    (RK4) from a grid of n x n points and held as cubic-spline coefficients, so it
    is evaluated anywhere at the cost of one interpolation.  The same at every
    depth (the ground was laid this way)."""

    def __init__(self, L, amplitude, scale, rng, n=512, steps=32):
        from scipy.ndimage import spline_filter
        self.L, self.n = float(L), int(n)
        psi = smooth_noise2d(self.n, scale / (self.L / self.n), rng)
        k = 2 * np.pi * np.fft.fftfreq(self.n, d=self.L / self.n)
        P = np.fft.fft2(psi)
        u = np.real(np.fft.ifft2(1j * k[:, None] * P))       # d psi / dy (rows are y)
        v = np.real(np.fft.ifft2(-1j * k[None, :] * P))      # -d psi / dx
        sc = amplitude / max(float(np.hypot(u, v).max()), 1e-30)
        cu = spline_filter(u * sc, order=3, mode="grid-wrap")
        cv = spline_filter(v * sc, order=3, mode="grid-wrap")
        x = (np.arange(self.n) + 0.5) * self.L / self.n
        X0, Y0 = np.meshgrid(x, x)

        def vel(xx, yy):
            cj = (yy / self.L * self.n - 0.5).ravel()
            ci = (xx / self.L * self.n - 0.5).ravel()
            a = map_coordinates(cu, [cj, ci], order=3, mode="grid-wrap", prefilter=False)
            b = map_coordinates(cv, [cj, ci], order=3, mode="grid-wrap", prefilter=False)
            return -a.reshape(xx.shape), -b.reshape(xx.shape)      # backwards in time

        xs, ys = X0.copy(), Y0.copy()
        dt = 1.0 / steps
        for _ in range(steps):
            k1 = vel(xs, ys)
            k2 = vel(xs + 0.5 * dt * k1[0], ys + 0.5 * dt * k1[1])
            k3 = vel(xs + 0.5 * dt * k2[0], ys + 0.5 * dt * k2[1])
            k4 = vel(xs + dt * k3[0], ys + dt * k3[1])
            xs = xs + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            ys = ys + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        self.cx = spline_filter(xs - X0, order=3, mode="grid-wrap")
        self.cy = spline_filter(ys - Y0, order=3, mode="grid-wrap")

    def inverse(self, X, Y, zeta):
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        cj = (Y / self.L * self.n - 0.5).ravel()
        ci = (X / self.L * self.n - 0.5).ravel()
        dX = map_coordinates(self.cx, [cj, ci], order=3, mode="grid-wrap", prefilter=False)
        dY = map_coordinates(self.cy, [cj, ci], order=3, mode="grid-wrap", prefilter=False)
        return X + dX.reshape(X.shape), Y + dY.reshape(Y.shape)

    def ridge(self, X, Y):
        return np.zeros_like(np.asarray(X, float))


class KnifeStroke:
    """Lane-varying shear displacement along `direction`, growing as zeta**alpha."""

    def __init__(self, direction_deg, amplitude, lane_scale, L, rng, alpha=1.5,
                 center=None, width=None, lane_contrast=0.6, hairline_scale=None,
                 hairline_contrast=0.0, hairline_rng=None):
        a = np.deg2rad(direction_deg)
        self.u = np.array([np.cos(a), np.sin(a)])
        self.nrm = np.array([-np.sin(a), np.cos(a)])
        self.A = amplitude
        self.alpha = alpha
        self.lanes = Noise1D(4 * L, lane_scale, rng)
        self.contrast = lane_contrast
        self.center = np.array([L / 2, L / 2]) if center is None else np.asarray(center)
        self.width = width
        # hairlines: much finer lanes on top (a knife edge is nicked and the paint on it
        # is itself streaked); drawn from their own stream so other draws are unchanged
        self.hairline_contrast = float(hairline_contrast)
        if self.hairline_contrast > 0:
            n = int(2 ** np.ceil(np.log2(4 * L / (0.25 * hairline_scale))))
            self.hairlines = Noise1D(4 * L, hairline_scale, hairline_rng, n=n)

    def amplitude(self, X, Y, hairlines=True):
        s = (X - self.center[0]) * self.nrm[0] + (Y - self.center[1]) * self.nrm[1]
        v = 1.0 + self.contrast * self.lanes(s + 2 * 1e-3)
        if hairlines and getattr(self, "hairline_contrast", 0.0) > 0:
            v = v + self.hairline_contrast * self.hairlines(s + 2 * 1e-3)
        A = self.A * np.clip(v, 0.0, None)
        if self.width is not None:
            A *= 1.0 / (1.0 + np.exp((np.abs(s) - 0.5 * self.width) / (0.05 * self.width)))
        return A, s

    def inverse(self, X, Y, zeta):
        A, _ = self.amplitude(X, Y)
        disp = A * zeta ** self.alpha
        return X - self.u[0] * disp, Y - self.u[1] * disp

    def ridge(self, X, Y):
        """Relative relief left by the stroke (lanes that moved more pile up more;
        hairlines level out at once, so they leave none)."""
        A, _ = self.amplitude(X, Y, hairlines=False)
        return A / (self.A + 1e-30) - 1.0


class CombStroke:
    """Marbling comb: parallel tines dragged along `direction`.

    Each tine moves ink by A * lam / (d + lam), d = distance to the tine
    (the tine-line formula of Lu, Jaffer et al.); tines are `spacing` apart.
    Displacement grows with height in the film as zeta**alpha.  Area preserving
    and exactly invertible (a shear), like KnifeStroke."""

    def __init__(self, direction_deg, amplitude, spacing, sharpness, L, alpha=1.0,
                 center=None, offset=0.0, width=None):
        a = np.deg2rad(direction_deg)
        self.u = np.array([np.cos(a), np.sin(a)])
        self.nrm = np.array([-np.sin(a), np.cos(a)])
        self.A, self.sp, self.lam, self.alpha = amplitude, spacing, sharpness, alpha
        self.center = np.array([L / 2, L / 2]) if center is None else np.asarray(center)
        self.offset = offset
        self.width = width

    def _amp(self, X, Y):
        s = (X - self.center[0]) * self.nrm[0] + (Y - self.center[1]) * self.nrm[1]
        d = np.abs(np.mod(s - self.offset + 0.5 * self.sp, self.sp) - 0.5 * self.sp)
        A = self.A * self.lam / (d + self.lam)
        if self.width is not None:
            A = A / (1.0 + np.exp((np.abs(s) - 0.5 * self.width) / (0.05 * self.width)))
        return A

    def inverse(self, X, Y, zeta):
        disp = self._amp(X, Y) * zeta ** self.alpha
        return X - self.u[0] * disp, Y - self.u[1] * disp

    def ridge(self, X, Y):
        return 0.5 * (self._amp(X, Y) / (self.A + 1e-30) - 0.5)


class Swirl:
    """Stirring twirl: rotation about `center` by angle(r) = turn * exp(-(r/R)^2),
    growing with height in the film as zeta**alpha.  A rotation whose angle depends
    only on r is area preserving and exactly invertible."""

    def __init__(self, center, radius, angle_deg, alpha=1.0):
        self.c = np.asarray(center, float)
        self.R = radius
        self.ang = np.deg2rad(angle_deg)
        self.alpha = alpha

    def inverse(self, X, Y, zeta):
        xr, yr = X - self.c[0], Y - self.c[1]
        th = -self.ang * np.exp(-(xr ** 2 + yr ** 2) / self.R ** 2) * zeta ** self.alpha
        ct, st = np.cos(th), np.sin(th)
        return self.c[0] + xr * ct - yr * st, self.c[1] + xr * st + yr * ct

    def ridge(self, X, Y):
        return np.zeros_like(X)


class Slide:
    """A landed drop's sideways momentum.  Its puddle (radius a) skids `dist`
    along `direction_deg`; the film around it is pushed aside ahead of it and
    closes in behind, as round a disc moving through a Hele-Shaw cell: solid
    translation inside, potential dipole flow outside,

        u = (a/r)^2 (2 (e.rhat) rhat - e)    per unit of travel.

    The displacement grows with height in the film as zeta**alpha (the substrate
    holds the bottom; alpha = 1 is a Couette profile), so each sigma layer sees
    the disc move its own distance.  The flow map is composed from many short
    steps of the moving disc and applied with one interpolation, so a long skid
    does not blur the ink more than a short one."""

    def __init__(self, center, radius, dist, direction_deg, alpha=1.0, step=0.15):
        self.c = np.asarray(center, float)
        self.a = float(radius)
        self.dist = float(dist)
        th = np.deg2rad(direction_deg)
        self.e = np.array([np.cos(th), np.sin(th)])
        self.alpha = alpha
        self.n = max(1, int(np.ceil(self.dist / (step * self.a))))

    def _disp(self, X, Y, cx, cy, ds):
        xr, yr = X - cx, Y - cy
        r2 = np.maximum(xr * xr + yr * yr, 1e-30)
        inside = r2 <= self.a * self.a
        ex, ey = self.e
        er = (ex * xr + ey * yr) / r2                 # (e.r) / r^2
        q = np.where(inside, 0.0, self.a * self.a / r2)
        ux = np.where(inside, ex, 2.0 * q * er * xr - q * ex)
        uy = np.where(inside, ey, 2.0 * q * er * yr - q * ey)
        return ds * ux, ds * uy

    def inverse(self, X, Y, zeta):
        travel = self.dist * zeta ** self.alpha        # how far the disc moves at this height
        ds = travel / self.n
        xs, ys = np.array(X, float), np.array(Y, float)
        for k in range(self.n - 1, -1, -1):            # trace back through the steps
            cx = self.c[0] + (k + 0.5) * ds * self.e[0]
            cy = self.c[1] + (k + 0.5) * ds * self.e[1]
            dxh, dyh = self._disp(xs, ys, cx, cy, 0.5 * ds)
            dxm, dym = self._disp(xs - dxh, ys - dyh, cx, cy, ds)   # midpoint rule
            xs, ys = xs - dxm, ys - dym
        return xs, ys

    def ridge(self, X, Y):
        return np.zeros_like(X)


def slide_distance(U, D, V, spread, mu, rho, h_under, cap=3.0):
    """How far the top of a drop's puddle skids when the drop lands with
    sideways speed U (m/s).  During the impact (time ~ D / V) the drop keeps its
    sideways speed; afterwards friction on the substrate stops the puddle within
    the viscous time rho * h_d * H / mu (a Couette profile in a puddle of
    thickness h_d over a film h_under; the top moves twice the mean).  Capped at
    `cap` drop diameters: thinner inks would splash sideways rather than skid."""
    h_d = D / (6.0 * spread ** 2)                      # mean puddle thickness (deposit_drop)
    H = h_d + h_under
    return min(U * (D / V + rho * h_d * H / mu), cap * D)


def apply_tool(sim, tool):
    """Drag a tool (KnifeStroke, CombStroke, Swirl, Slide) through the wet film mid-run.

    Each sigma layer is moved with its own depth-dependent displacement; film
    thickness and the drying factor move with the mid-depth displacement.  Linear
    interpolation, so each pass blurs colour edges by about half a cell (the
    material maps, if the sim carries them, move the same way)."""
    X, Y = sim.grid()
    dx, Lz = sim.dx, sim.Lz
    V0 = sim.h.sum()
    Xs, Ys = tool.inverse(X, Y, 0.5)
    coords = np.array([Ys / dx - 0.5, Xs / dx - 0.5])
    h = map_coordinates(sim.h, coords, order=1, mode="nearest")
    sim.h = np.maximum(h * (V0 / h.sum()), sim.h_floor)
    if hasattr(sim, "z"):
        sim.z = np.maximum(map_coordinates(sim.z, coords, order=1, mode="nearest"), 1.0)
    c = np.empty_like(sim.c)
    per_layer = []
    for l in range(Lz):
        Xs, Ys = tool.inverse(X, Y, (l + 0.5) / Lz)
        coords = np.array([Ys / dx - 0.5, Xs / dx - 0.5])
        per_layer.append(coords)
        for k in range(sim.K):
            c[k, l] = map_coordinates(sim.c[k, l], coords, order=1, mode="nearest")
    c = np.clip(c, 0.0, None)
    sim.c = c / np.maximum(c.sum(0, keepdims=True), 1e-12)
    if getattr(sim, "body", None) is not None:      # drip paint moves with the rest
        b = np.empty_like(sim.body)
        for l in range(Lz):
            b[0, l] = map_coordinates(sim.body[0, l], per_layer[l], order=1, mode="nearest")
        sim.body = np.clip(b, 0.0, 1.0)
    if getattr(sim, "maps", None) is not None:
        sim.maps.remap(per_layer)


def fall_speed(height):
    """Impact speed of a drip falling `height` metres (drag neglected)."""
    return float(np.sqrt(2.0 * 9.81 * height))


def impact_spread(D, V, rho, mu, sigma, ref_mu=1.8e-3, ref_spread=1.6):
    """Post-impact puddle radius / D for a drop of viscosity mu.

    Scales the Basilisk-calibrated value (ref_spread at ref_mu) by the ratio of
    maximum-spreading factors from the Laan et al. (2014) interpolation
    beta = Re^(1/5) P^(1/2) / (1.24 + P^(1/2)),  P = We Re^(-2/5)."""
    def beta(m):
        We = rho * V * V * D / sigma
        Re = rho * V * D / m
        P = We * Re ** -0.4
        return Re ** 0.2 * np.sqrt(P) / (1.24 + np.sqrt(P))
    return ref_spread * beta(mu) / beta(ref_mu)


def build_base_film(sim, puddles, strokes, h0, rng, ridge=0.18, roughness=0.03):
    """Initialise sim.h and sim.c from puddles dragged by knife strokes."""
    X, Y = sim.grid()
    Lz = sim.Lz
    sub = [(-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)]   # 2x2 supersampling
    for l in range(Lz):
        zeta = (l + 0.5) / Lz
        acc = 0.0
        for ox, oy in sub:
            Xs, Ys = X + ox * sim.dx, Y + oy * sim.dx
            for st in reversed(strokes):
                Xs, Ys = st.inverse(Xs, Ys, zeta)
            acc = acc + puddles(Xs, Ys)
        sim.c[:, l] = acc / len(sub)
    lane = np.zeros_like(X)
    for st in strokes:
        lane += st.ridge(X, Y)
    lane /= max(len(strokes), 1)
    h = h0 * (1.0 + ridge * np.tanh(lane) + roughness * smooth_noise2d(sim.N, 3.0, rng))
    sim.h = np.maximum(h, 0.3 * h0)


class SolidDrop:
    """A drop of a single ink (e.g. flow aid)."""

    def __init__(self, K, k):
        self.K, self.k = K, k

    def __call__(self, xr, yr, zeta=None):
        c = np.zeros((self.K,) + np.shape(xr))
        c[self.k] = 1.0
        return c


class StripedDrop:
    """Composition of a drip that came off a knife carrying several inks.

    Stripes of the given inks (with relative widths) across the drop, slightly
    sheared with depth and twisted by an impact swirl near the centre.
    """

    def __init__(self, K, inks_seq, widths, angle_deg, R, rng, swirl=1.2, shear=0.25,
                 wobble=0.15):
        self.K = K
        self.seq = list(inks_seq)
        w = np.asarray(widths, float)
        self.edges = np.concatenate([[0.0], np.cumsum(w / w.sum())])
        self.angle = np.deg2rad(angle_deg)
        self.R = R
        self.swirl = swirl
        self.shear = shear
        self.wob = Noise1D(4 * R, 0.25 * R, rng)
        self.wobble = wobble

    def __call__(self, xr, yr, zeta):
        r2 = xr ** 2 + yr ** 2
        rot = self.angle + self.swirl * np.exp(-r2 / (0.5 * self.R) ** 2)
        s = xr * np.cos(rot) + yr * np.sin(rot)
        tvec = -xr * np.sin(rot) + yr * np.cos(rot)
        s = s + self.wobble * self.R * self.wob(tvec + 2 * self.R) + self.shear * self.R * (zeta - 0.5)
        u = np.clip((s / (2 * self.R)) + 0.5, 0.0, 1.0 - 1e-9)   # 0..1 across the drop
        idx = np.searchsorted(self.edges, u, side="right") - 1
        c = np.zeros((self.K,) + np.shape(xr))
        for m, k in enumerate(self.seq):
            c[k] += (idx == m)
        return c


def knife_load(inks, weights, rng, broad=(2, 3), broad_inks=None, broad_share=(0.45, 0.75),
               thin=(8, 20), thin_sigma=0.9, streaks=0.6, fade=0.0, fade_inks=None, broad_widths=None,
               fade_only=None, zone_widths=None):
    """The stripes round a fanned drip as the knife carried them: a few broad
    sectors of one ink each (`broad` = (min, max) of them, or the inks
    `broad_inks`), together `broad_share` of the way round, each followed by a
    streaky zone of thin stripes (`thin` = (min, max) in all, widths log-normal
    with std `thin_sigma`), inks drawn by `weights`, never the same twice in a
    row.  The broad sectors carry ~Poisson(`streaks`) hairlines each, and a share
    `fade` of them shade into another ink (one of `fade_inks`, default the pool)
    across part of their width, as paint partly mixed on the knife.  Nothing
    repeats: no stripe sequence comes round again.  Returns (inks, widths, main,
    fades), widths as fractions of the way round; fades[m] is None or (ink,
    start, direction, depth) for segment m."""
    pool = [int(k) for k in inks]
    p = np.asarray(weights, float)
    p = p / p.sum()
    if broad_inks is not None:
        b_inks = [int(k) for k in broad_inks]
    else:
        nb = int(rng.integers(broad[0], broad[1] + 1))
        b_inks = [int(k) for k in rng.choice(pool, size=min(nb, len(pool)), replace=False, p=p)]
    nb = len(b_inks)
    share = float(rng.uniform(*broad_share)) if np.ndim(broad_share) else float(broad_share)
    bw = rng.dirichlet(np.full(nb, 2.0)) * share
    if broad_widths is not None:                  # the split between broad sectors, as given
        bw = np.asarray(broad_widths, float) / np.sum(broad_widths) * share
    zones = rng.dirichlet(np.full(nb, 1.2)) * (1.0 - share)
    if zone_widths is not None:                   # how the streaky stripes split between the zones
        zones = np.asarray(zone_widths, float) / np.sum(zone_widths) * (1.0 - share)
    nt = int(rng.integers(thin[0], thin[1] + 1))
    seq, w, main, fades = [], [], [], []
    fpool = pool if fade_inks is None else [int(k) for k in fade_inks]

    def draw(avoid):
        q = np.array([0.0 if k in avoid else pk for k, pk in zip(pool, p)])
        if q.sum() <= 0:
            q = np.ones(len(pool))
        return int(pool[int(rng.choice(len(pool), p=q / q.sum()))])

    for b in range(nb):
        nxt = b_inks[(b + 1) % nb]
        fd = None
        if fade > 0 and rng.uniform() < fade and (fade_only is None or b_inks[b] in fade_only):
            cand = [k for k in fpool if k != b_inks[b]] or fpool
            fd = (int(cand[int(rng.integers(len(cand)))]), float(rng.uniform(0.2, 0.6)),
                  1 if rng.uniform() < 0.5 else -1, float(rng.uniform(0.5, 1.0)))
        n_h = int(rng.poisson(streaks))           # hairlines in the broad sector
        cuts = np.diff(np.concatenate([[0.0], np.sort(rng.uniform(0, 1, n_h)), [1.0]]))
        for m, part in enumerate(cuts):
            seq.append(b_inks[b])
            w.append(bw[b] * part)
            main.append(True)
            fades.append(None if fd is None else (fd, float(np.sum(cuts[:m])), float(part)))
            if m < n_h:
                seq.append(draw({b_inks[b]}))
                w.append(bw[b] * rng.uniform(0.01, 0.04))
                main.append(False)
                fades.append(None)
        m = max(1, int(round(nt * zones[b] / max(1.0 - share, 1e-9))))
        tw = np.exp(rng.normal(0.0, thin_sigma, m))
        tw = tw / tw.sum() * zones[b]
        prev = b_inks[b]
        for j in range(m):
            k = draw({prev, nxt} if j == m - 1 else {prev})
            seq.append(k)
            w.append(tw[j])
            main.append(True)
            fades.append(None)
            prev = k
    return seq, w, main, fades


class FanDrop:
    """Composition of a drip whose stripes fan out from one point (its tail).

    As a drip pinches off the knife, its neck stretches the colour boundaries on
    its surface along the drip, so they converge on the tail; seen from above
    after landing, they are rays meeting at the point where the tail came down,
    often off-centre.  The knife's stripes (inks with relative widths) are laid
    around that apex `repeats` times; the rays curve by `twist` radians over one
    drop radius and wander a little.  `streaks`: on average this many hairlines of
    the drip's other inks inside each stripe (a knife's paint is itself streaked),
    each 2-10 % of its stripe wide.  `blend`: the share of joins between stripes
    that were already partly blended on the knife; each such join grades over a
    half-width drawn from `blend_width` (a fraction of the narrower stripe).
    """

    def __init__(self, K, inks_seq, widths, R, rng, apex=0.3, apex_deg=0.0, twist=0.5,
                 repeats=2, phase=0.0, wobble=0.12, shear=0.15, streaks=0.0, blend=0.0,
                 blend_width=(0.15, 0.45), load=None, speckle=None):
        self.K = K
        pool = list(dict.fromkeys(int(k) for k in inks_seq))
        fades = None
        if load is not None:                       # the knife's load: broad sectors and streaky ones
            seq, w, main, fades = knife_load(inks_seq, widths, rng, **load)
            w = np.asarray(w, float)
        else:
            seq = list(inks_seq) * int(repeats)
            w = np.asarray(list(widths) * int(repeats), float) * rng.uniform(0.7, 1.3, len(seq))
            main = [True] * len(seq)
        if load is None and streaks > 0 and len(pool) > 1:
            seq2, w2, main2 = [], [], []
            for k, wk in zip(seq, w):
                n = int(rng.poisson(streaks))
                cuts = np.diff(np.concatenate([[0.0], np.sort(rng.uniform(0, 1, n)), [1.0]]))
                for m, part in enumerate(cuts):
                    seq2.append(k)
                    w2.append(wk * part)
                    main2.append(True)
                    if m < n:
                        seq2.append(int(rng.choice([q for q in pool if q != k])))
                        w2.append(wk * rng.uniform(0.02, 0.10))
                        main2.append(False)
            seq, w, main = seq2, np.asarray(w2), main2
        self.seq = seq
        self.edges = np.concatenate([[0.0], np.cumsum(w / w.sum())])
        a = np.deg2rad(apex_deg)
        self.ax, self.ay = apex * R * np.cos(a), apex * R * np.sin(a)
        self.R, self.twist, self.phase = R, twist, phase
        self.wob = Noise1D(4 * R, 0.3 * R, rng)
        self.wobble, self.shear = wobble, shear
        self.blend_hw = None                       # (drawn last: other draws stay as they were)
        if blend > 0:
            frac = np.diff(self.edges)
            nseg = len(seq)
            hw = np.zeros(nseg)                    # half-width of the join before each segment
            for m in range(nseg):
                p = (m - 1) % nseg
                if main[m] and main[p] and seq[m] != seq[p] and rng.uniform() < blend:
                    hw[m] = min(rng.uniform(*blend_width), 0.45) * min(frac[m], frac[p])
            self.blend_hw = hw
        self.speckle = speckle
        self.fades = fades if fades is not None and any(f is not None for f in fades) else None

    def __call__(self, xr, yr, zeta):
        c = self._stripes(xr, yr, zeta)
        if getattr(self, "fades", None) is not None:
            c = self._fade(c, xr, yr, zeta)
        sp = getattr(self, "speckle", None)
        return c if not sp else apply_specks(c, xr, yr, sp)

    def _u(self, xr, yr, zeta):
        xa, ya = xr - self.ax, yr - self.ay
        rho = np.sqrt(xa ** 2 + ya ** 2)
        phi = np.arctan2(ya, xa) + self.phase + self.twist * rho / self.R \
            + self.wobble * self.wob(rho + 2 * self.R) + self.shear * (zeta - 0.5)
        return np.mod(phi / (2 * np.pi), 1.0)

    def _fade(self, c, xr, yr, zeta):
        """Broad sectors shading into another ink across part of their width."""
        u = self._u(xr, yr, zeta)
        nseg = len(self.seq)
        idx = np.clip(np.searchsorted(self.edges, u, side="right") - 1, 0, nseg - 1)
        for m, f in enumerate(self.fades):
            if f is None:
                continue
            (kb, start, sgn, depth), off, part = f
            sel = idx == m
            if not sel.any():
                continue
            # position across the whole sector (hairlines split it into parts)
            v = off + part * (u[sel] - self.edges[m]) / max(self.edges[m + 1] - self.edges[m], 1e-12)
            v = v if sgn > 0 else 1.0 - v
            g = depth * _smoothstep(2.0 * np.clip((v - start) / max(1.0 - start, 1e-6), 0.0, 1.0) - 1.0)
            ka = self.seq[m]
            amt = g * c[ka][sel]
            c[ka][sel] -= amt
            c[kb][sel] += amt
        return c

    def _stripes(self, xr, yr, zeta):
        xa, ya = xr - self.ax, yr - self.ay
        rho = np.sqrt(xa ** 2 + ya ** 2)
        phi = np.arctan2(ya, xa) + self.phase + self.twist * rho / self.R \
            + self.wobble * self.wob(rho + 2 * self.R) + self.shear * (zeta - 0.5)
        u = np.mod(phi / (2 * np.pi), 1.0)
        nseg = len(self.seq)
        idx = np.clip(np.searchsorted(self.edges, u, side="right") - 1, 0, nseg - 1)
        c = np.zeros((self.K,) + np.shape(xr))
        hw = getattr(self, "blend_hw", None)
        if hw is None:
            for m, k in enumerate(self.seq):
                c[k] += (idx == m)
            return c
        seq = np.asarray(self.seq)
        w_lo, w_hi = hw[idx], hw[(idx + 1) % nseg]
        a_lo = np.where(w_lo > 0, 1.0 - _smoothstep((u - self.edges[idx]) / np.maximum(w_lo, 1e-12)), 0.0)
        a_hi = np.where(w_hi > 0, _smoothstep((u - self.edges[idx + 1]) / np.maximum(w_hi, 1e-12)), 0.0)
        k_mid, k_lo, k_hi = seq[idx], seq[(idx - 1) % nseg], seq[(idx + 1) % nseg]
        for k in np.unique(seq):
            c[k] = (k_mid == k) * (1.0 - a_lo - a_hi) + (k_lo == k) * a_lo + (k_hi == k) * a_hi
        return c


def _angular_noise(rng, mmin=8, mmax=22):
    """Smooth random function of angle with crown-finger-like lobes, unit std."""
    ms = np.arange(mmin, mmax + 1)
    amp = rng.standard_normal(ms.size)
    ph = rng.uniform(0, 2 * np.pi, ms.size)

    def f(theta):
        v = sum(a * np.cos(m * theta + p) for a, m, p in zip(amp, ms, ph))
        return v / np.sqrt(0.5 * (amp ** 2).sum())
    return f


def deposit_drop(sim, x0, y0, D, comp_fn, spread=1.6, push=0.85, residual=0.15,
                 crown=0.06, rng=None, n_sub=4, max_crater=None, n_xy=1, track=True, body=0.0, shape=None,
                 pattern=None, whole=None):
    """Instantaneously deposit a drip (diameter D) centred at (x0, y0), in the state
    the Basilisk impact runs show ~15-20 ms after impact: drop ink spread into a thin,
    flat puddle of radius R = spread * D lying on top of a thin residual layer of the
    original film; the rest of the film pushed outward (area-preserving marbling map).
    `crown` adds a lobed (finger-like) perturbation to the crater/puddle edges.
    `max_crater`: if given, the film pushed out may be at most this many times the
    drop's own volume (a small drop can't dig a crater bigger than itself); the
    crater shrinks to fit.  Big drips on a thin film never reach the limit.
    `n_xy`: the drop's pattern is averaged over n_xy x n_xy points per cell (for
    patterns finer than the grid).  If the sim carries material maps, they are
    pushed and stacked the same way and, with `track`, the drop's ink becomes a new
    label whose pattern is comp_fn (flow aid is not tracked: the colour gives it).
    If the sim carries drip paint (sim.body), the drop's own ink counts `body`
    of it (1: a drip's heavier paint, 0: flow aid).
    `shape`: thickness (x, y) -> m of the deposit about its centre, in place of the
    flat puddle; it is scaled to the drop's volume (see inksim/formation.py).
    `push` = 0 lays the paint on the film without pushing any aside.
    `pattern`: the drop's pattern for the material maps, if it isn't comp_fn (painted
    pieces: the flow carries one ink, the maps all the colours).
    `whole`: volume under `shape` (m3).  With it, what lands past the canvas's edge is lost;
    without it, a drop across the edge keeps all its volume inside (rounds 1 to 12).
    """
    rng = np.random.default_rng() if rng is None else rng
    X, Y = sim.grid()
    dx, Lz = sim.dx, sim.Lz
    V = np.pi * D ** 3 / 6.0
    xr, yr = X - x0, Y - y0
    r2 = xr ** 2 + yr ** 2
    theta = np.arctan2(yr, xr)
    nz = _angular_noise(rng)(theta)
    R = spread * D * (1.0 + crown * nz)
    Rp = push * spread * D * (1.0 + 1.5 * crown * nz)
    if max_crater is not None:
        V_push = (1.0 - residual) * float(sim.h[r2 < Rp ** 2].sum()) * dx * dx
        if V_push > max_crater * V:
            Rp = Rp * np.sqrt(max_crater * V / V_push)
    # 1) push the existing film outward (area preserving), leaving a residual layer
    src2 = r2 - Rp ** 2
    outside = src2 > 0
    scale = np.sqrt(np.clip(src2, 0.0, None) / np.maximum(r2, 1e-30))
    xs = x0 + xr * scale
    ys = y0 + yr * scale
    coords = np.array([ys / dx - 0.5, xs / dx - 0.5])
    h_push = map_coordinates(sim.h, coords, order=1, mode="nearest")
    src_r2 = (xs - x0) ** 2 + (ys - y0) ** 2
    h_push *= np.where(src_r2 < Rp ** 2, 1.0 - residual, 1.0)     # part stays behind
    h_film = np.where(outside, h_push, residual * sim.h)
    z_film = None
    if hasattr(sim, "z"):
        z_film = np.where(outside, map_coordinates(sim.z, coords, order=1, mode="nearest"), sim.z)
    c_film = np.empty_like(sim.c)
    for k in range(sim.K):
        for l in range(Lz):
            pushed = map_coordinates(sim.c[k, l], coords, order=1, mode="nearest")
            c_film[k, l] = np.where(outside, pushed, sim.c[k, l])
    B = getattr(sim, "body", None)
    b_film = None
    if B is not None:
        b_film = np.empty_like(B)
        for l in range(Lz):
            b_film[0, l] = np.where(outside, map_coordinates(B[0, l], coords, order=1, mode="nearest"), B[0, l])
    maps = getattr(sim, "maps", None)
    if maps is not None and push > 0:
        maps.remap(coords, keep=~outside)
    # 2) the drop's own ink: a flat puddle (parabolic, volume V)
    Rm = spread * D
    H = 2.0 * V / (np.pi * Rm ** 2)
    if shape is None:
        h_drop = np.where(r2 < R ** 2, H * (1.0 - r2 / R ** 2), 0.0)
    else:                                                          # a blob with a shape of its own,
        q = (np.arange(4) + 0.5) / 4 - 0.5                         # averaged over each cell
        h_drop = sum(shape(xr + a * dx, yr + b * dx) for a in q for b in q) / 16.0
        H = float(h_drop.max())
    h_drop *= V / max(whole or h_drop.sum() * dx * dx, 1e-30)      # exact volume
    h_new = np.maximum(h_film + h_drop, sim.h_floor)
    a = h_film / h_new
    # 3) remap columns: film at the bottom (fraction a), drop ink on top.  Only columns
    #    holding drop ink change (elsewhere a = 1 and the film keeps its layers).
    c_new = c_film
    fp = a < 1.0 - 1e-12
    if fp.any():
        rows = np.nonzero(fp.any(1))[0]
        cols = np.nonzero(fp.any(0))[0]
        F = (int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1)
        S = (slice(F[0], F[1]), slice(F[2], F[3]))
        af, xf, yf = a[S], xr[S], yr[S]
        cf = c_film[:, :, S[0], S[1]]
        acc = np.zeros_like(cf)
        if b_film is not None:
            bfl = b_film[:, :, S[0], S[1]]
            acc_b = np.zeros_like(bfl)
        offs = ((np.arange(n_xy) + 0.5) / n_xy - 0.5) * dx
        sub = []
        for l in range(Lz):
            for s in range(n_sub):
                zeta = (l + (s + 0.5) / n_sub) / Lz
                in_film = zeta < af
                lf = np.clip(np.floor(zeta / np.maximum(af, 1e-12) * Lz).astype(int), 0, Lz - 1)
                film_part = np.take_along_axis(cf, lf[None, None], axis=1)[:, 0]
                zd = np.clip((zeta - af) / np.maximum(1.0 - af, 1e-12), 0.0, 1.0)
                drop_part = 0.0
                for oy in offs:
                    for ox in offs:
                        drop_part = drop_part + comp_fn(xf + ox, yf + oy, zd)
                drop_part = drop_part / (n_xy * n_xy)
                acc[:, l] += np.where(in_film[None], film_part, drop_part)
                if b_film is not None:
                    acc_b[:, l] += np.where(in_film[None], np.take_along_axis(bfl, lf[None, None], axis=1)[:, 0],
                                            body)
                sub.append((l, in_film, lf.astype(np.int8), zd))
            acc[:, l] /= n_sub
            if b_film is not None:
                acc_b[:, l] /= n_sub
        c_new = c_film.copy()
        c_new[:, :, S[0], S[1]] = acc
        if b_film is not None:
            b_film[:, :, S[0], S[1]] = acc_b
        if maps is not None:
            maps.land(F, sub, n_sub, xf, yf, pattern=(pattern or comp_fn) if track else None,
                      info=dict(x0=float(x0), y0=float(y0), D=float(D), R=float(Rm), H=float(H)))
    c_new = np.clip(c_new, 0.0, None)
    c_new /= np.maximum(c_new.sum(0, keepdims=True), 1e-12)
    if z_film is not None:
        sim.z = np.maximum((h_film * z_film + h_drop) / h_new, 1.0)   # fresh drop ink: z = 1
    sim.h = h_new
    sim.c = c_new
    if b_film is not None:
        sim.body = np.clip(b_film, 0.0, 1.0)
    return V


# ----------------------------------------------------------------------------
# beads: drops that land on ink that has skinned over
# ----------------------------------------------------------------------------


def bead_footprint(D, theta):
    """Contact radius of a drop of diameter D sitting as a spherical cap with
    contact angle theta (rad) on a surface it cannot flow into."""
    V = np.pi * D ** 3 / 6.0
    ct, st = np.cos(theta), np.sin(theta)
    f = (2.0 - 3.0 * ct + ct ** 3) / st ** 3          # V = pi/3 a^3 f(theta)
    return float((3.0 * V / (np.pi * f)) ** (1.0 / 3.0))


class Beads:
    """Drops that came down where the ink had skinned over: they stay as domes
    (spherical caps) on top instead of joining the film.  Clear ones (water) are
    small lenses; ink ones keep their drip's colours.  They do not flow, and their
    evaporation is not followed (the moment shown is soon after they land).

    Each row: x, y (m), contact radius a (m), contact angle (rad), label (the
    drip's pattern in the material maps, -1 if none), landing time (s); comp is
    the bead's mean ink fractions (all zero for a clear bead)."""

    def __init__(self, K):
        self.K = K
        self.rows = []
        self.comp = []

    def __len__(self):
        return len(self.rows)

    def add(self, x, y, a, theta, label, comp, t):
        self.rows.append((float(x), float(y), float(a), float(theta), float(label), float(t)))
        cm = np.zeros(self.K) if comp is None else np.asarray(comp, float)[:self.K]
        self.comp.append(np.pad(cm, (0, self.K - cm.size)))

    def arrays(self):
        return dict(beads=np.array(self.rows, float).reshape(-1, 6),
                    bead_comp=np.array(self.comp, np.float32).reshape(-1, self.K))

    @classmethod
    def from_state(cls, st, K):
        b = cls(K)
        if "beads" in st:
            comp = np.asarray(st["bead_comp"], float)
            for row, cm in zip(np.asarray(st["beads"], float), comp):
                b.add(*row[:5], cm, row[5])
        return b
