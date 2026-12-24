"""
Material, optical and scene parameters -- with provenance for every number.

Every value is a ``Param(value, unit, source, note)`` where ``source`` is

  * "measured"   -- read from a measurement on artists' acrylic ink (cited),
  * "literature" -- a textbook/literature value, not specific to these inks,
  * "assumed"    -- a plausible placeholder; revisit when better data exist,
  * "numerical"  -- a modelling/numerical knob, not a material property.

Run ``python -m inksim.materials`` to regenerate ``ASSUMPTIONS.md`` from this
file, so the assumption table can never drift out of sync with the code.
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class Param:
    value: object
    unit: str
    source: str          # measured | literature | assumed | numerical
    note: str = ""


CHAN_FRIED = ("Chan & Fried, 'Marangoni spreading on liquid substrates in new media art', "
              "PNAS Nexus 3(2):pgae059 (2024), doi:10.1093/pnasnexus/pgae059, Fig. 2b-c "
              "(Liquitex carbon black acrylic ink; values read off the plots)")

# --------------------------------------------------------------------------
# Spectral grid used by the renderer (16 bands, 400-700 nm)
# --------------------------------------------------------------------------
WAVELENGTHS = np.arange(400.0, 701.0, 20.0)


def _gauss(lam, mu, s):
    return np.exp(-0.5 * ((lam - mu) / s) ** 2)


def _sigmoid(lam, edge, width):
    return 1.0 / (1.0 + np.exp((lam - edge) / width))


@dataclass
class Ink:
    name: str
    pigment: str
    density: Param            # kg/m^3
    viscosity: Param          # Pa s
    surface_tension: Param    # N/m
    K: Param                  # Kubelka-Munk absorption spectrum, 1/m (array over WAVELENGTHS)
    S: Param                  # Kubelka-Munk scattering spectrum, 1/m
    preview_rgb: tuple = (0.5, 0.5, 0.5)   # only for debug plots
    solids: Param = None      # wet volume fraction of non-volatile solids (binder + pigment)
    flakes: Param = None      # pearlescent mica flakes (renderer only), see "pearl" inks


L = WAVELENGTHS
_OPT_NOTE = ("Spectral shape hand-made to mimic the pigment's published reflectance curve; "
             "magnitude tuned by eye. Replace with measured K/S (e.g. Okumura 2005 RIT thesis "
             "on Golden acrylics, or Berns 2022) when available.")

INKS = {
    "phthalo_blue": Ink(
        "Phthalo Blue", "PB15:3",
        density=Param(1030.0, "kg/m^3", "assumed", "Organic pigment at low loading; close to water."),
        viscosity=Param(1.8e-3, "Pa s", "assumed",
                        "Scaled from the measured Liquitex black ink (~1.5 mPa s)."),
        surface_tension=Param(0.0425, "N/m", "assumed",
                              "Measured black ink is ~43 mN/m; other colours assumed to differ by "
                              "~1 mN/m through their pigment dispersants (same product line)."),
        K=Param(3.2e4 * (0.05 + 0.9 * _gauss(L, 628, 38) + 1.0 * _gauss(L, 695, 45)
                         + 0.55 * _gauss(L, 400, 22) + 0.08 * _gauss(L, 560, 25)),
                "1/m", "assumed", _OPT_NOTE),
        S=Param(np.full_like(L, 6.0e2), "1/m", "assumed", "Transparent pigment: weak scattering."),
        solids=Param(0.30, "-", "assumed",
                     "Fluid acrylic inks are ~25-40 % solids by volume; used only when drying is on."),
        preview_rgb=(0.05, 0.2, 0.55)),
    "quin_magenta": Ink(
        "Quinacridone Magenta", "PR122",
        density=Param(1040.0, "kg/m^3", "assumed", "Organic pigment at low loading."),
        viscosity=Param(1.8e-3, "Pa s", "assumed", "As phthalo blue."),
        surface_tension=Param(0.0428, "N/m", "assumed", "See phthalo blue note."),
        K=Param(2.6e4 * (0.04 + 1.0 * _gauss(L, 535, 32) + 0.75 * _gauss(L, 572, 28)
                         + 0.3 * _gauss(L, 465, 28)), "1/m", "assumed", _OPT_NOTE),
        S=Param(np.full_like(L, 8.0e2), "1/m", "assumed", "Transparent pigment: weak scattering."),
        solids=Param(0.30, "-", "assumed",
                     "Fluid acrylic inks are ~25-40 % solids by volume; used only when drying is on."),
        preview_rgb=(0.7, 0.05, 0.4)),
    "hansa_yellow": Ink(
        "Hansa Yellow", "PY74",
        density=Param(1050.0, "kg/m^3", "assumed", "Organic pigment at moderate loading."),
        viscosity=Param(2.0e-3, "Pa s", "assumed", "As phthalo blue, slightly higher loading."),
        surface_tension=Param(0.0433, "N/m", "assumed", "See phthalo blue note."),
        K=Param(3.0e4 * (0.01 + 1.0 * _sigmoid(L, 495, 11)), "1/m", "assumed", _OPT_NOTE),
        S=Param(np.full_like(L, 3.0e3), "1/m", "assumed", "Semi-transparent pigment."),
        solids=Param(0.30, "-", "assumed",
                     "Fluid acrylic inks are ~25-40 % solids by volume; used only when drying is on."),
        preview_rgb=(0.95, 0.8, 0.05)),
    "titanium_white": Ink(
        "Titanium White", "PW6",
        density=Param(1200.0, "kg/m^3", "assumed",
                      "TiO2 is ~4.2 g/cm^3 (literature); a fluid white ink assumed ~5 vol% pigment."),
        viscosity=Param(2.5e-3, "Pa s", "assumed", "Higher pigment load than the colours."),
        surface_tension=Param(0.0426, "N/m", "assumed", "See phthalo blue note."),
        K=Param(40.0 + 600.0 * _sigmoid(L, 415, 8), "1/m", "assumed", "Nearly non-absorbing; UV edge."),
        S=Param(5.0e4 * (1.0 + 0.25 * (700 - L) / 300), "1/m", "assumed",
                "Strong scattering, a bit stronger in the blue; a 50 um layer is fairly opaque."),
        solids=Param(0.30, "-", "assumed",
                     "Fluid acrylic inks are ~25-40 % solids by volume; used only when drying is on."),
        preview_rgb=(0.95, 0.95, 0.93)),
    "carbon_black": Ink(
        "Carbon Black", "PBk7",
        density=Param(975.0, "kg/m^3", "measured",
                      CHAN_FRIED + ". Surprisingly below water; possibly entrained air -- treat "
                                   "with caution."),
        viscosity=Param(1.5e-3, "Pa s", "measured", CHAN_FRIED),
        surface_tension=Param(0.043, "N/m", "measured", CHAN_FRIED),
        K=Param(np.full_like(L, 9.0e4), "1/m", "assumed", "Flat (neutral) strong absorber."),
        S=Param(np.full_like(L, 1.0e3), "1/m", "assumed", "Weak scattering."),
        solids=Param(0.30, "-", "assumed",
                     "Fluid acrylic inks are ~25-40 % solids by volume; used only when drying is on."),
        preview_rgb=(0.03, 0.03, 0.03)),
    "pearl_white": Ink(
        "Pearlescent white (mica)", "TiO2-coated mica",
        density=Param(1150.0, "kg/m^3", "assumed", "~8 vol% mica flakes (2.8 g/cm^3)."),
        viscosity=Param(2.2e-3, "Pa s", "assumed", "As the colours, a little more loaded."),
        surface_tension=Param(0.0429, "N/m", "assumed", "See phthalo blue note."),
        K=Param(np.full_like(L, 150.0), "1/m", "assumed", "Flakes barely absorb."),
        S=Param(np.full_like(L, 2.5e3), "1/m", "assumed",
                "Weak diffuse scattering: most light is reflected by the flakes as tiny mirrors."),
        solids=Param(0.30, "-", "assumed", "As the other inks."),
        flakes=Param(dict(size_um=28.0, tilt_deg=15.0, density_per_um=0.06, peak_nm=None,
                          reflectance=0.45), "-", "assumed",
                     "Flakes 10-60 um across lying roughly flat (tilt spread ~15 deg); a 15 um "
                     "layer of flake ink covers about 60 % of the area with flakes. Silver-white "
                     "interference (no colour peak)."),
        preview_rgb=(0.9, 0.9, 0.9)),
    "pearl_gold": Ink(
        "Interference gold (mica)", "TiO2-coated mica",
        density=Param(1150.0, "kg/m^3", "assumed", "~8 vol% mica flakes (2.8 g/cm^3)."),
        viscosity=Param(2.2e-3, "Pa s", "assumed", "As the colours, a little more loaded."),
        surface_tension=Param(0.0429, "N/m", "assumed", "See phthalo blue note."),
        K=Param(np.full_like(L, 150.0), "1/m", "assumed", "Flakes barely absorb."),
        S=Param(np.full_like(L, 1.5e3), "1/m", "assumed", "Weak diffuse scattering."),
        solids=Param(0.30, "-", "assumed", "As the other inks."),
        flakes=Param(dict(size_um=28.0, tilt_deg=15.0, density_per_um=0.06, peak_nm=575.0,
                          reflectance=0.6), "-", "assumed",
                     "Interference flakes reflecting a band around 575 nm (gold) and "
                     "transmitting the complement (violet-blue)."),
        preview_rgb=(0.85, 0.7, 0.3)),
    "flow_aid": Ink(
        "Flow aid (diluted)", "none",
        density=Param(1000.0, "kg/m^3", "assumed", "Mostly water."),
        viscosity=Param(1.0e-3, "Pa s", "assumed", "Water-like."),
        surface_tension=Param(0.030, "N/m", "assumed",
                              "Surfactant solution (acrylic flow release diluted ~1:20 in water); "
                              "such solutions are typically 28-35 mN/m."),
        K=Param(np.full_like(L, 5.0), "1/m", "assumed", "Clear: essentially no absorption."),
        S=Param(np.full_like(L, 0.0), "1/m", "assumed", "Clear: no pigment scattering."),
        solids=Param(0.02, "-", "assumed", "Almost no binder: nearly all of it evaporates."),
        preview_rgb=(0.9, 0.9, 0.95)),
}

# --------------------------------------------------------------------------
# Global physics / scene / numerics
# --------------------------------------------------------------------------
GLOBAL = {
    "gravity": Param(9.81, "m/s^2", "literature"),
    "ink_refractive_index": Param(1.36, "-", "assumed",
                                  "Mostly water (1.333) plus acrylic binder (~1.48)."),
    "internal_diffuse_reflectance": Param(0.45, "-", "literature",
                                          "Saunderson coefficient r_i for n ~ 1.36."),
    "substrate_reflectance": Param(0.85, "-", "assumed",
                                   "White, non-absorbent palette/acetate; flat spectrum."),
    "substrate_absorbent": Param(False, "-", "assumed",
                                 "Ink sits on a non-absorbent surface (no wicking into paper)."),
    "inks_newtonian": Param(True, "-", "assumed",
                            "Inks treated as Newtonian. Chan & Fried find the pouring medium and "
                            "paints shear-thinning, but inks are water-thin."),
    "evaporation": Param(3.0e-8, "m/s", "literature",
                         "Chan & Fried measured 0.03 g/m^2/s for acrylic resin, i.e. ~0.03 um/s: "
                         "a 0.1 mm wet film needs most of an hour to set. Off in the first demo."),
    "drying_time_compression": Param("set time chosen per scene (5-30 s)", "-", "numerical",
                                     "Simulating an hour of drying is too slow, so evaporation "
                                     "is sped up until the film sets in a chosen time. Assumes "
                                     "the pattern forms in the first seconds and later flow "
                                     "only softens it."),
    "drying_solids_set": Param(0.62, "-", "assumed",
                               "Solids volume fraction at which a latex/acrylic film stops "
                               "flowing (random close packing ~0.64)."),
    "drying_viscosity_exponent": Param(2.0, "-", "assumed",
                                       "While water evaporates, viscosity grows as "
                                       "((s_set - s0)/(s_set - s))**n (s = solids fraction): "
                                       "Krieger-Dougherty-like divergence that freezes the "
                                       "pattern."),
    "drying_viscosity_cap": Param(1.0e5, "-", "numerical",
                                  "Largest viscosity multiplier (the film counts as set)."),
    "opacifier_scattering": Param(6.0e4, "1/m", "assumed",
                                  "Scattering of a fully opaque ink (opacity = 1), like a "
                                  "TiO2-loaded paint: a 50 um layer hides most of what is "
                                  "beneath."),
    "opaque_reference_thickness": Param(1.0e-4, "m", "assumed",
                                        "An opaque ink is given the colour its transparent "
                                        "version shows at this thickness over white: its "
                                        "absorption is set so the K-M reflectance of a thick "
                                        "layer equals exp(-2 K d0). Keeps colours saturated "
                                        "instead of pastel. The opacity dial blends K and S "
                                        "between the transparent and opaque versions."),
    "recolor_reference_thickness": Param(1.0e-4, "m", "assumed",
                                         "A colour given as #rrggbb means the colour a flat layer "
                                         "this thick (pigment-equivalent wet ink, about the knife's "
                                         "base film and the median in the prints) shows on white "
                                         "card. Thinner ink looks paler and thicker ink deeper, as "
                                         "the pigment's spectrum dictates."),
    "paper_reflectance": Param(0.82, "-", "assumed",
                               "Bright white mixed-media paper, slightly warm, +-4 % fibre "
                               "texture; ink stays on top (sized paper, no wicking)."),
    "metal_reflectance": Param(0.62, "-", "assumed",
                               "Brushed aluminium: specular reflectance seen through the ink, "
                               "spread along the brushing direction; diffuse part 0.10."),
    "pigment_diffusion": Param(0.0, "m^2/s", "literature",
                               "Stokes-Einstein for 0.1-1 um pigment in 1.5 mPa s ink gives "
                               "1e-13 to 1e-12 m^2/s, i.e. a few um in 10 s: colours mix only "
                               "by flow."),
    "surface_tension_mixing": Param("linear in top-layer volume fractions", "-", "assumed",
                                    "Real surfactant mixtures are nonlinear (low-sigma component "
                                    "dominates)."),
    "viscosity_mixing": Param("log-linear (Arrhenius) in volume fractions", "-", "assumed"),
    "marangoni_speed_cap": Param(0.06, "m/s", "assumed",
                                 "Lubrication theory over-predicts Marangoni speeds for water-thin "
                                 "inks; capped near the inertial boundary-layer estimate "
                                 "(dsigma^2/(rho mu l))^(1/3) ~ 0.05-0.1 m/s for dsigma ~ 1 mN/m."),
    "disjoining_A": Param(2.0e-14, "Pa m^3", "numerical",
                          "Weak repulsive film pressure A/h^3 keeping the wet film from rupturing; "
                          "only matters below ~20 um."),
    "base_film_thickness": Param(1.0e-4, "m", "assumed",
                                 "Wet ink film left behind by the knife (~0.1 mm; the blade "
                                 "scrapes most of the puddle away)."),
    "drop_diameter": Param(3.0e-3, "m", "assumed",
                           "Drips off a knife edge; Tate's-law size for sigma ~ 42 mN/m is ~3 mm."),
    "drip_height": Param(0.03, "m", "assumed", "Knife held ~3 cm above the surface -> ~0.77 m/s."),
    "post_impact_spread_factor": Param(1.6, "drop diameters", "assumed",
                                       "Radius of the drop-ink puddle ~15-20 ms after impact. "
                                       "Basilisk (0.3 mm film, 0.7 m/s, Liquitex-like ink) gives "
                                       "~2.4 D; reduced for the thinner demo film."),
    "post_impact_push_fraction": Param(0.85, "-", "assumed",
                                       "Film inside this fraction of the puddle radius is pushed "
                                       "outward by the impact (marbling-style radial push)."),
    "post_impact_residual_film": Param(0.15, "-", "assumed",
                                       "Fraction of the hit film left under the drop (no-slip "
                                       "substrate); Basilisk shows ~20 um of a 0.3 mm film."),
    "impact_crown_lobes": Param(0.03, "-", "assumed",
                                "Relative amplitude of 8-22 lobes on the puddle edge, mimicking "
                                "the fingered crown rim of an impact."),
    "slide_depth_exponent": Param(1.0, "-", "assumed",
                                  "A drop landing with sideways speed skids on; the ink moves "
                                  "with height in the film as zeta**n (n = 1: the Couette profile "
                                  "of a viscous layer on a no-slip substrate). The skid length "
                                  "is U (D/V + rho h_d H / mu): the drop keeps its sideways speed "
                                  "through the impact, then friction stops it. Air drag on the "
                                  "way down is neglected (~3 % of the speed over a 3 cm fall). "
                                  "Not checked against a 3-D simulation or experiment."),
    "slide_max": Param(3.0, "drop diameters", "numerical",
                       "Longest skid. Water-thin inks would skid further, but they would also "
                       "splash sideways, which the thin-film model cannot do."),
    "spray_impact_speed": Param(1.5, "m/s", "assumed",
                                "Speed of sprayed flow-aid drops (0.1-1 mm) on landing: they "
                                "leave the nozzle at 5-15 m/s and slow down in the air; small "
                                "ones arrive near their terminal speed (0.3-4 m/s)."),
    "spray_crater_max": Param(1.0, "drop volumes", "assumed",
                              "A sprayed drop pushes aside at most its own volume of ink. The "
                              "crater rule fitted to 1.5 mm drips (Basilisk) otherwise lets a "
                              "0.1 mm drop dig out ~50 times its volume, even from set ink."),
    "coalescence_oh_max": Param(0.026, "-", "literature",
                                "A drop landing gently on a pool of its own liquid coalesces only "
                                "partly, pinching off a smaller daughter, when its Ohnesorge number "
                                "mu / sqrt(rho sigma R) is below ~0.026 at vanishing Bond number "
                                "(Blanchette & Bigioni, Nature Phys. 2006). Gravity lowers this: "
                                "see coalescence_bo_max."),
    "coalescence_bo_max": Param(1.0, "-", "assumed",
                                "The threshold above is taken to fall linearly to zero at this "
                                "Bond number rho g R^2 / sigma (Gilet et al., Phys. Rev. E 2007, "
                                "found it falls as Bo grows). This matches the Basilisk runs here "
                                "(basilisk/pc-*, 0.19 m/s onto a 1 mm pool): a 1.5 mm drop at "
                                "1.8 mPa s (Oh 0.010 against 0.023) leaves a daughter; 1.5 mm at "
                                "5.4 mPa s (0.030 against 0.023) and 2.1 mm at 5.4 mPa s (0.025 "
                                "against 0.020) merge completely."),
    "coalescence_depth_min": Param(0.3, "drop diameters", "assumed",
                                   "Partial coalescence needs wet ink nearly as deep as the drop is "
                                   "wide. A 1.5 mm drop at 1.8 mPa s leaves a daughter on a 1 mm pool "
                                   "(0.67 D) but not on a 0.3 mm layer (0.2 D), where its neck forms "
                                   "and drains back, a near miss (basilisk/pc-1.8-d0.3). Threshold "
                                   "placed just above the near miss."),
    "coalescence_ratio": Param((0.4, 0.5), "-", "literature",
                               "Daughter/parent diameter in a partial-coalescence cascade: ~0.5 "
                               "far below the threshold (Thoroddsen & Takehara 2000; Blanchette & "
                               "Bigioni 2006), 0.41 in the Basilisk run at Oh 0.010."),
    "coalescence_delay": Param((1.3, 1.8), "capillary times", "numerical",
                               "From touching down to the daughter landing back, in units of "
                               "sqrt(rho R^3 / sigma) (3.1 ms for a 1.5 mm drop). Basilisk: "
                               "pinch-off ~3.8 ms after contact, landing ~1 ms later. A real "
                               "daughter may also rest on a cushion of air a while first."),
    "coalescence_scatter": Param(0.12, "drop diameters", "assumed",
                                 "How far a daughter lands from its parent's centre (rms); in a "
                                 "perfectly symmetric drop it would land dead centre."),
    "coalescence_speed": Param(0.4, "m/s", "numerical",
                               "Landing speed of a daughter: in the Basilisk run it leaves the "
                               "collapsing column already moving down at ~0.4 m/s."),
    "fan_apex_offset": Param((0.0, 0.6), "drop radii", "assumed",
                             "Where a fanned drip's tail comes down, from its centre: off-centre "
                             "when the thread breaks to one side. From the reference photos."),
    "fan_twist": Param(0.6, "rad per radius", "assumed",
                       "Spread (sd) of how much a fanned drip's rays curve: the photos show "
                       "mostly straight or gently curved rays."),
    "pearl_density": Param(0.3, "1/um", "assumed",
                           "Flakes in a fully pearl ink: a layer d um thick covers 1 - exp(-0.3 d) of "
                           "the area. In opaque inks flakes show only from the top few um (deeper ones "
                           "are hidden by the pigment), where this gives ~90 % coverage. A scene's "
                           "`pearl = p` scales it (heavily loaded pearlescent inks ~ 1)."),
    "pearl_flake_size": Param(15.0, "um", "assumed",
                              "Typical pearl (TiO2-coated mica) flake diameter in a satin grade; "
                              "grades range 5-60 um (finer = silkier, coarser = sparklier)."),
    "pearl_reflectance": Param(0.45, "-", "assumed",
                               "Peak reflectance of a flake (silver-white interference, or at "
                               "`pearl_nm` for a coloured interference pearl)."),
    "pearl_tilt_poured": Param(0.25, "rad", "assumed",
                               "Spread of flake tilts in ink as poured into the puddles, before the knife "
                               "drags it; the drag's shear then lays them down (see flake orientation). "
                               "Pouring already shears the ink, so they start part-aligned (0.5 rad "
                               "gave every pearl ink the same pale wash)."),
    "pearl_tilt_drop": Param(0.10, "rad", "assumed",
                             "Spread of flake tilts in a drip's puddle just after impact: flattening a "
                             "drop ~10x lays its flakes nearly flat."),
    "pearl_impact_lean": Param(0.12, "rad", "assumed",
                               "In a fresh drip puddle, flakes lean toward its centre by this much at the "
                               "rim (the impact's outflow shears the puddle; its bottom is held back)."),
    "pearl_tilt_floor": Param(0.03, "rad", "assumed",
                              "Flakes never align perfectly: they tumble now and then (Jeffery orbits) and "
                              "jostle; this spread is added to the orientation the flow gives them. Effect "
                              "pigments in sheared coatings scatter by a few degrees; wider spreads catch "
                              "the overhead diffuser everywhere and wash the colours out."),
    "bead_set_fraction": Param(0.6, "-", "assumed",
                               "A drop that lands where the ink has set this far (0 wet .. 1 set: its "
                               "viscosity up ~1000x) sits on it as a bead instead of joining it."),
    "bead_contact_angle_water": Param(60.0, "deg", "assumed",
                                      "Contact angle of a clear (water) bead on skinned acrylic: the "
                                      "dried binder is fairly hydrophobic (PMMA ~70 deg), surfactants "
                                      "in the ink lower it."),
    "bead_contact_angle_ink": Param(35.0, "deg", "assumed",
                                    "Contact angle of a late ink drop on skinned ink: like wets like, "
                                    "but a viscous drop spreads slowly, so it is still a low dome."),
    "skin_evaporated_mm": Param(0.04, "mm", "assumed",
                                "Round 8: a spot has skinned over once this much water has evaporated "
                                "from it (used where a scene says [drying] skin_mm = true). Acrylic "
                                "skins from the top: thick drips stay soft inside long after their "
                                "surface stops taking in a late drop. A guess, picked so the late "
                                "beads of the round-8 study sit on its ~1 mm drips at 20 s."),
    "drip_paint_body": Param(1000.0, "-", "assumed",
                             "Round 8: viscosity of the knife's paint over that of the same inks in the "
                             "ground (used where a scene says [drips] body = true). Heavy- or "
                             "soft-body acrylic is ~10-100 Pa s at low shear, the ground's thinned ink "
                             "~0.06 Pa s here (x30). Chosen so 3 mm drops stand as ~6.5 mm domes "
                             "~0.9 mm tall, as in the reference photo; real paint of this kind also "
                             "has a yield stress (not modelled), which would hold the domes up "
                             "with less viscosity."),
    "drip_paint_yield_stress": Param(5.0, "Pa", "assumed",
                                     "Round 9: yield stress of the knife's paint (the round-9 scenes "
                                     "set [drips] yield_Pa = 5.0; yield_Pa = true takes this value): "
                                     "below it the paint does not flow (a Bingham film), so domes stop "
                                     "spreading instead of slumping flat. Fluid acrylics are ~1-10 Pa, "
                                     "heavy-body paste ~100+ Pa. A dome of radius R stands about "
                                     "sqrt(2 R tau_y / (rho g)) tall, so 5 Pa holds a 5 mm drop ~8.6 mm "
                                     "across and ~2 mm tall (2.06 mm at 14 s in a 256-cell test); 2 Pa "
                                     "held it only ~1.35 mm tall, too low for the light to pick out. "
                                     "Scaled by the column's share of drip paint."),
    "yield_creep_floor": Param(0.01, "-", "numerical",
                               "Round 9: below its yield stress the drip paint still flows at this "
                               "fraction of its Newtonian rate (a regularised Bingham film), so the "
                               "pressure solve stays well conditioned; at 1% a dome held by its yield "
                               "stress slumps over 20 s about as much as free paint would in 0.2 s."),
    "drip_deposit_max_height": Param(1.0, "D", "assumed",
                                     "Round 9: tallest a drip's deposit may be, in drop diameters (used where "
                                     "a scene says [drips] deposit_height = true). The impact spread comes from "
                                     "the Laan et al. interpolation, fitted for runny drops; for paint 1000x "
                                     "thicker (Re ~0.05) it gives a puddle radius of only ~0.35 D, a column ~3x "
                                     "taller than the drop. A drop that viscous barely deforms on impact, so it "
                                     "lands about as tall as it is: the parabolic deposit is widened to radius "
                                     ">= sqrt(1/3) D (height <= D) and slumps from there."),
    "drip_paint_mixing": Param("log-linear in the drip-paint fraction", "-", "assumed",
                               "Round 8: a layer that is part drip paint, part ground ink has "
                               "ln(mu) raised by ln(body) x that part (like the inks' own mixing); "
                               "the part is carried with the flow like the colours."),
    # -- round 10: blobs formed by small simulations (inksim/formation.py) ----
    "drip_paint_stretch": Param(3.0, "-", "numerical",
                                "Round 12: thick paint gliding on wet ink resists being pulled longer and "
                                "thinner. In the film model it feels a drag of this x mu / h (its own viscosity "
                                "over its thickness) instead; the value makes a ridge spread as the full "
                                "stretching equation says, to within 14% (25% for a 0.5 mm thread; "
                                "spread_test.py). ([drips] stretch_drag = true)"),
    "yield_smoothing": Param(1.0e-4, "m", "numerical",
                             "Round 10: the yield stress of the drip paint is compared with the stress "
                             "averaged over this width ([drips] yield_smooth_mm = true). The film model "
                             "cannot know stresses that vary within less than the paint's thickness; cell "
                             "by cell they made spurious rings of still and flowing paint in the domes."),
    "blob_grid": Param(6.0e-6, "m", "numerical",
                       "Round 10: spacing of the columns a formed blob's inks are kept on (the prints have "
                       "4.9 um pixels, and blobs only stretch as they slump)."),
    "palette_depth": Param(3.0e-3, "m", "assumed",
                           "Round 10: thickness of the paint on the palette while the knife mixes it. The "
                           "drag of a stroke reaches sideways about depth / sqrt(3) (friction on the "
                           "palette), so it sets how broad the swirls are."),
    "palette_blade": Param(8.0e-3, "m", "assumed",
                           "Round 10: length of the knife's edge that is in the paint as it mixes (a small "
                           "painting knife; the palette's paint is 24 mm wide)."),
    "knife_film": Param(1.0e-3, "m", "assumed",
                        "Round 10: thickness of the paint on the blade as it drains to a drip. A drop draws "
                        "on a disc of the blade of area (its volume / this)."),
    "feed_wander": Param(1.0e-3, "m", "assumed",
                         "Round 10: how far the lowest point of the edge, where the paint leaves, moves "
                         "while one blob forms (the hand tips the knife). Bunches the stripes on one side."),
    "thread_viscosity": Param(8.0, "Pa s", "assumed",
                              "Round 10: viscosity of the paint while it pours as a thread. At rest the drip "
                              "paint is ~50 Pa s here; acrylic paint thins several times when sheared and "
                              "stretched. Sets the thread's thickness and the size of its coils."),
    "thread_neck": Param(1.0e-3, "m", "assumed",
                         "Round 10: radius of a pouring thread where it leaves the edge."),
    "pour_rate": Param(3.0e-8, "m3/s", "assumed",
                       "Round 10: how fast paint pours off the knife in a thread (30 mm3/s: a blob in ~1 s)."),
    "tail_rate": Param(4.0e-9, "m3/s", "assumed",
                       "Round 10: flow in the thread left behind a drop as it falls."),
    "hang_tail": Param(0.05, "-", "assumed",
                       "Round 10: share of a drop that arrives after it as the thread that joined it to the "
                       "knife. Thick paint draws a long thread that lands on top, in coils."),
    "hang_tip": Param(22.0, "deg", "assumed",
                      "Round 10: how far a drop tips over between leaving the knife and landing, so its "
                      "break-off point lands off-centre."),
    "coil_prefactor": Param(1.0, "-", "assumed",
                            "Round 10: a thread that coils under its own weight has frequency C (g Q^3 / (nu "
                            "a^8))^(1/4) (Ribe, Habibi & Bonn 2012); the scaling law does not give C. Coil "
                            "radius = this x (nu Q / g)^(1/4) / pi."),
    "coil_wander": Param(0.5e-3, "m", "assumed",
                         "Round 10: how far a hand holding the knife still drifts while a coil piles up."),
    "coil_runs_dry": Param(0.5, "-", "assumed",
                           "Round 11: share of the paint on the knife that one coil uses up (runs_dry = true). "
                           "A layer draining under its own weight flows at a rate that goes as its thickness "
                           "cubed, so with this share d the flow falls as (1 - d v)^3 while the share v of the "
                           "blob is poured: the thread thins and its coils tighten towards the end."),
    "coil_height": Param(0.8, "D", "assumed",
                         "Round 10: height of a pile of coiled thread when the pour ends, in diameters of a "
                         "drop of the same volume; it spreads under its own weight meanwhile."),
    "thread_flatten": Param(1.25, "-", "assumed",
                            "Round 10: a thread laid on the pile sags to this many times its width (and as "
                            "much thinner)."),
    "stack_sink": Param(0.8, "-", "assumed",
                        "Round 10: a drop landing on a pile of the same thick paint sinks in and clears this "
                        "share of its footprint (at Re ~0.5 it stops within about half its size); the paint "
                        "there is pushed aside, keeping its area."),
    "dollop_gather": Param((1.2, 2.2), "drop diameters", "assumed",
                           "Round 10: how much palette the knife scrapes together into a lump, along and "
                           "across the blade."),
    "dollop_shear": Param(0.5, "drop diameters", "assumed",
                          "Round 10: how far the top of a lump slides over its bottom as it comes off the "
                          "knife."),
    # -- round 13: paint made of particles (inksim/paint.py) ------------------
    "dab_drift": Param(0.85, "-", "assumed",
                       "Round 13: a dab of mixed paint isn't mixed evenly: across it, its recipe goes this far "
                       "towards that of a related paint. Chosen by eye against the photos' graded bands."),
    "dab_blotch": Param(0.14, "-", "assumed",
                        "Round 13: std of the blotches in a dab's recipe (same scale as dab_drift)."),
    "ground_drift": Param(0.5, "-", "assumed",
                          "Round 13: how far the ground's paints drift, at most, towards the next one in its "
                          "ramp, from place to place."),
    "fine_blend": Param(1.2e-5, "m", "assumed",
                        "Round 13: how far fine pigment has wandered off the line it was mixed into (median). "
                        "Particles in sheared paint bump each other off course; that and the knife's smearing "
                        "soften the lines. Chosen by eye: the photos have hairlines beside soft gradients."),
    "fine_blend_patchy": Param(1.2, "-", "assumed",
                               "Round 13: spread (std of ln) of that distance from place to place."),
    "particle_stray": Param(1.0e-5, "m", "assumed",
                            "Round 13: how far a 10 um particle has strayed from where it was mixed (rms); "
                            "others in proportion to their size. In dense suspensions particles diffuse at "
                            "about 0.1 x shear rate x radius^2 (measurements reviewed in arXiv:0907.5440), so "
                            "this is paint sheared about 20-fold, which is the assumed part."),
    "particle_stray_patchy": Param(0.7, "-", "assumed",
                                   "Round 13: spread (std of ln) of that distance from place to place."),
    "particle_patchy": Param(0.9, "-", "assumed",
                             "Round 13: spread (std of ln) of the particles' number from place to place "
                             "(clumps never spread quite evenly)."),
    "particle_buried": Param(0.5, "-", "assumed",
                             "Round 13: a particle just under the surface shows less: the most it loses."),
    "particle_coarse_share": Param("0.05-0.2 of the ordinary pigments, 1 for bronze and blue dust", "-", "assumed",
                                   "Round 13: the share of a pigment that is drawn as particles one can see, "
                                   "6-30 um across (each paint set gives its own numbers; chalk, and the black "
                                   "grains called pepper in round 14's two sets, are all particles too). Set "
                                   "so that the grain is about as strong as in the photos. The pigments' own "
                                   "colours are assumed as well: each set's file lists them (in Sunset, sun, "
                                   "lilac and slate are made up)."),
    "floc_size": Param(5.5e-6, "m", "assumed",
                       "Round 13: diameter of the clumps the fine pigment comes in. Too small to see one by "
                       "one, but a print pixel holds only a few, so its colour varies by the root of their "
                       "number: the fine dust in every colour."),
    "paint_seen_depth": Param(3.0e-5, "m", "assumed",
                              "Round 13: how deep one sees into the paint, for counting those clumps."),
    "paint_light_spread": Param(5.0e-6, "m", "assumed",
                                "Round 13: how far light wanders sideways in the paint before it comes out "
                                "(std); it softens the finest grain."),
    "lens_blur": Param(1.0e-5, "m", "assumed",
                       "Round 13: width of a point in the picture (full width at half maximum), as a real "
                       "macro lens at f/8 and life size or more would give (diffraction). [render] lens_um."),
    "tilt_ramp": Param(0.3, "s", "assumed",
                       "Round 13: how long it takes to tip the canvas or lay it flat again ([[tilt]] ramp_s)."),
    "trail_power": Param(2.5, "-", "assumed",
                         "Round 16: how the stretch of a drop let go by a moving knife gathers toward its tail "
                         "([[drip]] trail_mm): a point u of the way across it is carried u ** this of the tail's "
                         "length. Larger: rounder head, thinner tail. Chosen by eye; how a real load of paint "
                         "strings out depends on how fast it leaves the knife."),
    "pull_carry": Param(0.75, "-", "assumed",
                        "Round 16: share of the knife tip's speed that the paint it touches takes on (kind = "
                        "\"pull\"); the rest is slip. It sets how far paint is dragged along: about 2 x radius "
                        "x carry / (1 - carry)."),
    "pearl_tint_white": Param(0.10, "-", "assumed",
                              "Flake reflections are tinted by the pigment around them: this share "
                              "stays white (flakes at the very surface), the rest takes the ink's "
                              "own colour (sqrt of its body colour against a thick white)."),
    "pearl_sparkle": Param(0.15, "-", "numerical",
                           "Share of the flake reflection drawn flake by flake (grain) rather than "
                           "averaged over the local spread of orientations (satin). Artistic dial."),
    "fine_lines_sharpen": Param(16.0, "-", "numerical",
                                "Material maps: weights phi**16 decide which ink body a pixel shows, so "
                                "an edge between bodies falls on the phi = 1/2 contour, sharp to ~1/5 "
                                "of a cell (phi**4 left soft halos round the drops' rims)."),
    "layers": Param(6, "-", "numerical", "Number of sigma-layers resolving colour vs depth."),
    "rt_filter": Param(0.6, "film thicknesses", "numerical",
                       "Density driving internal (Rayleigh-Taylor) overturning is smoothed over "
                       "this many film thicknesses; the hydrostatic thin-film model otherwise "
                       "grows the instability fastest at the grid scale. Sets the cell size."),
}


def override(values):
    """Change GLOBAL entries for one piece, from a scene's [materials] table or
    --set materials.NAME=VALUE.  Each entry keeps its unit and source, and its
    note records the default.  Returns {name: value} as applied."""
    import dataclasses
    applied = {}
    for k, v in (values or {}).items():
        if k not in GLOBAL:
            raise SystemExit(f"[materials] {k}: no such parameter (they are listed in ASSUMPTIONS.md)")
        old = GLOBAL[k]
        if isinstance(old.value, float) and not isinstance(v, bool):
            v = float(v)
        elif type(v) is not type(old.value):
            raise SystemExit(f"[materials] {k} = {v!r}: expected a value like {old.value!r}")
        if v != old.value:
            GLOBAL[k] = dataclasses.replace(old, value=v, note=f"{old.note} [scene: {v} instead of {old.value}]")
        applied[k] = v
    return applied


def assumptions_markdown():
    rows = ["| Item | Value | Unit | Source | Note |", "|---|---|---|---|---|"]

    def fmt(v):
        if isinstance(v, np.ndarray):
            return f"spectrum, {v.min():.3g}-{v.max():.3g}"
        if isinstance(v, float):
            return f"{v:.4g}"
        return str(v)

    for key, ink in INKS.items():
        for attr in ("density", "viscosity", "surface_tension", "K", "S", "solids", "flakes"):
            p = getattr(ink, attr)
            if p is None:
                continue
            rows.append(f"| {ink.name} ({ink.pigment}) - {attr} | {fmt(p.value)} | {p.unit} | "
                        f"**{p.source}** | {p.note} |")
    for key, p in GLOBAL.items():
        rows.append(f"| {key} | {fmt(p.value)} | {p.unit} | **{p.source}** | {p.note} |")
    n_assumed = sum(1 for r in rows if "**assumed**" in r)
    head = ("# Parameter provenance\n\nGenerated from `inksim/materials.py` "
            "(edit values there, then run `python -m inksim.materials`).\n\n"
            f"{n_assumed} of {len(rows) - 2} entries are assumptions to revisit.\n\n")
    return head + "\n".join(rows) + "\n"


if __name__ == "__main__":
    import pathlib
    out = pathlib.Path(__file__).resolve().parent.parent / "ASSUMPTIONS.md"
    out.write_text(assumptions_markdown())
    print("wrote", out)
