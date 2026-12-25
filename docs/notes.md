# Working notes

How the simulation grew, round by round: what was tried, what it showed and what it cost. The overview is in
[README.md](../README.md), every setting in [scenes/README.md](../scenes/README.md). Commands are run from the top folder.
What they write goes to `out/`, which isn't kept here. "The reference photos" are two photos of real pieces of this
kind that the look was compared with; they aren't included.

Round 1 was a first, working prototype of physically based digital art in the style of
macro photos of acrylic inks: several inks on a flat surface, a palette knife
dragged through them, the knife lifted so ink drips back off its edge, and the
result viewed at the scale of a few drops while the colours start to mix.

Two simulation tiers plus a renderer:

| Piece | What it does | Cost (on a 4-core machine) |
|---|---|---|
| `basilisk/impact.c` | Full two-phase Navier–Stokes (Basilisk): an ink drop hitting a wet film of another ink, with composition-dependent surface tension (Marangoni) and gravity. Axisymmetric. | ~20 min per 25 ms of impact at 20 µm resolution (2 cores) |
| `inksim/solver.py` | Fast 2.5-D thin-film model: film height + colour resolved in depth (6 layers), capillarity, gravity and density differences, per-ink viscosity, Marangoni stresses. Drips are added with an impact model calibrated from the Basilisk runs. | 512² demo (2.4 s of flow, 116 frames incl. rendering): 40 min as run; ~20 min expected with the current kernels (2.3× faster per step) |
| `inksim/render.py` | "Macro photo": spectral Kubelka–Munk pigment optics through the ink layers, lensing through domes, Fresnel reflections of a studio softbox + ring light, depth of field. | ~4 s per 768 px frame, ~8 s per 1152 px still (one core) |

## What matters physically at this scale

* **The inks are water-thin.** Liquitex acrylic ink: viscosity ≈ 1.5 mPa·s,
  surface tension ≈ 43 mN/m, density ≈ 0.98 g/mL (Chan & Fried, *PNAS Nexus*
  2024). Pouring medium and paints are 100–1000× more viscous and shear-thinning.
* **A 3 mm drip falling ~3 cm** lands at ~0.7 m/s: Weber ≈ 30, Reynolds ≈ 1400,
  Ohnesorge ≈ 0.004. Impacts are inertial (crown, rim vortex, capillary waves),
  and at drop size surface tension is as strong as gravity (capillary length ≈ 2 mm).
* **Pigment barely diffuses** (a few µm in 10 s). Every bit of visible mixing is
  stirring by flow: impact vortices, the knife's shear, Marangoni flow and
  density-driven overturning. So the colour field can, in principle, be
  arbitrarily fine — the main fight numerically is keeping filaments sharp.
* **Surface-tension differences dominate the slow phase.** An ink with even
  ~1 mN/m lower surface tension spreads over its neighbours as a thin veil within
  ~0.1 s and pulls film away from where it lands (the "fisheye" mechanism).
  These differences between real inks are not published — they are the most
  important unknown (see `ASSUMPTIONS.md`).
* **Density differences** (titanium white is heavy) make heavy-over-light layers
  overturn into cells — the Rayleigh–Taylor mechanism of pour-painting cells
  (Zetina, Godínez & Zenit, *PLoS ONE* 2015).
* **Basilisk impact result** (2.8 mm drop, 0.7 m/s, 0.3 mm film, ink-like
  liquids): the drop punches through the film, the film rolls up into a rim
  vortex that interleaves the two inks, and by 25 ms the drop ink lies as a
  50–100 µm sheet on a 15–60 µm residual layer of the original film; seen from
  above: concentric rings. With the drop's surface tension 4 mN/m lower than the
  film's, the two runs are identical for ~8 ms; then the drop ink's visible edge
  runs ahead (7.7 vs 6.7 mm at 16 ms, ~0.3 vs ~0.17 m/s), in line with a simple
  Marangoni estimate (~0.2 m/s for 4 mN/m).

## Round 2: viscous, opaque inks that dry; paper, metal, flow aid, mica

* **Scene files and artistic controls.** `make_art.py scenes/<piece>.toml`
  makes a piece from a TOML file that holds every choice: palette and per-ink
  tweaks, viscosity, surface-tension contrast, opacity, puddles, knife / comb /
  swirl strokes, drips (by hand, scattered, or falling along the knife's path),
  flow-aid drops, tools dragged through the wet ink later, drying speed,
  substrate, lighting and print size. `scenes/README.md` lists every setting;
  `--set key=value` overrides any of them from the command line.
* **Drying.** Water evaporates; each column's solids fraction rises and its
  viscosity diverges as the solids approach packing (0.62), so the pattern
  freezes. Pigment is conserved exactly (the solver carries a concentration
  factor z with the flow; pigment per area is h·z). Drying is sped up (sets in
  seconds instead of tens of minutes); thick puddles set later than thin film.
* **Viscous, smaller drops.** A viscosity dial (×30 → 45–75 mPa·s) and drop
  sizes of 1–2 mm; how far a drop spreads on impact now follows its viscosity
  (Laan et al. 2014 scaling, calibrated to the Basilisk runs).
* **Opacity.** 0 = the inks as before (transparent), 1 = opaque. An opaque ink
  keeps the colour its transparent version shows at 0.1 mm over white, so
  colours stay saturated instead of turning pastel.
* **Substrates.** White card, mixed-media paper (warm, fibre texture), brushed
  aluminium (light passes down through the ink, reflects off the brushed metal
  and comes back tinted: candy colours), or any flat reflectance (black card).
* **Flow aid**: a clear, water-thin ink with low surface tension (30–35 mN/m).
* **Mica**: `pearl_white` and `pearl_gold` inks carry flakes (~30 µm) that act
  as tiny tilted mirrors with an interference colour, so they sparkle.
* **Prints.** The renderer works in tiles, so 3000+ px images fit in memory;
  `print_t*.png` files are written at the scene's `upsample` (1024 cells ×
  upsample 4 over a 15 mm view = 3072 px, 26 cm at 300 dpi).
  Run times here (one core per run, three runs side by side on this 4-core
  machine): paper 1 h 42 min, metal 1 h 43 min, mica (512 cells) 15½ min.
  Flow aid took 2 h 21 min: its fast, thin drops need about twice as many time
  steps (4250 against 2100). It ran on one core to 4.9 s and, after a container
  restart, resumed from that state on all four cores, which step about 1.8x faster
  than one. Each 3072 px print renders in 2–3 min on one core.

### Do surface-tension differences make the swirls?

`swirl_study.py` compares four runs of the same viscous, opaque scene
(`scenes/study.toml`) at surface-tension contrast ×0, ×1, ×3, ×6 (×1 = the
assumed ~1 mN/m spread between colours), measuring the length of colour
boundaries in the top layer and the fraction of the surface where a different
ink lies on top of the column. See `out/study_sheet.jpg` / `.json`.

| contrast | boundary length, 0.5 s | boundary length, 12 s (dry) | surface veiled by another ink, 12 s |
|---|---|---|---|
| ×0 | 1.13 /mm | 0.98 /mm | 23 % |
| ×1 | 1.00 | 0.67 | 46 % |
| ×3 | 0.85 | 0.51 | 51 % |
| ×6 | 0.73 | 0.43 | 52 % |

**In this model, no.** More contrast gives *fewer* colour boundaries, not
more: the low-tension inks (the blue here) spread over their neighbours as a
thin veil (blue over yellow reads green, over magenta violet), which softens
and hides edges. At ×3–×6 the drops' rims also break into radial, starburst
fingers. The curls come from the knife and from striped drops twisting as they
land (the `swirl` dial, which is phenomenological, not simulated). Two caveats
are worth knowing: the grid cannot resolve curls finer than ~0.1 mm, and the
inertia of the impact itself (a real source of rotation) is not simulated in
the thin-film model. Opacity and viscosity, not surface tension, are what keep
the swirls visible while the ink dries.

## Round 3: colours after the fact, splash-back, skids, trains, sprayed flow aid

* **Recolouring** (`inksim/recolor.py`, `render_stills.py --ink`,
  `palette_sheet.py`). Colour enters only the renderer, so a finished piece can
  be redrawn in new colours from its saved state: ~15 s for a 768 px preview,
  1.5-3 min for a 3072 px print. Details under Running.
* **Splash-back** (`basilisk/splashback.c`, `basilisk/splash_figure.py`). A
  1.5 mm drop at 0.77 m/s (3 cm fall) into a 1 mm puddle of the same ink, for
  1.5, 15 and 45 mPa·s, level 9 (20 µm cells), with every separate piece of
  liquid logged every 0.25 ms. No drop is thrown back up: the crater reaches
  the card and refills without a jet. The only piece above the surface is a
  0.06 mm speck at 15 mPa·s from a bursting entrapped bubble (3 cells across,
  so near the resolution limit). Partial coalescence, the other route to
  "drops of decreasing size", needs Ohnesorge below ~0.02-0.03 and a landing
  slow enough to rest on the surface first (We ~ 1, ~0.2 m/s for a 1.5 mm
  drop): a 3 cm drip lands ~4x too fast and the round-2 inks are ~10x too
  viscous. So stacked drops are modelled as **trains** of drips instead.
* **Sideways speed** (`Slide`, `slide_distance` in `inksim/scene.py`). A drip
  leaving a moving knife lands with the knife's sideways speed U and skids
  U (D/V + rho h H / mu) (the impact time, then a viscous stop); the film
  round it follows a Hele-Shaw dipole flow, solid translation inside the
  puddle, depth-weighted (Couette profile). The map is composed over short
  steps and applied with one interpolation; it preserves area to ~1 %.
  Skid study (`scenes/skid_study.toml`, 384 cells, `out/skid_*`,
  `out/skid_study.json`): four 1.7 mm drips along a line at U = 0, 0.3, 0.6
  and 1.0 m/s skid ~0, 1.0, 2.1 and 3.5 mm. Colour-boundary length in the
  drips' region at 10 s (dry): 1.23, 1.30, 1.29, 1.25 /mm, i.e. +6, +5, +2 %.
  The skids make comet tails and feathered streaks but no eddies. That is
  expected: in a 0.1 mm film, friction on the substrate suppresses wake
  vortices (shallow-wake parameter S = 6 nu D / (U h^2) is ~4 even for
  water-thin ink, and ~100 at x30; shedding needs S below ~0.5).
* **Trains of drips**: several drips from one spot, each smaller, landing on or
  beside the first; same inks, similar stripes and speed.
* **Sprayed flow aid**: bursts of many small drops (log-uniform sizes),
  landing at ~1.5 m/s.
* **Equal surface tensions** (`sigma_contrast = 0`) in the new scenes, the
  match picked in round 2.
* **The round-3 pieces** (`scenes/sweep.toml`, `scenes/hover.toml`): the
  flow-aid recipe (opaque inks, x30 viscosity, set in ~7 s) on white card, with
  24 sprayed flow-aid drops of 0.12-0.4 mm in three bursts between 5 and 6 s.
  - `out/sweep`: the knife moves as it drips. 10 drips at 5 spots, 0.8-2.0 mm,
    land at 0.3-0.8 m/s sideways and skid 0.4-2.9 mm; three spots get one or
    two smaller drips after the first. Comets with feathered bands.
  - `out/hover`: the knife hovers over 4 spots. 16 drips in trains of 3-5,
    1.8 mm down to 0.4 mm, skidding 0.06-0.7 mm. The stacks dry as nested
    rings and spirals; two spots merge into the big spiral.
  - `out/sweep_nospray`, `out/hover_nospray`: the same pieces without the
    spray, resumed from the 4.9 s state with the spray moved past the end
    (command under Running). On the thick drips the sprayed drops spread wide
    and their cells crowd into large glassy domes, so both versions are kept.
  - Run times at 1024 cells, two pieces side by side on 2 cores each: ~2 h 20
    min per piece with the spray (~55 min to 4.9 s, ~1 h 25 min after it);
    ~1 h 5 min without; each no-spray version took ~12 min from the saved
    4.9 s state.
  - Recoloured at full size from the saved states (~1.5 min each):
    `out/sweep_nospray/stills/state_t14.00_full_earth.png`,
    `out/hover_nospray/stills/state_t14.00_full_blue_gold.png`; six colour sets
    side by side in `out/sweep_nospray/palettes.jpg` and
    `out/hover_nospray/palettes.jpg`.
* Old scenes keep their random draws (the new draws only happen when the new
  keys are present), so they give the same pieces; the solver fix below
  changes their numbers slightly, most at print size.
* **Solver fix: grid-scale ripples in thick drops.** In ~0.2 mm drops at large
  time steps (20-50 ms), a checkerboard ripple in h grew until the step-size
  control cut the step, then decayed, over and over; at ~1 um it showed as fine
  diagonal lines in the gloss of the first sweep print. Cause: h is updated from
  the fluxes of the implicit solve, so the multigrid residual is an error in h,
  and a grid-scale bump dh makes the right-hand side ~ lam dh with
  lam = dt M sigma 64 / dx^4 (1e7-1e9 at 20 um cells), while the tolerance
  was 1e-6 of the right-hand side. It is now min(1e-6, 0.02 / lam), and the
  solve no longer stops after one cycle without progress (stiff solves converge
  unevenly). Ripples now shrink ~100x per step; with no blow-ups the step stays
  at its cap late on, so the late phase takes ~3x fewer steps for 2-3x the
  multigrid cycles. Round-2 prints: the flow-aid state peaked at 0.16 um at 4.9 s
  and was 0.06 um by 14 s, not visible in the print.

## Round 4: the part-merging regime, smaller and later flow aid, fanned drips, dark sets

* **Partial coalescence, tested** (`basilisk/splashback.c`, runs `basilisk/pc-*`,
  figure `basilisk/coalesce.png`, movie `basilisk/coalesce.mp4`). Drops land
  at 0.19 m/s (a 1.8 mm fall) on wet ink of their own kind, level 9 (20 um
  cells), every separate piece of liquid logged every 0.25 ms:
  - 1.5 mm drop, 1.8 mPa·s (ink straight from the bottle, 30x runnier than
    the prints), 1 mm pool (`pc-1.8`): the drop drains into the pool, its top
    stretches into a column, and at 4.75 ms a 0.61 mm daughter (0.41 of the
    parent) pinches off. It lands back at ~5.6 ms and merges. No second
    daughter at this resolution (it would be ~15 cells across).
  - The same drop on a 0.3 mm layer (`pc-1.8-d0.3`): the neck forms and
    nearly pinches off at 4.8 ms, then drains back. A near miss.
  - 1.5 and 2.1 mm drops at 5.4 mPa·s, 10x runnier than the prints
    (`pc-5.4`, `pc-5.4-D2.1`; Oh 0.030 and 0.025): the column rises and falls
    back. Complete merging.
  - A 0.1 mm film, as in the prints, is not resolved at this grid: it tears
    into fragments (`pc-1.8-film0.1-torn`, kept but not used).
  - So a cascade needs ink about as runny as straight from the bottle (for
    these sizes Oh below ~0.02: gravity lowers the textbook 0.026 at
    Bo ~0.1-0.25), a landing of ~0.2 m/s or less, and wet ink at least about
    a third as deep as the drop is wide. On wet paint as thin as the prints'
    it can't happen, so the stacked drops in the originals are most likely
    repeat drips (trains), as modelled since round 3. Round 3 said 10x
    runnier would do; these runs say 30x, plus a deep pool.
  - The cascade rule in `make_art.py` now checks all three
    (`coalescence_*` in `inksim/materials.py`); `cascade = { force = true }`
    turns it on regardless, as an effect.
  - Cost: ~0.5 ms of impact per minute per run on 1 core, four runs side by
    side (~20 min for 10 ms). Level 10 ran ~4x slower and was stopped.
* **The requested regime as a piece** (`scenes/coalesce.toml`, `out/coalesce`):
  the hover piece (same seed, drips and inks) with ink 10x runnier
  (`viscosity_scale = 3`) and drips falling 1.8 mm (0.19 m/s). No daughters,
  per the runs above. Result: no daughters (16 drips, Oh 0.028-0.059). The
  drips spread to ~1.5 diameters on landing (1.1 for the thick ink) and by
  4.9 s have levelled to 0.10 mm at most (thick ink: 0.20 mm), so the stacks
  spread wider and blur into each other: the thin rims fade into the magenta
  and skidded bands feather into sawtooth flames. As many steps as the thick
  piece to 4.9 s (1538 vs 1537), 1840 to 20 s; 2 h 27 min with two other runs
  alongside, including a ~10 min pause.
* **Flow aid, smaller and later.** Tested on a 5.1 mm square of the hover piece
  at full resolution with `spray_test.py` (3-6 min each instead of an hour):
  - The size of a flow-aid cell is set by how runny the ink still is where the
    drop lands, not by the drop's size. A flow-aid drop lowers the surface
    tension where it lands, and the ink is pulled away from it until the ink
    sets. At 5 s, drops of 0.04-0.12 mm open cells of 1-1.5 mm, nearly as wide
    as the round-3 drops of 0.12-0.4 mm, whose cells merge into one large
    bloom. At 9 s: still ~0.6-1 mm. At 14.5 s, when the drips are 20-60 times
    thicker than wet, the same drops open crisp, dimpled cells of 0.2-0.4 mm;
    at 20 s, when they are set, faint dots.
  - Diluting the flow aid further (41 instead of 38 mN/m) barely changes it.
  - A sprayed drop now pushes aside at most its own volume of ink
    (`spray_crater_max`). This hardly changes the cells, but stops a tiny drop
    digging out ~50x its volume from set ink.
  - `out/hover_late`: the hover piece sprayed with one spritz of 45 drops of
    0.04-0.12 mm at 14.5 s, resumed from its 14 s state. The drops land
    together (`bursts = 1`, `burst_s = 0`); a real spritz spreads them over
    a few hundredths of a second, less than a cell takes to open. Each
    landing resets the time step to 1e-5 s, after which it may grow only
    1.25x per step, so drops landing one by one cost ~50 steps each: ~2,300
    steps, over 2 h here, for 45. Result: the larger drops open crisp cells
    ~0.3 mm across with fringed rims and a dimple; the smallest leave pale
    rings or dots. 340 steps, 36 min on 2 cores (6 of them replaying the
    drips).
  - Pieces stay unsprayed by default.
* **Fanned drips** (`FanDrop` in `inksim/scene.py`, `pattern = "fan"` in
  `[drips]`), after the reference photos: the colour bands of a drop run as
  rays meeting at one point, often off-centre. As a drip pinches off the
  knife, its neck stretches the colour boundaries toward the tail, which lands
  last. Rays from an apex up to 0.6 radii off-centre, the knife's stripes
  repeated 2-4 times round it, gently curved. A drawn pattern, like the
  stripes' twist; the landing, spreading and stacking are simulated. Fan
  parameters use their own random stream, so a scene keeps its drips.
  `scenes/fans.toml`, `out/fans`: 12 drips at 4 spots (trains of 2-4,
  2.5 mm down to 0.6 mm) in navy, teal, dusty pink, cream, black and
  grey-blue. The lower stack keeps a clear fan; elsewhere later drips push the
  rays into streaks and lobes, and the rays come out softer and fewer than in
  the photos. 2 h 11 min on 2 cores, with two other runs alongside. In the
  ember set: `out/fans/stills/state_t14.00_full_ember.png`; five dark sets:
  `out/fans/palettes_dark.jpg`.
* **Ranked colour sets** (`palette_colors` in `inksim/recolor.py`;
  `render_stills.py --palette FILE:NAME`; `palette_sheet.py`). A set can list
  its colours from background to accent (`ranked = [...]`); they go to the
  inks in order of how much of the piece's surface each covers (top layer, in
  the view). One set then suits pieces whose inks play different parts: in the
  hover piece magenta and yellow cover 48 % and 33 %, in the sweep piece the
  five inks 15-24 % each.
* **Dark sets** in `scenes/palettes.toml`: midnight, ember, slate, nocturne,
  noir, each a dark ground, a second colour for the swirls, a light highlight,
  an accent and the darkest colour for thin lines. Sheet:
  `out/hover_nospray/palettes_dark.jpg`; prints:
  `out/hover_nospray/stills/state_t14.00_full_{midnight,noir}.png`,
  `out/sweep_nospray/stills/state_t14.00_full_nocturne.png` (~3 min each).
  Opaque black (opacity 1) can't go darker than ~#222 here.
* `make_art.py --resume` into a new folder now reads the run log next to the
  saved state, so a variant needs no copying first.

## Round 5: colour finer than the grid, pearl that flows, beads, a late spritz

* **Fine lines without a finer flow grid** (`[canvas] fine_lines = true`;
  `inksim/maps.py`). The flow stays on its grid (20 µm cells at 1024), but each
  bit of ink also carries where it came from: the base film's ink remembers its
  position (and depth) before the knife dragged it, each drip's ink its position
  inside the drip. These "material maps" are four extra fields per drip (and for
  the base film) in each of the 6 layers: the share of that drip's ink, and that
  share times its original x, y and depth. They are moved with the same fluxes,
  by the same transport kernel, as the colour itself, on patches that grow with
  the drip. The renderer then draws each pixel's colour from the original
  patterns (the puddles' edges, the knife's lanes, the fan rays) at the carried
  origin, so lines stay as sharp as the patterns themselves: hairlines a few µm
  wide in a 3072 px print, instead of colour smeared over two cells.
  The edge between two drips' inks falls where their shares cross 1/2,
  sharpened as `phi**16` (`fine_lines_sharpen`; 4 left soft halos round the
  drops). The flow is unchanged: a piece with and without `fine_lines` has the
  same shapes, and states from such runs still render the old way with
  `render_stills.py --coarse`. Cost: the first 2 s of the fans scene at 256 cells (all its landings) took
  195 s instead of 122 s, the same 586 steps: about 1.6x the run time. Prints take
  about 5x longer to render. At print size the two round-5 pieces took 1 h 40 min
  (`pearl_fans`) and 1 h 44 min (`fans_fine`, the round-4 fans with fine lines)
  on 2 cores each, side by side; `fans_fine` took the same 1,739 steps as round 4
  and saved the same heights. A 3072 px print took 12-21 min on 1 core with the
  machine busy.
  - Where three inks interleave at the grid scale, the shares carried by the
    transport no longer add to exactly 1 (0.87-1.10 in 0.8 % of cells after
    0.3 s of flow); the renderer normalises them.
* **Hairline streaks in the fans** (`[drips] fan_streaks`): on average this many
  thin lines of the drip's other inks inside each stripe (a knife's paint is
  itself streaked). The round-5 scene uses one per stripe, with 4-6 stripes
  repeated 3-6 times, and narrower knife lanes in the ground (0.15 mm).
* **Pearl that moves with the ink** (`pearl = 0.5` on an ink). Pearlescent
  (mica) flakes are tiny mirrors inside the ink. With `fine_lines`, each flake is
  treated as a bit of surface carried by the flow: its normal turns with the
  deformation since the ink was laid down, n ∝ Jᵀ n₀, where J = ∂(origin)/∂(position)
  comes from the material maps (including the vertical shear between layers and
  the knife drag of the base film). Shear lays flakes down, a drop's dome tilts
  them with its surface, and the impact leans them toward the drop's centre.
  Their reflection of the studio is drawn as a satin lobe (averaged over the
  local spread of orientations, 3x3 Gauss-Hermite) plus grain (one flake per
  pixel), refracted out through the ink surface and tinted by the pigment
  around them. The first version spread flakes over ~30° and tinted their
  reflection mostly white, which laid the same pale wash over every pearl ink;
  with ~15° for poured ink (6° for drips) and a reflection tinted by the ink,
  the darks stay deep and the sheen runs in streaks along the flow.
  The numbers are new assumptions (`pearl_*` in `inksim/materials.py`).
* **A late spritz on any piece** (`[spritz]`, `make_art.py --spritz T`): one
  burst of 45 fine flow-aid drops (0.04-0.12 mm) at T, added to a finished piece
  by resuming from one of its states. It has its own random stream, so nothing
  before T changes, and a scene without flow aid gets it loaded for the spritz.
* **Beads** (`[beads]`, `--beads T`; `Beads` in `inksim/scene.py`). A drop that
  lands where the ink has skinned over (its viscosity up ~1000x) sits on it as a
  spherical cap at its contact angle instead of joining it. Clear drops (water,
  60°) become lenses that magnify the ink under them and catch the softbox and
  the ring light; late ink drips (35°) become striped domes whose fan rays meet
  at the tip, as in the first photo. Where the ink is still wet, water mixes in
  (not simulated) and drips land as usual. Beads are drawn by the renderer from
  a list saved with each state; they don't flow, and their evaporation isn't
  followed.
* `make_art.py` now writes `scene.json` (the settings with command-line
  overrides applied) next to `scene.toml`; `render_stills.py` reads it, and has
  `--set` (e.g. `--set inks.white.pearl=0.5`), `--coarse`, `--sharpen` and `--smooth`.
  A `--crop` is drawn afresh, not cut out of the print: it focuses on its own median height and, with
  pearl, draws its own mica, so its blur and fine sparkle differ a little. For a detail exactly as printed,
  cut it out of the print.
* `[materials]` in a scene file (or `--set materials.NAME=VALUE`) changes any
  parameter of `ASSUMPTIONS.md` for that piece; `log.json` records it. The
  `pearl_*` ones work at render time, so the first, brighter sheen comes back
  on a finished piece with `--set materials.pearl_tint_white=0.35
  --set materials.pearl_tilt_poured=0.5 --set materials.pearl_tilt_drop=0.15
  --set materials.pearl_tilt_floor=0.05` (see `scenes/README.md`). The first
  trial also had more pearl in the teal and pink: add
  `--set inks.yellow.pearl=0.5 --set inks.magenta.pearl=0.3` to match it
  (`out/pearl_fans/stills/state_t14.00_full_first_sheen.png`).

## Round 6: more inks, blended before the drips; new palettes; finer lines

* **A pre-blended base** (`[base] kind = "bands"`; `GradedBands` in
  `inksim/scene.py`). In the photos, several colours grade into each other
  before the drips land, still striated, as if the inks had been laid down
  side by side and the joins worked with the knife. Now the base can be laid
  in bands: they run across a direction, bent by a smooth random warp (so they
  swell, narrow and close into islands), and take the inks of an ordered list
  (`order`, a ramp such as light to dark) by a walk along it, so neighbouring
  bands are neighbours in the ramp. Each join blends its two inks over its own
  width (`blend_mm`); some stay sharp (`sharp_share`). Crisp accent puddles
  (black, say) can sit on top. The knife strokes are then dragged over the
  bands as before, and that is what striates the blends: dragged along the
  bands it pulls each lane a different distance, so a blend becomes long
  graded streaks; at a slant it marbles them; straight across it combs every
  join into flame-like fringes. A blended join is a true mixture of the two
  inks (the renderer mixes their pigments), not lamellae finer than a pixel.
  `base_preview.py` shows a scene's base in a few seconds, with `--vary` for
  one tile per setting and `--drips` to outline where the drips will land.
* **More inks.** The four new pieces use nine inks each (round 5 used six),
  plus the mixtures in every blend. In a side-by-side test at 256 cells on 2
  cores each, a 9-ink piece took 0.154 s per step and the 6-ink round-5 piece
  0.134 s: about 15 % more.
* **Partly blended stripes in the drips** (`[drips] fan_blend`): a share of
  the joins between a drip's stripes grade over part of a stripe, as if the
  paint on the knife had been partly mixed too.
* **Even finer lines** (`[[stroke]] hairline_mm`, `hairline_contrast`): much
  finer lanes on top of a knife's lanes (a nicked blade, paint that is itself
  streaked), drawn from their own random stream; they leave no relief.
  `dusk.toml` uses knife lanes of 0.08 mm (0.15 in round 5) with hairlines
  15 µm across, 4-8 repeats of each drip's stripes and two hairline streaks per
  stripe.
* **The same drips at any grid size.** The base film's roughness used to draw
  cells² numbers from the main random stream before the drips were placed, so
  a 256-cell quick look had different drips from the 1024-cell print. Scenes
  with `kind = "bands"` (or `[canvas] same_drips_any_grid = true`) give the
  roughness its own stream, so a quick look shows the print's layout; older
  scenes keep theirs. `make_art.plan_drips(cfg)` lists a scene's drips without
  running it.
* `--set` can reach into a list of tables: `--set stroke.0.travel_mm=3`.
* Run times at 1024 cells, one core each, four side by side: ember 1 h 25 min
  (5 drips, 1,041 steps), orchid 1 h 55 min (5 drips, 1,391), dusk 2 h 10 min
  (12 drips, 1,591), forest 2 h 22 min (10 drips, 1,747). The late versions
  (spritz at 14.5 s, beads at 19.9 s, to 20 s) took 37-48 min each, including
  replaying the drips; each 3072 px print 18-23 min on one core.

## Round 7: less regular bands

* In the originals some bands are wide and near-monochrome, or a slow gradient,
  and other stretches are finely striated. With `[base] fine_share` > 0 a smooth
  random function across the bands marks that share of the ground as fine: there
  the bands are `fine_band_mm` wide (0.03-0.2 mm) and the walk along the ramp
  mostly turns back (`fine_persist`), so two or three neighbouring inks
  alternate, with mostly sharp joins (`fine_sharp`). Elsewhere the bands are as
  before, and `blend_rel` lets a wide band grade all the way across. Wide and fine
  alternate every 4-5 x `stretch_mm` across the bands. A wide band ends where a
  fine stretch begins, so wide bands don't swallow them.
* A long knife drag combs fine stretches into zigzags, so the `_strata` scenes
  drag the knife 0.4 mm along the bands with soft lanes (it only roughens them)
  and keep the broad waves. Black accent puddles are rarer (4 %), since they no
  longer get dragged into slivers.
* `scenes/{forest,ember,dusk,orchid}_strata.toml`: the round-6 pieces with the
  same inks and the same drips on such grounds. All the new draws come from their
  own random stream, so scenes without the new keys are unchanged.
* On a drag this short the knife's hairlines no longer streak: they notch every
  band edge into a fine sawtooth. The prints are drawn with
  `render_stills.py --hairlines 0.3` (a third as strong, tagged `_soft`), which
  needs no re-run because hairlines are colour only. The scene files keep the
  values the flow ran with: the ink mix on the flow grid sets the viscosity, so
  changing them would change a re-run slightly.
* Run times at 1024 cells, one core each, four side by side: ember 1 h 18 min
  (1,031 steps), orchid 1 h 47 min (1,385), dusk 2 h 00 min (1,592), forest
  2 h 10 min (1,734), about as long as round six's. The late versions took
  32-49 min each; each 3072 px print 17-25 min on one core.

## Round 8: no more "mints"; a study matched to one of the reference photos; particles

**Why round 7 looked like mints.** Two things repeated. The drips' fans sent
the knife's stripe sequence round the apex several times (`fan_repeats`), the
same order each time, which makes peppermint pinwheels. And the ground's fine
stretches walked back and forth between two or three neighbouring inks, so
light and dark alternated like candy stripes. In the photos nothing repeats:
a drip has a few broad sectors and one or two streaky zones, and the ground is
fields of one colour family whose lines drift in darker and lighter packets.

* `[base] kind = "tones"`: fields of graded tone along a dark-to-light `ramp`
  of inks. Calm fields are one tone or a slow gradient, crossed by a few thin
  lines; lined fields hold lines 0.015-0.2 mm wide whose shade wanders from line
  to line (an AR(1) walk, so packets) and whose widths wander too. A `plan` lays
  chosen fields where wanted. Lines are mostly mixes of neighbouring ramp inks,
  so neighbours are shades of each other rather than alternating colours.
* `layout = "load"` for a drip's fan: the knife's load laid out once round: a
  few broad sectors (one may shade into another ink across its width) with
  hairlines through them, and streaky zones of many thin stripes with
  log-normal widths, never the same ink twice in a row.
* `[[stroke]] kind = "stir"`: a random area-keeping flow, the ground worked as
  it was laid, so lines bend, crowd and thin without crossing.
* `[speckle]`: fine dark grains in the light inks (the photo has ~17 per mm²,
  20-30 µm), in the ground and the drips.

**The study.** `scenes/match1_thick.toml` sets out to match the first
reference photo by eye (the photo is not included). Its starting conditions:
the inks sampled from the photo's colours (a ramp black, navy, slate, steel,
pale grey-blue, white; blue, cream, brown, ochre, deep teal, dusty pink and
muted red off it); the ground as seven planned fields across the picture (a
dark lined field turned across by a swirl, a slate river, black to navy, deep
blue, a thin pale river, steel to slate, and dark strata at the right edge);
two big drips where the photo has them, each followed by a smaller one landing
on it, and a small drip on the slate river, each fan given the photo's broad
sectors and streaky zones and turned to match; late ink beads on the lower
drip and clear beads.

What it needed from the model:
* **Thick drip paint** (`[drips] body`). On the round-7 model the drips are as
  runny as the ground, so they spread and level: 1.9 mm drops reach the photo's
  ~6.5 mm but end under 0.1 mm tall, flat discs. The photo's drips are domes.
  The solver now carries how much of each layer is drip paint (moved with the
  flow, like the colours) and raises the viscosity there (`drip_paint_mixing`).
  Tuning at 256 cells, by drip size at 4.9-7 s and height:

  | drip paint / ground | drop | dome width | height |
  |---|---|---|---|
  | 30x | 2.9 mm | ~10.6 mm (the two big ones merged) | 0.42 mm at 4.9 s |
  | 100x | 2.55 mm | 6.3 mm | 0.39 mm at 7 s |
  | 1000x | 3.25 mm | ~9.1 mm (merged) | 1.1 mm at 3 s |
  | **1000x** | **3.05 mm** | **~6.5-7 mm each, run together where they meet** | **0.88 mm at 4.9 s, 0.56 mm at 20 s** |

  The full 1024-cell run agrees: each big drop is 6.5 mm across and 0.83-0.89 mm
  tall at 4.9 s, and 6.9-7.0 mm across and 0.54-0.56 mm tall at 20 s; the
  small drip (1.45 mm) lies 2.75 mm across and 0.26 mm tall.

  Most of the spreading is over by ~7 s, once the paint starts to set; the domes
  then shrink as they dry. 1000x the ground's ink (~60 Pa·s) is heavy-body
  acrylic territory, plausible for paint off a knife. Real paint like that also
  has a yield stress, which would hold domes up with less viscosity (not
  modelled).
* **A skin by evaporated depth** (`[drying] skin_mm`). By the old rule a spot
  skins once its whole column has mostly set, and setting takes time in
  proportion to thickness, so ~1 mm drips would need about a minute and late
  drops at 20 s would sink into them. Acrylic skins from the top: a spot now
  also counts as skinned once 0.04 mm of water has left it
  (`skin_evaporated_mm`). All six late drops land as beads.
* **Light.** At the default light even 1 mm domes look flat: their slopes are
  only ~10-17°, and the body is lit 0.62 + 0.38 x the slope term. The photo's
  look needs a low key light from the top (`key_polar_deg = 60`,
  `key_azimuth_deg = 270`), modelling the relief strongly (`shading = 0.9`), a
  dim overhead ring (it hazed the gentle slopes) and a darker exposure and room.
  These are render settings (`[render] shading`, `[render.studio]`), so they can
  be changed on a finished piece.
* `scenes/match1.toml` is the same start on the round-7 model, for comparison.

Against the photo (k-means palettes in Lab, the photo's square crop vs the
full-size print, `out/match1_thick/stills/state_t19.95_full_study.png`): median
lightness 23.7 vs 29.3 (28.9 with particles), median chroma 11.2 vs 11.2, the
colours' mean distance from the photo's palette ΔE 7.9 (7.5 with particles,
10.8 for the first try). What still differs: the photo's domes look taller and
steeper (a yield stress, or more paint); its broad sectors twist into S-shapes
(the cream tongue) as if the drop turned while it landed, where ours twist
evenly; the ground's lines in the photo catch light at their edges (micro-relief
from inks that shrink differently as they dry; here every ink has the same
solids); the left-hand zone's horizontal streaks are only roughly placed; the
photo's two big drips stay distinct where they meet, while ours run together
(the second lands 0.5 s after the first, long before a skin; landing it later
might keep them apart, untried); the photo's blacks are deeper (darkest tenth
below L* 1.5 vs 7.3; 37% vs 23% darker than L* 15), with the black already
carbon black, so that part is exposure; and ours shows more cream (17% of
pixels at L* 60-68 vs 3.5%), the photo's cream sectors being narrower and
darker.

**Particles.** In the photo some colours are not a tint but particles. The
rust-brown patch at the right is dark grains, so dense in its heart that they
merge, scattered toward its fringe; the light paint everywhere carries fine dark
dots. Measured on the photo (about 10 µm per pixel, so the smallest are at its
limit): grains 10-30 µm across, ~60-120 per mm² in the light paint and
~150-280 per mm² at the patch's fringe. Two additions model this:
* `[[render.grains]]`: particles drawn at print resolution wherever their host
  inks are. A hashed grid gives each cell (e.g. 16 µm) one grain with a chance
  that follows the hosts' share near the surface, so the number of grains, not
  their size or darkness, follows the paint: they merge where it is
  concentrated and scatter where it is spread thin. Grains keep their size (a
  particle does not stretch with the flow; the paint carrying it does). With
  `tint` < 1 the host keeps only part of its smooth colour, so its colour lives
  in the grains, as in a paint whose pigment is coarse. They are drawn at render
  time, so they can be added to any finished piece.
* `[[base.clouds]]`: uneven patches of one ink worked into the ground before the
  drips (a smooth random field cut at a level), drawn in the bands' own frame
  and stretched along them, so a cloud follows their bends; the knife and the
  flow then streak it further.

`scenes/match1_particles.toml` is the study with a brown cloud where the photo
has its patch, an ochre glow round it, and three kinds of grains (the brown,
coarse; fine dark grains in the light inks; a faint granulation). The full-size
print adds the cloud to the finished study run at render time
(`render_stills.py --add-clouds`), so the flow did not feel it. A quick
256-cell run with the cloud simulated from the start differs from that by
2/255 per channel on average (1% of pixels by more than 20, single grains), so
the shortcut shows what a full run would.

## Round 9: new palettes and compositions; frames filled by very large drops

Four new pieces on the round-8 model (the tonal ground, thick drip paint, fans
laid out like a knife's load, a skin and late beads, the low top key light,
particles), each with its own colours and layout. Three are filled with drops by
a few very large ones landing in the first second; one covers less.

| scene | composition | colours |
|---|---|---|
| `indigo_domes.toml` | three drops of 4.3-5 mm land within 0.6 s and press into each other, two small ones land on them | indigo, ultramarine (granulating), blue-grey, misty blue, white; copper, gold, cream, rust |
| `malachite_dome.toml` | one 6 mm drop fills the middle; a 2.1 mm and a 1.7 mm one land on its edge, two small ones in the corners | black, pine, malachite (granulating), jade, celadon, ivory; gold, bronze, umber, teal |
| `oxblood_cells.toml` | seven drops of 3.2-3.8 mm packed like cells; the ground is squeezed into channels | black, maroon, oxblood, crimson, rose, blush; gold, umber, slate, teal |
| `earth_trail.toml` | a trail of drops, 3.3 mm down to 1.6 mm, across the frame; two more a moment later, one on the first drop and one to the side | umber, burnt sienna, ochre, sand, bone; turquoise, deep teal, gold; iron-oxide grains and a sienna cloud |

**Why very large drops needed a yield stress.** With the round-8 paint (1000x
the ground's viscosity and nothing else), 4-5 mm drops land as tall domes, 2 mm
at 2 s, glossy and creased. Then they slump: 1.56 mm at 4.9 s, 1.13 mm at 14 s,
run together into one low pool, and the light no longer finds them. Real
heavy paint does not flow at all under a small push. The drip paint now has a
yield stress (`[drips] yield_Pa`, a Bingham film): where the shear stress at
the bottom of the film is below it, the paint stands; above it, it flows at
(1 - r)^2 (1 + r/2) of the Newtonian rate, r = yield / stress (Balmforth &
Craster's thin-film Bingham flux). The yield stress follows the share of drip
paint in the column. A dome stops spreading at about
sqrt(2 R tau_y / (rho g)) tall; with the drop's volume that puts a 5 mm drop at
5 Pa at 8.6 mm across and 2.1 mm tall, and the 256-cell test below has it 9.0 mm
across and 2.06 mm tall at 14 s. Tests at 256 cells (three drops of 4.3-5 mm,
tallest dome):

| yield stress | 2 s | 4.9 s | 14 s | steps to 14 s |
|---|---|---|---|---|
| none | 2.00 mm | 1.56 mm | 1.13 mm | 1071 |
| 2 Pa, sharp | 2.06 | 1.67 | 1.35 | 1616 (the time step fell to 4 ms) |
| 2 Pa, 1% creep | 2.06 | 1.70 | 1.53 | 1204 |
| **5 Pa, 1% creep** | **2.30** | **2.23** | **2.06** | **1118** |

With a sharp threshold, paint just below it has zero mobility and the pressure
solve converges badly, so the paint below its yield stress now creeps at 1% of
its free rate (`yield_creep_floor`, a regularised Bingham fluid). At 2 Pa the
domes still flatten enough to look much like no yield stress at all; 5 Pa keeps
them standing, with the key light's reflection and the shading round their feet
(`drip_paint_yield_stress`, assumed: fluid acrylics are ~1-10 Pa, heavy-body
paste 100 Pa or more). In a 256-cell test, 2 Pa also makes the photo study's
domes taller (0.74 mm instead of 0.56 mm at 20 s); the study itself is unchanged.

**A deposit no taller than the drop.** Each drip is laid down as the
paraboloid the Basilisk runs show ~15-20 ms after impact, of radius
spread x D, with the spread scaled from runny ink by the Laan et al.
interpolation. That interpolation is fitted for runny drops (Reynolds number
well above 1). For paint 1000x thicker (Re ~0.05) it gives a radius of only
~0.35 D, so a 5 mm drop was laid as a column 14 mm tall, about 3x taller than
the drop itself, which then slumped violently. A drop that thick barely
deforms on impact, so `[drips] deposit_height = 1.0` widens the deposit until
it is no taller than the drop (radius >= sqrt(1/3) D,
`drip_deposit_max_height`; off unless a scene sets it, so earlier pieces are
unchanged). The domes come out the same or a little rounder (1.54 vs 1.41 mm at
4.9 s for the seven-drop piece at 256 cells). The time saved is in the opening
slump: the indigo piece at 256 cells takes 662 steps to 4.9 s instead of 1035,
and at full size a first try without the cap was still in its first 0.01 s
after 20 minutes.

**A softer softbox edge.** On a big dome, the key light's reflection is the
softbox's outline, a hard-edged shape that looked pasted on where it crossed
black paint. `[render.studio] key_soft` is the share of the softbox's half-width
that fades out (0.15, crisp, as before; the new pieces use 0.35).

**The full-size runs.** At 1024 cells (20 µm), with the four running side by
side on one core each, the pieces took 7.6-9.9 h each, against 14-25 min
at 256 cells. Most of that went on the first second or two, while the big
drops slump. The time step is limited by how far paint may move in one step,
and the fastest flow is at the slumping domes' edges, which the full grid
resolves four times more sharply. So the step stayed near 0.5 ms (about a
tenth of the 256-cell step) through most of the first second, and each step
took ~7.4 s, half of it in the pressure solve's 40 multigrid cycles. After
their first 0.65-0.76 s (3.35 h) I stopped the four runs at a checkpoint and
resumed them with a larger target Courant number, `--set physics.cfl=0.45`
(`[physics] cfl`, new; the default is 0.35, and the step is still halved
whenever it would reach 0.9). In a 23-step test that went 1.37x further per
step, with the largest Courant number 0.74 and no halvings, and over the next
20 minutes the runs went 1.2-2x further than over the 20 before. The
container restarted once, at 04:40, which stopped all four; they resumed from
their 20-minute checkpoints, saved three minutes earlier.

| piece | steps | run time | frame covered at 20 s | domes at 20 s: across / tallest, mm |
|---|---|---|---|---|
| `oxblood_cells` | 4927 | 9.9 h | 75% | 6.8 / 1.30, 6.5 / 1.25, 6.1 / 1.16, 6.1 / 1.14, 6.0 / 1.14, 5.8 / 1.06, 5.8 / 1.06 (all seven still separate) |
| `indigo_domes` | 4430 | 9.0 h | 66% | 9.1 / 1.90, 8.3 / 1.68, 8.0 / 1.57 |
| `malachite_dome` | 4102 | 8.4 h | 46% | 11.0 / 2.35, 2.4 / 0.26, 2.0 / 0.19 |
| `earth_trail` | 3682 | 7.6 h | 36% | 6.1 / 1.15, 4.8 / 0.82, 4.4 / 0.74, 4.0 / 0.61, 2.9 / 0.37 |

Across is the equivalent diameter of a dome's footprint (where the column is
more than half drip paint); drops that ran together, such as a small one
landing on a big one, count as one dome. Between 4.9 and 20 s the domes widen
by only 0.1-0.3 mm and lose 10-20% of their height (the smallest up to a
quarter), about the share of their volume that dries off: the yield stress
holds their shape. The
malachite dome is the tallest ink in any piece so far; before this round
nothing stood more than 0.9 mm.

**A focus stack.** At f/8 and life size only about 1 mm of height is in
focus, and the renderer focuses on the median height in view, the ground. In
the first prints the tops of the 2 mm domes came out soft, which hid their
stripes, grains and beads at 100%. Macro photographers shoot a subject like
this as a focus stack: several frames focused at different heights, merged so
that each spot comes from the frame where it is sharpest.
`[render] focus_stack = 8` (or `render_stills.py --focus-stack 8`) renders
that: 8 focus planes spaced evenly from the ground to the tallest ink in view,
each pixel blurred by its distance to the nearest one. 1, the default, is the
single shot, so earlier pieces are unchanged. The prints are
`out/<piece>/stills/state_t19.95_full_stack.png` (3072 px); the single-shot
prints, `state_t19.95_full.png`, are kept for comparison.

## Round 10: blobs that form themselves

From round 4 to round 9 each drip got its colours from a drawn fan of stripes, the
"pinwheel". Now no pattern is drawn. The paint starts as plain dabs on a palette,
and what a blob looks like follows from what is done to that paint before it
reaches the wet ground, in small simulations of their own (`inksim/formation.py`).
The film simulation takes over from there, as before. (Only the dark specks and
the late clear beads are still placed by hand or at random.)

| scene | how its blobs form | colours |
|---|---|---|
| `tidal_thread.toml` | a thread of paint poured from a moving knife (150 mm of it, 0.8 mm thick, in 2.4 s) lies in coils, loops and waves; 0.5 s later a finer one (127 mm, 0.26 mm thick) crosses it | navy, prussian blue, sea green, aqua; ivory, saffron, vermilion; black and aubergine ground |
| `moss_planets.toml` | seven piles of 5 to 39 small drops that fell on one another, each drop from another spot of a partly mixed palette | black, umber, forest, moss, jade; ivory, sage, yellow, rust |
| `wine_marble.toml` | five lumps scraped off a partly mixed palette | black, cherry, wine, slate; cream, gold, rose, steel, teal |
| `night_shells.toml` | six drops that filled while hanging from the knife, their tails coiled on top | black, midnight, violet, ultramarine, teal; pearl, lilac, rose gold, gold |

**It starts on the palette** (`[palette]`). 24-32 dabs of plain paint sit side by
side, and the knife is drawn through them 7-10 times. The paint is so thick that
nothing is thrown about: it creeps round the blade and stops when the blade
stops. That flow is solved exactly for a stiff blade in a layer that drags on the
palette, and every point is traced back through all the strokes to the dab it
came from, so a line never blurs however thin it gets. The stretching is very
uneven: after the 8 strokes of `wine_marble` the median is 10x, a quarter of the
paint is below 4x and a twentieth above 250x. That is where the wide plain areas
beside fine striations come from, without anyone choosing band widths. `palette_view.py` shows a scene's
palette, stroke by stroke, and where each blob's paint was taken from.

**Five ways off the knife** (`pattern` in `[[drip]]`; settings in
`scenes/README.md`):

| `pattern` | what happens | the physics behind it |
|---|---|---|
| `hang` | paint drains along the blade into a drop hanging from its edge. The drop fills through its neck, breaks off, tips a little and lands; the thread it drew out behind it comes down on top in coils | paint enters at the top of the drop and pushes what is there down and out; the neck thins into a thread and breaks (Eggers & Dupont 1994) |
| `coil` | a thread of paint poured from a height coils where it lands, like honey, and the pile slumps under its own weight as it grows | coil size and speed from the balance of bending and gravity (as in Nagahiro & Hayakawa 2008) |
| `drizzle` | the same thread from a moving knife: loops and coils where the knife is slower than the thread falls, waves near that speed, a straight line above it | the geometrical rope model of Brun, Audoly, Ribe, Eaves & Lister (2015) |
| `stack` | small drops fall on one another. Each pushes the ones under it aside | the area-preserving map of paint marbling (Jaffer 2018), with each drop sinking in by most of its footprint |
| `dollop` | the knife scrapes a piece of the palette together into a lump and drops it as it is | the palette's own pattern, squeezed and sheared as it comes off the blade |

Sources: Eggers & Dupont, J. Fluid Mech. 262, 205 (1994), arxiv.org/abs/physics/0110081;
Nagahiro & Hayakawa (2008), arxiv.org/abs/0802.1575; Brun et al., Phys. Rev. Lett. 114,
174501 (2015), arxiv.org/abs/1410.5382; Jaffer, "Oseen Flow in Paint Marbling",
arxiv.org/abs/1702.02106.

**What came out.** A hanging drop makes a petalled, pinwheel-like pattern by
itself: the paint enters through one neck, so every colour ends in one point, and
where the drop broke off it carries a small coiled button. The coiled pile swirls
like a galaxy. Threads, piles of drops and lumps look nothing like pinwheels.

**What it needed**

* *Lines finer than a print pixel.* A blob's inside is kept on 12 levels of
  columns 6 µm apart, and its visible skin as ink samples 1.5 µm apart, each one
  ink or another, never a blend. A first version kept blends per 6 µm column, and
  at 100% its lines had saw-teeth and its hairlines broke into dashes.
* *What is on top stays on top.* The surface of a liquid is made of the same paint
  all the time, so the film's top layer now always shows a blob's skin. Before, the
  layer's mean depth in the blob decided between skin and inside. Where the paint
  is thin, as in the fine thread and at the rims, that depth hovers at the limit,
  and hairlines broke into dots one flow cell apart.
* *A smoother yield test.* The drip paint stands still where the stress is below
  its yield stress. Tested cell by cell, noise in the stress left rings of still
  and flowing paint inside the domes. The stress is now averaged over 0.1 mm
  first (`[drips] yield_smooth_mm`, off unless a scene sets it).
* *Colour seen where it is.* The renderer looks up colour along the bent line of
  sight, and took it from halfway down the film. That is right for a tenth of a
  millimetre of translucent ink. In a 2 mm dome of opaque paint it looked 1 mm
  deep, so every ripple of the surface shifted the lines, and neighbouring tiles
  of a print could disagree. It now uses the mean depth light comes back from:
  half of a thin translucent film, a few hundredths of a millimetre of opaque
  paint. A late ink bead on a tall dome also covers what is under it now; before,
  its thin cap was blended into the paint below. This changes re-renders of
  earlier pieces a little.
* *Beads that catch the light.* With the depth right, the clear beads turned out to
  be drawn too plainly: a bead bends the light coming in as well as the view going
  out. Rays from across the softbox are now traced through each bead, a spherical
  cap, to the paint (`bead_light = true` in `[render]`, off unless a scene sets it).
  They gather into a glow on the side away from the lamp, up to 2.5x the plain
  light, with a soft shadow beyond. Checked: a bead with no refraction changes
  nothing (4e-7), light from straight above matches the exact formula to 0.7%, and
  the shadow's reach matches the geometry to one map cell (0.025 bead radii). Each
  piece has 12-13 beads, placed when it was printed (`--beads-from`).
* *A faster solver.* Same numbers (to 2e-13), 2.2x faster per step at 1024 cells
  (4.37 to 2.00 s on one core): each colour of the red-black multigrid has arrays
  of its own, a cycle's four half-sweeps run in one pass over the rows, and the
  flux and filter loops are merged.
* *Blobs formed ahead.* A run forms its blobs before the flow starts and keeps
  them in `out/_blobs/`. `python make_art.py scenes/X.toml --form` does only that,
  in a process of its own; laying a frame-wide thread takes 3 GB for a moment.

**The full-size runs.** At 1024 cells, four side by side on one core each:

| piece | steps to 20 s | run time | what stands on the ground at 20 s | cover |
|---|---|---|---|---|
| `tidal_thread` | 1566 | 1 h 24 min | ridges up to 0.56 mm tall | 79% |
| `wine_marble` | 2379 | 1 h 50 min | domes 5.0-10.1 mm across, up to 1.88 mm tall | 70% |
| `night_shells` | 2785 | 2 h 3 min | domes 2.4-8.7 mm across, up to 1.48 mm tall | 70% |
| `moss_planets` | 4263 | 3 h 16 min | domes 2.4-8.7 mm across, up to 1.43 mm tall | 77% |

Round 9's pieces took 7.6-9.9 h. Each 3072 px print then takes 15-20 min on one
core. The five ways and the old fan, compared on one ground with 256 cells, are in
`out/m10/t10_*`. Memory is the limit on this machine (13.7 GB for everything): a run holds
about 3-3.6 GB, and 1.5 GB more for a moment when a blob lands, so three runs and a
print fit side by side, and four with little to spare.

## Round 11: coils from a knife that runs dry

One new full-size piece, `scenes/ammonites.toml`, for the one way off the knife that
had none yet: eight coiled pours of thick paint, the small ones landing on the big
ones. Two loads of paint: black, umber, garnet, flame and copper; and black,
viridian, peacock, indigo and opal; both with gold and bone.

**The knife runs dry** (`runs_dry` in a `coil` drip). Round 10 poured a coil at one
steady rate, so each turn was as wide as the one before and the stripes repeated. A
knife holds only so much. The layer on it drains under its own weight at a rate that
goes as its thickness cubed, so when a pour uses the share d of the load, its flow
falls as (1 - d v)^3 while the share v of it is poured. A slower flow falls as a
thinner thread, and coils tighter: the coil radius goes as (nu Q / g)^(1/4) (Nagahiro
& Hayakawa 2008). The biggest coil here (a 5.4 mm drop's worth, d = 0.5) is 53 mm of
thread poured in 0.41 s: 1.70 mm thick at first and 1.07 mm at the end, in 7.6 turns
that narrow from 3.0 to 1.8 mm. The pile spreads as it grows and carries the first
turns to the rim, so broad bands end up outside and finer lines inside.

* Fast pours look best (400-600 mm3/s for the two biggest): a thick thread makes few,
  wide turns that overlap like petals. By the same draining law that takes a heap of
  paint about 5 mm thick on an 8 mm edge, a generous load.
* With d above ~0.7 the last lines are too fine to see and blend into gradients.
* The thread's ends are rounded, its width changes smoothly along its length, and the
  pile is cut along the thread's outline (smoothed over 0.06 mm) with a rounded foot
  (0.25 mm). Steady pours are laid exactly as in round 10: checked sample by sample
  for `coil`, `drizzle` and `hang`.

**Coils on coils.** In the reference photos a big drop often carries a smaller one near
the point where its stripes meet, and sometimes a still smaller one on that. Partial
coalescence cannot make those in paint this thick (round 4), so repeated drips on one
spot are the likelier cause. Here the small pours land 2.4-3.4 s in, off-centre, on
paint that is still wet.

**Why lines kinked near the rims.** Round 10's domes have small kinks in their lines
within ~0.4 mm of the rim. This file blamed the steep edge a blob is laid down with.
That was wrong. A test of one 2.2 mm drop at full resolution, changing one thing at a
time (sideways shift of straight lines in the outermost tenth of the radius, 20 ms
after landing, rms):

| drop | shift |
|---|---|
| as in round 10 | 32 µm |
| no lobes on its edge (`crown = 0`) | 2.5 µm |
| with the lobes, and a soft foot 0.2-0.7 mm wide | 25-4 µm, but 24-34 µm a little further in |
| with the lobes, on the ridges the knife leaves in the ground at t = 0 | 55 µm |

Every landing drop had a slightly lobed edge (3% of its radius), which stands for the
crown that runny ink throws up on impact. Thick paint lands at a Reynolds number below
1 and throws up no crown. `crown = 0` in `[drips]` turns the lobes off; older scenes
keep them, so they still make the same pieces. Coils and poured threads are laid
without pushing the ground aside and never had lobes. They do bend on fresh knife
ridges (133 µm after 50 ms, against 13 µm on level ground). Surface tension levels
those quickly, and nothing lands before 0.3 s here, when 0.3% (rms) is left.

**The zigzags that are left** (*round 12 corrects this: they came from a term missing in the
model, see there*) (the big coil's upper left, for one) come from the inks'
different viscosities: 45-75 mPa·s in the ground, a thousand times that in the drips.
The coil's edge drags where it runs over a stiffer line in the ground. The big coil
alone, 0.1 s after landing; unevenness of its outward motion along that stretch of rim
(what is left after averaging over about 12° each way; paint that started 2.8-3.2 mm
from the middle; rms):

| ground | inks | unevenness |
|---|---|---|
| level, one ink | all equal | 2.7 µm |
| level, one ink | the piece's | 3.4 µm |
| the piece's, 0.3 s after the knife | the piece's | 12.6 µm |
| the piece's, 0.3 s after the knife | equal viscosity | 2.1 µm |

The grid is not to blame: with equal inks on level ground, turning the coil by 30°
turns the few µm of unevenness with it (correlation 0.76 seen from the coil, -0.11 seen
from the grid). The viscosities themselves are assumptions; `viscosity_scale` on an ink
in `[inks]` changes one.

**Grid sizes.** `cells = 640` (any size with an odd number of cells on the solver's
coarsest level) read past an array and blew up. That is fixed, and sizes that cannot
work, such as 1000, now stop with a message. Every piece so far used a size that worked,
and gives the same result as before.

**The full-size run.** 1024 cells, 3,230 steps to 20 s, 1 h 51 min on 4 cores with small tests alongside
(round 10's pieces ran on one core each). At 20 s the coils are 1.6 to 10.3 mm across and
up to 1.73 mm tall, and drip paint covers 84% of the view. The print (3072 px, 8 frames
focus-stacked, 15 clear beads) took 12 min. Its light is a little brighter than round
10's (`exposure` 1.0, was 0.72) because the paints are darker: with the old setting only
3% of the picture was above mid-grey, against 7-18% in round 10's prints. Light and
beads are settings of the print, so changing them needs no new run.

**One piece with all five ways** is laid out in `scenes/tide_pool.toml` and has only been
run small so far (256 cells, 6 min): a big hanging drop with two smaller ones stacked on
it, a coil with one on it, a pile of small drops, a scraped lump, a small coil and a fine
thread in open loops (the knife moves at about a third of the speed the thread falls at).
Its picture is `out/m11/tide_pool_q256/state_t19.95_full_stack.png`. (*Finished at full size in
round 12, with a thicker thread: `scenes/tideline.toml`.*)

## Round 12: a thread at its natural size, and strands that sink into each other

One new full-size piece, `scenes/tideline.toml`: all five ways off the knife in one
frame, the layout of `scenes/tide_pool.toml` with the poured thread brought into the
same family of sizes as the drops. A big hanging drop with two smaller ones stacked on
it, a coil with one on it, a pile of small drops, a scraped lump and a small coil, and a
pale thread winding between them.

**How thick a thread is** follows from how fast the paint runs and how far it falls: its
own weight stretches it against its viscosity (`thread()` in `inksim/formation.py`; the
paint is at 8 Pa·s while it pours).

| pour | thread | lands at |
|---|---|---|
| 4 mm³/s from 50 mm (the first layout) | 0.15 mm | 226 mm/s |
| 4 mm³/s from 20 mm (the drops' height) | 0.34 mm | 44 mm/s |
| 30 mm³/s from 20 mm | 0.78 mm | 62 mm/s |
| 60 mm³/s from 20 mm | 1.00 mm | 77 mm/s |
| 80 mm³/s from 40 mm, the knife running dry (this piece) | 0.68 to 0.28 mm | 221 to 166 mm/s |
| 400 mm³/s from 20 mm (the big coil) | 1.60 mm | 199 mm/s |

So the first layout's thread was out of scale because it was set up as a slow trickle
from high above, next to drops that fell from 20 mm. `runs_dry` now works in a `drizzle`
drip too: the thread thins as the knife empties.

**Thick paint resists being stretched** (`stretch_drag` in `[drips]`; off in older
scenes, which still make the same pieces: at 256 cells `tidal_thread` comes out identical to the
last bit with round 11's code and with this one). The film
model let a slab of thick paint glide on the wet ink as if only the ink held it back, a
drag of mu_ink / d, about 600 Pa·s/m for a 0.1 mm film. To spread, the slab must also be
pulled longer and thinner. That resists as the gradient of 4 mu h du/dx, a term the film
equations leave out. Without it a thread went flat within 0.05 s, crossing strands were
dragged into corners, and lines kinked wherever the ink below changed. The term ties each
point to its neighbours, which this solver cannot do directly, so it is replaced by a
local drag per area,

    c mu h^3 / (h^2 + h0^2)^2,   c = 3, h0 = 0.1 mm

(260 times the ink's own for a 1 mm thread). It is applied by stiffening the ink under
the paint, so shear within the paint is as before. `python spread_test.py` compares it
with the full equation in one dimension. How many times wider than laid:

| | 0.05 s | 0.2 s | 1 s | 3 s |
|---|---|---|---|---|
| 1 mm thread, full equation | 1.19 | 1.49 | 2.14 | 2.86 |
| ... with the drag | 1.26 | 1.55 | 2.06 | 2.54 |
| ... without | 3.09 | | | |
| 0.5 mm thread, full equation | 1.39 | 1.86 | 2.77 | 3.71 |
| ... with the drag | 1.71 | 2.32 | 3.37 | 3.49 |
| ... without | 4.13 | | | |
| 3 x 5.5 mm drop, full equation | 1.02 | 1.10 | 1.36 | 1.76 |
| ... with the drag | 1.02 | 1.09 | 1.29 | 1.51 |
| ... without | 1.78 | | | |

From 0.2 s on it is within 25% for the 0.5 mm thread and 15% for the others. In a test
patch (5 mm, 19.5 µm cells) with a thread crossing itself, paint covers 48% as laid. After
1 s that was 97% before and is 79% now, with the loops still loops. On an early layout of
this piece (256 cells, with and without the rule), the four big shapes end 8 to 22%
taller, paint covers 86% of the frame instead of 88%, and the run takes 1.3 times as many
steps.

**The zigzags at the rims were the model's doing.** Round 11 put them down to the inks'
different viscosities, and expected them to stay. The cause was right, but it took the
missing resistance to let them grow. The same coil on the same ground, 0.1 s after landing,
measured as in round 11:

| | unevenness | mean outward motion there |
|---|---|---|
| round 11 | 12.6 µm | 516 µm |
| round 11, inks of equal viscosity | 2.1 µm | 504 µm |
| with `stretch_drag` | 1.2 µm | 145 µm |

The paint moves less in that time, so part of this is just that: relative to the motion,
the unevenness falls from 2.4% to 0.8%.

**Quicker pressure solves.** The stiff paint made the pressure equation harder: at full
size the solver stopped at its limit of 40 cycles, short of its target. Two changes. Its
cycles now run on all cores, with the same numbers to the last bit. And `solver_mix = 6`
(in `[physics]`, off in older scenes) starts each cycle from the mixture of the last six
results that leaves the least error (Anderson mixing). One real solve went from 1.8 s to
0.4 s and ended a hundred times closer to the answer. In the crossing patch the heights of
the two versions differ by less than 0.0001 µm after 0.15 s.

**Not in the model:** the push of a strand as it lands on another one. The strands are laid
over each other and only then sag into each other. A thread this thick lands gently (0.2
m/s, Reynolds number well below 1), so I estimate that push at a few percent of its
thickness at most.

**The full-size run.** 1024 cells, 4,603 steps, 2 h 21 min on 4 cores with small tests running alongside. The last 1,256
steps used the quicker solver, at about 1.2 s a step, down from 2.8. Paint covers 64% of the view as the thread lands,
76% just after the last drop and 83% at the end; the tallest drop goes from 2.6 to 2.3 to 1.8 mm. Two prints of 3072 px
(13 min each, side by side): `state_t19.95_full_stack.png`, settled, with 15 clear beads, and `state_t02.90_full_stack.png`,
0.1 s after the last drop. The coral ink's pearl went from 0.3 to 0.12 for the prints: more of it showed faint rings the
big drop left as it slumped.

The thread sags a good deal as it settles. At the left (a cut at 1.4 mm), where it is
laid 0.68 mm thick, it stands 0.59 mm high 0.05 s after it lands, 0.35 mm after 1.3 s and
about 0.25 mm at the end. A higher `yield_Pa` in `[drips]` would keep it rounder.

The quick look (256 cells, 15 min on 4 cores from an empty folder, a third of that forming
the paint) shows the same composition: its tallest shape ends at 1.85 mm, against 1.83 mm
at full size.

## Round 13: paint made of particles, and new shapes tried small

No new full-size run. The finished `tideline` is painted again with new paints (that takes
minutes, not hours), and four new layouts were tried at 256 cells, to choose from first.

**What made the colours look like lacquer.** Every line in a blob was one pure ink with a
crisp border, and many of the inks were strong. Measured with every picture 1500 px wide,
in windows of 9 x 9 px, leaving out the blacks:

| | grain in the calmest quarter (rms Delta E) | flat areas | colour strength C*: median, top tenth |
|---|---|---|---|
| first photo (blue) | 2.7 | 0% | 11, 24 |
| second photo (red) | 1.5 | 6% | 26, 50 |
| `tideline`, round 12 | 0.6 | 15% | 15, 54 |
| `tideline` in Moss | 2.3 | 0% | 11, 22 |
| `tideline` in River | 4.0 | 0% | 20, 31 |
| `tideline` in Dusk | 3.8 | 0% | 20, 43 |
| `tideline` in Ember | 3.6 | 0% | 9, 43 |
| `tideline` in Reef | 3.7 | 0% | 11, 28 |
| `lobes` in Ember | 2.3 | 0% | 17, 62 |

(Grain: what is left in a window once a smooth gradient is taken out. Flat: hardly any grain
and hardly any gradient. The photos are compressed, which removes some of theirs.)

**Paint is a suspension** (`inksim/paint.py`). The sets are in `scenes/paints/`; the scene
guide lists their settings.

* *Mixes, not inks.* Each dab on the palette is a mix of a few pigments, and an uneven one:
  from one side to the other its recipe drifts most of the way to a related paint's. The knife
  draws that out into graded, streaky bands. For this a formed blob now keeps, for every
  spot, the place on the unstirred palette its paint came from, instead of an ink. So any
  finished flow can be painted again, exactly.
* *Particles.* A share of every pigment is coarse, 5 to 35 µm across, and drawn grain by grain:
  enough of them to cover the area that its share of the mix calls for (Delesse's
  principle: on a cut through a random mixture, areas are as volumes). They sit at fixed
  places in the paint and are carried by the flow, but keep their size and shape.
* *Bronze and blue only as specks.* The first bright sets came out too muted: the duller
  pigments were stirred in smoothly and greyed everything. A pigment with `coarse = 1` never
  tints the paint it is in, so a bright red with bronze and blue in it stays a bright red.
* *Strays.* In sheared paint, particles bump each other off course. In dense suspensions they
  diffuse at about 0.1 x shear rate x radius² (Isa et al., arXiv:0907.5440, a review of
  measurements), so a 10 µm one strays 10 µm (rms) after a shear of about 20. That is the
  value used; how much the paint was sheared is assumed. Soft borders are made of strays.
* *Fine dust.* The rest of the pigment is a smooth colour with the noise of counting clumps
  too small to see one by one (a print pixel holds only a few), softened by the light's spread.
* *The lens* blurs by 10 µm, about what diffraction does at f/8 and life size.

All of it can be changed on a finished piece, without running the flow again.

**One ink in the flow.** All of a painted scene's paint flows alike, so the run carries one ink
instead of ten or more. A step takes 22 to 26% less time.

**How much of the variety of form is cropping?** In the whole 15 mm frame of `tideline`, 5 of its
9 shapes are whole. In 8 mm crops of it (the average of 225 of them) only 1.2 of 6.6 are, 18%, and
the biggest covers 39% of the picture instead of 23%. In the new layouts 3 or 4 of 8 to 10 are
whole.

**Four layouts**, 256 cells on a 16 mm canvas, seen over 12 mm: `scenes/ribbons.toml`,
`pools.toml`, `lobes.toml` and `curtains.toml`. What makes their shapes less regular:

* Runnier paint: `body` 200 to 250 instead of 1000 (11 to 14 Pa·s instead of 54).
* Drops that land in one another, and thick ribbons poured from low down (`drizzle` with a
  high `rate_mm3_s`).
* A big contrast of sizes, 7 mm to 0.8 mm, with the big ones cut off by the frame. A drip's own
  `paint = { tone = 0.9, dabs = 12 }` makes a big one calm and light.
* A drop that lands across the canvas edge now loses what falls outside (painted scenes only;
  before, all of it was squeezed inside).

**The yield stress hardly matters in the first seconds**: under a dome 2 mm tall, the paint's own
weight pushes several times harder. Lower values only show once a piece has settled for ten
seconds or more (round 9's test); runnier paint runs together at once. Tideline's layout at 256
cells, height of the tallest point:

| `yield_Pa` | 2.9 s | 4.9 s | 7.0 s |
|---|---|---|---|
| 0 | 2.06 mm | 1.81 mm | 1.65 mm |
| 1 | 2.09 mm | 1.85 mm | 1.71 mm |
| 2 | 2.12 mm | 1.91 mm | 1.78 mm |

**Tipping the canvas.** `[tilt]` lets the paint run downhill for a while. On a 10° slope the
flow of an even film agrees with the exact solution to ten digits. With paint of 14 Pa·s a
tilt of 7° for a second and a half changes nothing you can see. With paint of 4 Pa·s, 25° draws
the shapes out downhill, but it also puts kinks in the lines of striped drops. So the four
layouts lie flat.

**What a full-size run costs now** (*round 14 has the real figures*)**.** `tideline` took 2 h 21 min (4,603 steps). A layout at 768
cells is as fine and should take some 40 min, and its print another 12 (from timing a ninth of
one). That is an estimate: `ribbons` needs 1,536 steps at 256 cells and 2,560 at 384, so some
6,200 at 768 (steps grow as cells^1.27; the first 591, run at 768, were on that curve), at 0.3 to
0.38 s each on 4 cores. It is shorter because it stops about a second after the last drop (settling was a fifth of Tideline's time),
because of the smaller canvas (44% fewer cells) and the one ink, and because the quicker pressure
solver from the end of round 12 now does the whole run.

**Checks.** With the new code five older pieces come out identical in every array
(`sweep`, `forest_strata`, `tideline`, `match1_particles` and `moss_planets`, 128 cells, to
0.9 s), and so does a piece of Tideline's print. Repainting Tideline forms its nine blobs once
more, keeping places; each shows the same ink as the run's own at 99.99% of its skin or more.
Two older pieces, painted again as a check, gave the same: `night_shells` (round 10) in Dusk and
`ammonites` (round 11) in Reef, at least 99.98%. Their new pictures are in `out/<piece>/stills/`,
as `state_t04.90_full_dusk.png` and `state_t04.90_full_reef.png`. `palette_view.py` and
`base_preview.py` show painted scenes too.

## Round 14: Ribbons and Lobes at full size, a sunset, and a photo as paint

Two of round 13's four layouts, as they were in the small tests, at 768 cells (21 µm) and printed
at 2880 px (12 mm across, 4.2 µm per pixel).

| | tallest point, 256 cells | 768 cells | height difference (rms) | correlation | steps, 256 cells | 768 cells |
|---|---|---|---|---|---|---|
| `ribbons` | 2.05 mm | 2.06 mm | 8 µm | 1.0000 | 1,536 | 4,729 |
| `lobes` | 2.39 mm | 2.41 mm | 9 µm | 0.9999 | 1,920 | 5,414 |

The layout is the same at both sizes, so a five-minute test at 256 cells is a fair preview of a print.

**Time.** Side by side, on two cores each and with small tests running alongside: 64 min each (Ribbons 4,729 steps, Lobes 5,414), forming the blobs not counted (about 5 min). `render_stills.py --jobs 4` shares a picture's tiles among four processes: 296 to 399 s for a 2880 px print, where one process needs about 12 min. The pixels are the same (checked on seven pieces). Four processes need about 9 GB of memory in all for Ribbons at this size; if that is too much, use `--jobs 2`.

**A sunset set.** `scenes/paints/sunset.toml`, after a photo of an evening sky, a little grayer and less blue than it was: dusk, lavender, haze, cream, yellow and honey in the order of the sky, then bark and near-black, with touches of burnt orange. Light changes what a mix looks like (in shade a gray lilac turns bluer, a yellow more orange), so the recipes were fitted to how each paint should look once lit. The photo's upper sky has a hue of 281°; the lavender in the prints measures 287 to 293°, and purple begins around 310°. The pigments `sun`, `lilac` and `slate` are made up.

**A photo as the starting paint.** `[paint.picture]` lays a photo out in a set's paints before anything moves (`inksim/picture.py`; its keys are in scenes/README.md). Every colour is mixed from the set's pigments, bronze and blue specks included, in at most 240 graded mixes: typically 7.5 Delta E from the photo here. `scenes/afterglow.toml` is a piece made this way, tried small first, with `--cells 256` (3 min to run and 2 min to print at 1152 px, on 2 cores); round 15 has it at full size. The knife is pulled through the wet picture once and turned once, then a ribbon and five drops land, lifted off a palette with the same picture on it. The photo is `scenes/photo.jpg`; put one of your own beside it and name it in the scene. `render_stills.py --picture` does the same to a finished piece. A photo holds long, even fades, so drops come out calmer than those from separate dabs of paint.

**Other paints.** Each in four other sets, at 1152 px, 76 to 159 s a picture. Also new is `scenes/paints/porcelain.toml`, mixed after the second reference photo's main colours: near-white with bronze grain, periwinkle and cobalt, deep indigo, garnet, a hard red and cyan. Its recipes are my own, matched by eye.

## Round 15: Afterglow at full size

`scenes/afterglow.toml`, the piece that starts from a photo, as it was in the small test (same pull and
turn of the knife, same ribbon and drops, same paint and light), at 768 cells (21 µm) and printed at
2880 px (12 mm across, 4.2 µm per pixel): `out/afterglow/stills/state_t03.20_full.png`. The small test is
kept in `out/m14/afterglow_q256`.

| | tallest point, 256 cells | 768 cells | height difference (rms) | correlation | steps, 256 cells | 768 cells |
|---|---|---|---|---|---|---|
| `afterglow` | 1.08 mm | 1.09 mm | 8 µm | 0.9998 | 829 | 2,254 |

**Time.** 20 min on 3 cores, forming the blobs included, with small prints running alongside; the
2880 px print then took 241 s with `--jobs 4`.

**A second print of the same flow.** `state_t03.20_full_sunset.png`: the photo is still the wet ground, but the
ribbon and the drops are painted from the Sunset set's own dabs instead of pieces of the photo
(`--picture-on ground`). Nothing is simulated again; it took 284 s, laying out the new paint included.

**How far the photo is enlarged.** The photo is 2,000 px wide. As the wet ground one of its pixels covers 10 µm (2.4 pixels of the print), in the ribbon 75 µm (18) and in the small yellow drop 210 µm (50). Its pixels don't show, even in that drop: checked at 100% of the print's size, where fine pigment has wandered off its line (a median of 16 µm, assumed) and grain lies over the rest. What enlarging costs is detail: the ribbon and the yellow drop hold soft fades, the ground holds the fine hairs.

**Thin sheets of paint as even lines.** Where a drop presses on the ground's paint, that paint is squeezed into
sheets thinner than a cell (21 µm). The maps meet such a sheet in one row of cells after the other, and the first
print showed it as a row of beads or stitches. `fine_smooth = 1.0` in `[render]` (or `render_stills.py --smooth 1`)
averages the maps of the bodies of paint over about one cell before they are drawn: the sheet becomes an even line,
and the hairs, which are looked up from where each spot of paint started, stay as sharp as they were. It changes
the drawing only, so it works on any finished piece made with `fine_lines`. The default is 0, so older pieces print
exactly as before (at the spots most at risk, the full-size Ribbons and Lobes don't show the flaw).

**Moments.** The run also saved the piece just before the first pour (0.19 s), with the ribbon poured
(0.69 s) and with the lobe and the first coil landed (1.49 s): `--set "output.stills_s=[0.19, 0.69, 1.49, 3.2]"`.

## Round 16: new compositions

Ribbons, Lobes and Afterglow seemed more dynamic than the pieces before them, and the guess was that their
forms vary more, and that Tideline would join them if it were cropped. Measured, both hold. For every shape in the frame
(the visible part of one drop or pour), roundness is its area over that of the circle on its longest diameter: 1 for a
circle, 0.5 for a half circle or an oval twice as long as wide, about 0.1 for a long ribbon. The table gives its mean,
weighted by area, and the share of the frame filled by complete circles (roundness above 0.8, not cut by the frame).

| piece | complete circles | roundness |
|---|---|---|
| `tideline`, whole | 35% | 0.77 |
| `tideline`, window 11.88, 8.92, 7.03 | 2% | 0.41 |
| `ribbons` | 5% | 0.44 |
| `lobes` | 1% | 0.50 |
| `afterglow` | 2% | 0.53 |
| `eddy` | 4% | 0.30 |
| `breaker` | 1% | 0.52 |
| `whorl` | 0% | 0.48 |
| `nocturne` | 0% | 0.26 |
| `plume` | 0% | 0.52 |
| `oriole` | 1% | 0.47 |

**A drop let go by a moving knife.** `trail_mm`, `trail_deg`, `trail_turn_deg` on a `[[drip]]` (`inksim/gesture.py`). Until
now a blob was let go straight down and landed as it had formed. Here the head lands and stays while the rest is strung out behind the knife
into a tail, straight or curling. Stretched a times, a strand is 1/sqrt(a) as wide and as high, so its volume stays the same
(checked: within 0.06%), and every line in it goes with its paint.

**The knife's tip drawn through.** `kind = "pull"`, as a `[[tool]]`: paint under the tip is dragged along for a while and
left behind, and the paint around closes in behind it. It keeps areas (checked), so nothing is thinned out. Both are in
scenes/README.md with their keys.

**Six layouts at full size**, each tried small first (256 cells), then run at 768 cells (21 µm) and printed at 2880 px (12 mm across,
4.2 µm per pixel).

| | paint | tallest point, 256 cells | 768 cells | height difference (rms) | correlation | steps, 256 cells | 768 cells | time |
|---|---|---|---|---|---|---|---|---|
| `eddy` | Dusk | 1.54 mm | 1.55 mm | 7 µm | 0.9998 | 1,277 | 4,588 | 110 min |
| `breaker` | Estuary | 2.30 mm | 2.31 mm | 6 µm | 1.0000 | 1,101 | 4,124 | 107 min |
| `whorl` | Ember | 1.90 mm | 1.91 mm | 9 µm | 0.9999 | 1,265 | 4,756 | 92 min |
| `nocturne` | Estuary | 1.78 mm | 1.78 mm | 7 µm | 0.9999 | 1,553 | 5,340 | 133 min |
| `plume` | Porcelain | 1.61 mm | 1.61 mm | 7 µm | 0.9999 | 1,260 | 4,557 | 79 min |
| `oriole` | Ember | 1.92 mm | 1.93 mm | 13 µm | 0.9997 | 1,605 | 4,841 | 100 min |

**Time.** 79 to 133 minutes a run, on one core each, three or four runs side by side with the drawing. Two threads a run are no faster on a busy machine: a step of 768 cells took 1.3 to 1.8 s with two and 1.0 to 1.1 s with one, because the threads wait for each other at every level of the pressure solver. (`whorl` and `oriole` had two for their first 50 minutes and went on from their checkpoints with one.) Of that second, about 0.3 s is the pressure solve, 0.33 s moving the paint and its colour maps, 0.19 s the properties of the columns and 0.13 s the fluxes. `solver_quick = true` in `[physics]` (`inksim/quick.py`) is the same solver written leaner: a solve takes a quarter less time, a step about a tenth, and after 38 steps of a 768-cell run every saved array was the same up to rounding. Drawing is quicker as well: values between grid points are looked up by compiled code (`inksim/lookup.py`), and drops that don't reach a tile are skipped; the picture is the same. It also needs less memory, as does a run: the blobs' places on the palette stay squeezed until they are turned into colours (`inksim/packed.py`), which took a run from 5.4 GB at most to about 2.

**Which moment.** Every run was saved at 2.3, 2.7 and 3.2 s. The three look much alike; the paint only creeps on, and the relief sinks by 2 to 7% from one to the next. At 2.3 s some slopes are still steep enough to mirror the lamp as a pale patch (`whorl`, `nocturne`, `oriole`), at 2.7 s none are, so the prints show 2.7 s. `breaker` keeps one such slope at the right edge, so it is lit from the upper right (`key_azimuth_deg = 320`) instead of from the top (265).

**Tideline, cropped.** `render_stills.py --crop` draws a window of a finished piece afresh at print size, with nothing simulated
again: the window is 7.03 mm wide, just under half of the original frame, with its centre at 11.88, 8.92 mm. Close up, the stiff domes mirrored the lamp as pale patches (calculated from the slopes: 0.9% of the window). So the lamp was turned (`--key-azimuth 45`), raised a little and made slimmer and three times as bright (`--set render.studio.key_polar_deg=56.0`, `key_half_w_deg=16.0`, `key_half_h_deg=5.0`, `key_radiance=28.0`): none is left, and the glints stay. Printed in River and, with more light (`--exposure 0.9`), in Moss, at 2880 px like the others. Two older pieces with mostly round drops gain from the same treatment: `night_shells` (`--crop 12.2,13.0,6.0`, in Dusk) and `ammonites` (`--crop 10.0,12.2,6.0`, in Reef), both at 4.9 s, with `--looks scenes/tideline.toml` for the paint made of particles, 6 mm wide and 3072 px. The roundness of the shapes in the frame falls from 0.92 to 0.43 and from 0.79 to 0.38.

**Tried small, and left there.** `kelp.toml`: five fronds up from the bottom edge, all in one current; calmer than the others and a little regular, so it stayed at 256 cells. `shoal.toml`: drops let go by a moving knife, big to small, all turning the same way; good forms, but darker and duller than the rest in the one paint set tried (Reef). The first try at the wave was one drop drawn out into an arch: striking, but almost without lines. Pouring it as a coil gave it hundreds. And a canvas tipped by 40° for a second, so the paint runs down round the drops standing on it (`[tilt]`): it works, but the forms stay round.

**Checks.** With the new code an older piece comes out identical in all 18 saved arrays (`lobes`, 128 cells, to 1.2 s), and the
names under which formed blobs are kept haven't changed, so none has to be formed again. Crops of `forest_strata` (round 6) and of the
small `whorl`, drawn before and after the drawing code was made quicker, don't differ in a single pixel.

**Corrected.** When a piece is painted in another set, the paints its scene names for single drops don't count, because those names belong to the
first set. The same happened to paints named for the new set with `--set drip.N.paint.paints=[...]`, so a pale sun came out lavender.
Now they count, in the set they were given for.

## Round 17: a fish and a jumping spider, in a wide frame

Two pieces that only suggest an animal, to be noticed at second glance: a fish with a sturgeon's plates on its back, and a
peacock jumping spider with its fan raised. The reference for the spider was a photo by Jürgen Otto (credited in README.md, not included).
Apart from the wide frame, the code needed nothing new for them. Both are put together from the drops and strokes of rounds 10 to 16.

**The fish** (`upstream`). The body is one hanging drop of 4.6 mm, let go by a knife that moves on by 13.5 mm and turns by 36°
as it does, so it comes out long and gets thinner towards the tail. The plates are a thread poured along the back from 18 mm up,
so thin (8 mm³/s) and from so slow a knife (13 mm/s) that it coils on its way; the knife runs dry, so the loops shrink towards the
tail. Two small drops make the tail fin. The snout is one pull of the knife's tip, and the fins are two pulls with four tines, which
bend the body's lines into zigzags.

**The spider** (`fan_dance`). The fan is a drop of 5.6 mm with one stroke down its middle, which leaves two lobes. The head is a
drop of 4.2 mm on its lower edge, and five pulls of the tip draw the legs out of it, one of them up a broad ribbon of green that was
poured before everything else. The eyes are four drops of 0.86 and 1.18 mm in a row, landing last.

**Colours.** Peacock was fitted to the photo the way Sunset was in round 14: colours measured in it, and recipes that show them once
lit, grain included. Delta is Estuary with a fish's colours added.

**The light in the eyes is paint.** In the photo each eye is dark, with a blue-green light near its upper edge. In the piece the paint
does that: the eyes' palette runs from near-black through emerald to nearly white (`gleam`, `mint` and `dew` were added to Peacock for
it). For each eye, 827 arrangements of its dabs were tried and the best few drawn, to pick one by look: a light core high on the drop
that fades through green into the dark. At full size the eyes first had a small knob on top. That was the thread at the end of a
hanging drop, which lands last; in the small run it was too small to show. With `tail = 0.0` there is no thread. Only the last 0.4 s
had to be simulated again.

**A wide frame.** `view_mm` takes a width and a height as well as a single number, in previews, prints, palette sheets and previews of
the ground, and late drops land within it. The canvas stays square, so only part of it is in the picture: 49% in `upstream`, 64% in
`fan_dance`.

**Full size**: 1024 cells, printed at 5 pixels per cell; both ran side by side, on two cores each. The prints show 2.3 s. In neither
does the lamp burn out to white anywhere.

| | paint | cell | tallest point, 256 cells | 1024 cells | height difference (rms) | correlation | steps, 256 cells | 1024 cells | time |
|---|---|---|---|---|---|---|---|---|---|
| `upstream` | Delta | 27 µm | 1.16 mm | 1.18 mm | 8 µm | 0.9997 | 425 | 1,248 | 54 min |
| `fan_dance` | Peacock | 25 µm | 1.97 mm | 1.99 mm | 16 µm | 0.9997 | 833 | 3,318 | 99 min |

**Checks.** All 46 older scenes keep the window they had, and `wine_marble` and `tideline`, run small with the old and the new code,
gave identical states and pictures. The spider's scene as it stands in this folder gives the print: run again from 1.9 s and drawn, it came out
identical in every pixel.

## Assumptions

Every number lives in `inksim/materials.py` as `Param(value, unit, source, note)`
with source = measured / literature / assumed / numerical.
`python -m inksim.materials` regenerates **`ASSUMPTIONS.md`**. Most optical and
per-colour values are currently assumed.

## Running

```bash
pip install numpy scipy numba pillow       # ffmpeg for the mp4
python run_demo.py --N 256 --tend 1.6 --fps 12 --out out/test   # quick look
python run_demo.py --N 512 --tend 2.4 --fps 48 --play-fps 24 \
    --snap-times 0.05,0.3,0.6,0.9,1.2,1.5,2.0,2.4 --out out/demo  # the demo, 2x slow motion
python render_stills.py out/demo --upsample 3                   # high-res stills from saved states
python render_stills.py out/demo --crop 9.5,9.0,5 --upsample 6  # 5 mm detail at (x, y) = (9.5, 9.0) mm

python make_art.py scenes/paper.toml --cells 256               # a piece, quick look (~2-4 min)
python make_art.py scenes/paper.toml                           # the print (1024 cells, ~1 h 45 min on 1 core)
python make_art.py scenes/paper.toml --checkpoint-min 10       # ... saving its state every 10 min
python make_art.py scenes/paper.toml --resume out/paper/checkpoint.npz   # continue after an interruption
python make_art.py scenes/pearl_fans.toml --no-prints --checkpoint-min 20  # round 5: fine lines and pearl
python make_art.py scenes/pearl_fans.toml --resume out/pearl_fans/state_t14.00.npz --out out/pearl_fans_late \
    --spritz 14.5 --beads 19.9 --set beads.ink_count=4         # a late spritz, then beads, on the finished piece
python render_stills.py out/pearl_fans --times 14 --upsample 4 --set inks.white.pearl=0.5   # other sheen
python render_stills.py out/pearl_fans --times 14 --crop 12.3,10.3,5 --upsample 4 --key-azimuth 315   # 5 mm, light moved
python make_art.py scenes/fans.toml --set canvas.fine_lines=true --out out/fans_fine --no-prints   # round 4's fans, fine lines
python render_stills.py out/fans_fine --times 14 --crop 10.54,11.09,1.25 --upsample 16 --coarse   # 1.25 mm, colour from the grid
python make_art.py scenes/match1_thick.toml --no-prints --checkpoint-min 20   # round 8: the photo study
python make_art.py scenes/match1.toml --cells 256 --out out/match1_q256        # the same start, round-7 model
python render_stills.py out/match1_thick --times 19.95 --upsample 4 --format png \
    --looks scenes/match1_thick.toml --tag study                       # the study print, with the scene's current light
python render_stills.py out/match1_thick --times 19.95 --upsample 4 --format png \
    --looks scenes/match1_particles.toml --add-clouds --tag particles  # the study with its cloud and particles
python base_preview.py scenes/match1_thick.toml --fans                  # the ground and flat fans, to place drips
python make_art.py scenes/indigo_domes.toml --cells 256 --out out/indigo_domes_q256   # round 9: quick look (~20 min)
python make_art.py scenes/indigo_domes.toml --no-prints --checkpoint-min 20 --set physics.cfl=0.45   # the print run (~9 h)
python render_stills.py out/indigo_domes --times 19.95 --upsample 4 --format png --focus-stack 8 --tag stack   # its print
python make_art.py scenes/indigo_domes.toml --cells 256 --set drips.yield_Pa=0 --out out/indigo_q256_noyield  # without the yield stress
python palette_view.py scenes/wine_marble.toml --stages 0,2,4,8            # round 10: the palette its blobs are made from
python make_art.py scenes/wine_marble.toml --form --out out/wine_marble    # only form the blobs (kept in out/_blobs/)
python make_art.py scenes/wine_marble.toml --cells 256 --out out/wine_marble_q256   # quick look (~7 min)
python make_art.py scenes/wine_marble.toml --no-prints --checkpoint-min 20 --set physics.cfl=0.45   # the print run (~2 h)
python render_stills.py out/wine_marble --times 19.95 --upsample 4 --format png --focus-stack 8 --tag stack \
    --looks scenes/wine_marble.toml --beads-from scenes/wine_marble.toml   # its print, with the scene's current light and beads
python make_art.py scenes/ammonites.toml --cells 256 --out out/ammonites_q256       # round 11: quick look (~10 min)
python make_art.py scenes/ammonites.toml --no-prints --checkpoint-min 20 --set physics.cfl=0.45   # the print run
python render_stills.py out/ammonites --times 19.95 --upsample 4 --format png --focus-stack 8 --tag stack \
    --looks scenes/ammonites.toml --beads-from scenes/ammonites.toml       # its print
python make_art.py scenes/tideline.toml --cells 256 --out out/tideline_q256       # round 12: quick look (~15 min)
python make_art.py scenes/tideline.toml --no-prints --checkpoint-min 10 --set physics.cfl=0.45   # the print run
python render_stills.py out/tideline --times 19.95 --upsample 4 --format png --focus-stack 8 --tag stack \
    --looks scenes/tideline.toml --beads-from scenes/tideline.toml --set inks.coral.pearl=0.12   # its print
                                     # (the fresh one: --times 2.90, without --beads-from)
python spread_test.py                                                    # the stretching drag against the full equation (~10 s)
python render_stills.py out/tideline --times 2.9 --paint scenes/paints/river.toml --looks scenes/tideline.toml --upsample 2 --format png   # round 13: other paints (~6 min; once, a few more to form its blobs again)
python make_art.py scenes/ribbons.toml --cells 256 --set canvas.blob_um=12 --out out/ribbons_q256   # round 13: a layout, small (~5 min)
python make_art.py scenes/ribbons.toml --cells 256 --set canvas.blob_um=12 --paint scenes/paints/ember.toml --out out/ribbons_ember   # ... in other paints
python make_art.py scenes/ribbons.toml --no-prints --checkpoint-min 10 --set physics.cfl=0.45   # round 14: the print run (64 min on 2 cores)
python render_stills.py out/ribbons --times 3.2 --upsample 5 --format png --jobs 4 --tag river    # its print (6 min on 4 cores)
python render_stills.py out/ribbons --times 3.2 --upsample 2 --format png --jobs 4 --paint scenes/paints/dusk.toml --tag dusk   # in other paints (2.6 min)
python render_stills.py out/lobes --times 3.2 --upsample 5 --format png --jobs 4 --tag photo --paint scenes/paints/sunset.toml --picture scenes/photo.jpg --set paint.picture.lilac_deg=20   # painted from a photo
python make_art.py scenes/afterglow.toml --no-prints --checkpoint-min 10 --set physics.cfl=0.45   # round 15: starts from the photo scenes/photo.jpg (20 min on 3 cores)
python render_stills.py out/afterglow --times 3.2 --upsample 5 --format png --jobs 4   # its print (4 min on 4 cores; the photo isn't needed any more)
python render_stills.py out/afterglow --times 3.2 --upsample 5 --format png --jobs 4 --tag sunset --paint scenes/paints/sunset.toml --picture scenes/photo.jpg --picture-on ground   # the photo only as the ground, the drops in the set's own paints (5 min)
python make_art.py scenes/breaker.toml --cells 256 --no-prints --set physics.cfl=0.45 --out out/breaker_q256   # round 16: a layout, small (6 to 9 min)
NUMBA_NUM_THREADS=1 python make_art.py scenes/breaker.toml --no-prints --checkpoint-min 10 --set physics.cfl=0.45 --set physics.solver_quick=true   # ... the print run (107 min on one core); eddy, whorl, nocturne, plume and oriole likewise
python render_stills.py out/breaker --paint scenes/paints/estuary.toml --times 2.7 --upsample 5 --format png --jobs 4   # its print
python render_stills.py out/breaker --times 2.7 --upsample 5 --format png --jobs 4 --tag sunset --paint scenes/paints/sunset.toml $(cat scenes/breaker_sunset.txt)   # the same run in the colours of a sunset
python render_stills.py out/tideline --paint scenes/paints/river.toml --times 2.9 --crop 11.884,8.916,7.03125 --upsample 8 --format png --jobs 4 --key-azimuth 45 --set render.studio.key_polar_deg=56.0 --set render.studio.key_half_w_deg=16.0 --set render.studio.key_half_h_deg=5.0 --set render.studio.key_radiance=28.0   # a window of Tideline, drawn afresh at print size
python make_art.py scenes/fan_dance.toml --no-prints --checkpoint-min 10   # round 17: a wide picture (99 min on 2 cores); upstream likewise (54 min)
python render_stills.py out/fan_dance --times 2.3 --upsample 5 --format png --jobs 4   # its print, 5022 x 3348 px (7 min on 4 cores)
python make_art.py scenes/study.toml --set physics.sigma_contrast=3 --out out/study_s3 --no-prints
python swirl_study.py out/study_s0 out/study_s1 out/study_s3 out/study_s6 --labels x0,x1,x3,x6 \
    --times 0.5,2,5,12 --out out/study_sheet.jpg
python render_stills.py out/paper --substrate metal --opacity 0.1 --times 14   # same ink, other look
python render_stills.py out/sweep --substrate 0.05 --times 14 --tag black     # on black card (reflectance 0.05)
python render_stills.py out/flow_aid --colors                                   # the inks' colours as #rrggbb
python render_stills.py out/flow_aid --times 14 --upsample 1 --ink blue=#1d3f9a # same piece, new blue (15 s)
python palette_sheet.py out/flow_aid scenes/palettes.toml                       # six colour sets side by side
python make_art.py scenes/sweep.toml --checkpoint-min 10                       # round 3: skids, trains, spray
python make_art.py scenes/hover.toml --checkpoint-min 10                       # round 3: drips that stack
python make_art.py scenes/sweep.toml --resume out/sweep/state_t04.90.npz \
    --set "flow_aid.times_s=[100.0,101.0]" --out out/sweep_nospray            # same piece, no spray (~12 min)
python render_stills.py out/hover_nospray --times 14 --upsample 4 --format png --tag blue_gold \
    --ink blue=#1d3f9a --ink magenta=#3f6fbf --ink yellow=#d4a72c --ink black=#101820   # full-size recolour
python palette_sheet.py out/hover_nospray scenes/palettes.toml                  # six colour sets
python make_art.py scenes/skid_study.toml --set "drips.slide_speed_m_s=[0.6,0.6]" --out out/skid_06
python make_art.py scenes/fans.toml --checkpoint-min 10                        # round 4: fanned drips, dark inks
python make_art.py scenes/coalesce.toml --checkpoint-min 10                    # round 4: runny ink, gentle landing
python spray_test.py out/hover_nospray --at 9.5,9.0 --spray 14.5 --sizes 0.04,0.12 --drops 10   # 5 mm square, ~5 min
python make_art.py scenes/hover.toml --resume out/hover_nospray/state_t14.00.npz \
    --set "flow_aid.times_s=[14.5,14.5]" --set flow_aid.bursts=1 --set flow_aid.burst_s=0 \
    --set "flow_aid.diameter_mm=[0.04,0.12]" \
    --set flow_aid.count=45 --set output.end_s=20 --set "output.stills_s=[20.0]" \
    --out out/hover_late                                                         # late, fine spray on a finished piece
python render_stills.py out/hover_nospray --times 14 --upsample 4 --format png \
    --palette scenes/palettes.toml:midnight                                      # a ranked dark set, print size
python palette_sheet.py out/hover_nospray scenes/palettes.toml --only midnight,ember,slate,nocturne,noir \
    --out out/hover_nospray/palettes_dark.jpg
python base_preview.py scenes/forest.toml --drips --out out/forest_base.jpg    # round 6: the ground in seconds, drips outlined
python base_preview.py scenes/forest.toml --vary base.seed 1 2 3 4             # four layouts of bands, side by side
python base_preview.py scenes/forest.toml --vary stroke.0.direction_deg 70 105 140   # the knife across, slanted, along
python base_preview.py scenes/forest.toml --crop 9,6,3 --px 900                # a 3 mm close-up (view frame, mm)
python make_art.py scenes/forest.toml --cells 256 --out out/forest_q256        # quick look: same drips as the print
python make_art.py scenes/forest.toml --no-prints --checkpoint-min 20           # the print run (~3 h on 1 core)
python make_art.py scenes/forest.toml --resume out/forest/state_t14.00.npz --out out/forest_late \
    --spritz 14.5 --beads 19.9 --set beads.ink_count=4 --no-prints              # sprayed late, with beads
python render_stills.py out/forest_late --times 20 --upsample 4 --format png    # its 3072 px print
python base_preview.py scenes/forest_strata.toml --drips                         # round 7: a less regular ground
python render_stills.py out/forest_strata_late --times 20 --upsample 4 --format png \
    --hairlines 0.3 --tag soft                                                   # its print, hairlines at a third
```

Recolouring (`inksim/recolor.py`) works because colour enters only the
renderer. A colour given as `#rrggbb` is the colour a 0.1 mm layer of the ink
shows on white card; the ink's absorption spectrum is tilted smoothly until
its swatch matches, starting from its own pigment or whichever library
pigment needs the gentlest tilt. Its scattering, and so its hiding power, is
kept.

Basilisk (http://basilisk.fr) for the impact runs:

```bash
cd basilisk && qcc -O2 -fopenmp impact.c -o impact -lm
./impact 9 0.039 0.043 25 0.0015   # level, sigma_drop, sigma_film [N/m], t_end [ms], viscosity [Pa s]
python plot_impact.py run-marangoni run-control --out impact.png        # quick contact sheet
python analyse_impact.py run-marangoni run-control --out spreading.json # spreading radii vs time
python figures.py run-control run-marangoni --times 1,3,6,12,25 --out fig_compare
qcc -O2 -fopenmp splashback.c -o splashback -lm
./splashback 9 0.043 0.043 40 0.0015 1.0 1.5 0.77   # level, sigma_drop, sigma_pool, t_end [ms], mu [Pa s], depth [mm], D [mm], V [m/s], [dt_out ms]
python splash_figure.py sb-thin sb-x10 sb-x30 --labels "1.5 mPa·s,15 mPa·s,45 mPa·s" \
    --times 1,3,5,8,12,18 --out splash.png                           # true-scale slices, one row per run
mkdir pc-1.8 && cd pc-1.8 && ../splashback 9 0.043 0.043 20 0.0018 1.0 1.5 0.19 0.2 > pieces.txt 2> log.txt; cd ..
                                         # gentle landing (0.19 m/s), snapshots every 0.2 ms (last argument)
python splash_figure.py pc-1.8 pc-1.8-d0.3 pc-5.4 pc-5.4-D2.1 --times 1,3,4.4,4.8,5.6,7 --height 3.2 --radius 2.4 \
    --labels "1.8 mPa·s/1 mm deep,1.8 mPa·s/0.3 mm deep,5.4 mPa·s/1 mm deep,5.4 mPa·s/1 mm deep/2.1 mm drop" \
    --out coalesce.png                                               # "/" breaks a label's line
python coalesce_movie.py pc-1.8 pc-1.8-d0.3 pc-5.4 pc-5.4-D2.1 --t1 7 --height 3.0 --radius 2.2 --px 84 \
    --labels "1.8 mPa·s, 1 mm deep;1.8 mPa·s, 0.3 mm deep;5.4 mPa·s, 1 mm deep;5.4 mPa·s, 2.1 mm drop" \
    --slow 400 --out coalesce.mp4                                    # side by side, 400x slow motion
```

`figures.py` writes split cross-sections (left half = first run, right half =
second) and split top views rendered with the same macro renderer as the art.

## Known limitations / next steps

* Where the time goes (256², 1 thread, current kernels: 136 ms/step): colour
  transport 36 %, column properties 15 %, multigrid 15 %, face fluxes 14 %,
  density filter 10 %. All are memory-bound stencils, i.e. good GPU candidates.

* Thin-film tier neglects inertia after impact (fine from ~20–50 ms on) and
  models the impact itself phenomenologically; no dry spots or contact lines yet.
* Camera is top-down only; refraction is a lensing approximation. Only the clear
  beads gather light (round 10), the ink's own relief makes no caustics.
* Colour sharpness: with `fine_lines` (round 5) the colour is drawn from the
  inks' original patterns, carried by the flow, so it is no longer limited by
  the grid. What the grid still limits is where ink bodies meet: two drips'
  inks that interleave finer than a cell show as one crisp edge where their
  shares cross, not as finer interleaving.
* Done in round 2: drying, opacity, viscous inks, paper and brushed-metal
  substrates, flow aid, mica. Still open: absorbent paper (ink wicking into
  the fibres), shear-thinning media (pouring medium), alcohol drops (strong
  Marangoni → dendrites). Flakes aligning with the flow: done in round 5 (with
  `fine_lines`).
* Drying is time-compressed: the film sets in seconds rather than tens of
  minutes. Flow slows as the solids rise, so the frozen pattern should be
  similar, but slow, late creep (levelling, settling) is under-represented.
* Flow aid smears the colours it lands on: it spreads as a thin top layer and
  drags the ink just beneath it, and the colour transport mixes vertically
  where that layer runs fast. At print resolution the result is glassy cells
  with sharp, fringed rims inside one large bloom; a real flow-aid drop probably
  keeps more colour inside, since its surfactant also soaks into the ink.
  A finer vertical resolution, or a separate solvent field, would help.
* Pearl flakes are drawn by the renderer. With `fine_lines` their orientation
  comes from the flow (the deformation since the ink was laid down), but their
  number per pixel and their small random tilts are a fixed random field, and
  flakes do not settle or migrate on their own. Without `fine_lines` they are
  tilted at random.
* Beads are drawn, not simulated: a cap at a fixed contact angle that neither
  flows, evaporates nor sinks into the ink. Since round 10 they can gather the
  lamp's light and cast shadows (`bead_light`); light reflected inside a bead is
  not followed. The domes themselves cast no shadows on each other.
* Particles (rounds 8 and 13) are drawn, not simulated: their number follows their
  paint and the flow carries them, but they have no motion of their own beyond a set
  amount of straying. Real grains settle through thick
  paint, catch at cell edges and ridges and clump. Tracking them as particles
  carried by the flow (with settling) would capture that.
* The drip paint's yield stress (round 9) is a constant Bingham threshold. Real
  paint's yield stress grows as it dries and rebuilds after shearing
  (thixotropy); here drying acts only through the viscosity. The stress it is
  compared with is the basal stress at the start of each step, so the threshold
  lags the flow by one step.
* Very large drops are slow at full size (round 9): while they slump, the time
  step is set by the flow at their edges and stays near 0.5 ms for most of the
  first second. At ~7 s a step on 1024 cells the pieces took 7.6-9.9 h each; the
  round-10 solver is 2.2x faster per step. Running the slump on a coarser grid and
  refining once the domes have settled, or a GPU, would cut it further.
* The five ways of forming a blob (round 10) are small models of their own, not
  one simulation of paint on a knife. The stirring, the thread's path and the
  drops' map follow published or exact solutions; how much a thread gets squashed
  where it lies on itself, how far a drop sinks in and how a lump deforms as it
  comes off the blade are plausible rules with assumed numbers
  (`inksim/materials.py`).
* Small kinks in the lines within ~0.4 mm of a tall dome's rim (rounds 9 and 10) come
  from the lobed edge a landing drop is given. `crown = 0` in `[drips]` removes them
  (round 11); the older scenes keep theirs.
* The focus stack (round 9) is ideal: every pixel gets the frame it is
  sharpest in. Real stacking software leaves halos at sharp steps in height and
  can show a glint that moves between frames twice or not at all.
* Full 3-D Basilisk for "hero" impacts: rough estimate ~100 core-hours per few
  drops per 25 ms at 20 µm — a cloud-VM job, best handed off to the thin-film
  tier after ~30 ms.
