# Scene files: the artistic controls

A scene file describes one piece. Run it with

```bash
python make_art.py scenes/paper.toml                 # as written (1024 cells: a print, ~2 h on 1 core)
python make_art.py scenes/paper.toml --cells 256     # quick look in ~2 min
python make_art.py scenes/paper.toml --set physics.sigma_contrast=3 --out out/paper_s3
```

`--set` overrides any setting without editing the file. `--no-prints` skips the
large renders, and `render_stills.py` re-renders saved states later with other
lighting, crops, colours (`--ink`, or a whole set of paints with `--paint`), sheen (`--set inks.white.pearl=0.5`) or,
for `fine_lines` runs, `--coarse` (colour from the flow grid) and `--sharpen`.
For long runs, `--checkpoint-min 10` saves the full state every 10 minutes, and
`--resume out/<piece>/checkpoint.npz` (or any `state_t*.npz`) continues an
interrupted run with the same scene, settings and `--out`. The resumed piece
matches an uninterrupted run to rounding error. Results land in `out/<scene name>/`: `print_t*.png` are the
full-size prints; the folder also holds previews, states and a log.

The scenes in this folder:

| file | piece |
|---|---|
| `paper.toml` | opaque inks on mixed-media paper; a trail of drips off the knife (round 2) |
| `metal.toml` | transparent inks on brushed aluminium (round 2) |
| `flow_aid.toml` | opaque inks on white card; a few drops of flow aid as the ink sets (round 2) |
| `mica.toml` | pearlescent inks on black card, 512 cells (round 2) |
| `study.toml` | the surface-tension study: run with `--set physics.sigma_contrast=0`, `1` or `3` |
| `sweep.toml` | round 3, white card: drips leave a moving knife and skid; some spots get trains of drips; flow aid sprayed on in three bursts |
| `hover.toml` | round 3, white card: the knife hovers and keeps dripping, so drops stack, each smaller than the last; the same spray |
| `skid_study.toml` | four drips along a line at one sideways speed; run at several speeds to compare |
| `fans.toml` | round 4: drips whose stripes fan out from the tail, stacked a few to a spot; dark inks with cream and pink accents |
| `coalesce.toml` | round 4: the hover piece with ink 10x runnier and drips landing at ~0.19 m/s (too thick, and the wet layer too thin, for daughter drops) |
| `pearl_fans.toml` | round 5: fine lines (colour carried finer than the flow grid), more and thinner fan rays with hairline streaks, and pearl in the lighter inks |
| `forest.toml` | round 6: greens and dark browns with yellow highlights on a pre-blended base (graded bands, knifed into striations); drips along the knife's path |
| `ember.toml` | round 6: oxblood, plum and umber through rust and orange to ochre, gold and cream; a cluster of large drips near the middle |
| `dusk.toml` | round 6: navy, indigo and violet into teal, aqua and dusty rose with ice-blue highlights; many smaller drips, finer knife lanes with hairlines and more fan rays |
| `orchid.toml` | round 6: deep purple, plum and orchid with rose gold, pale pink and gold; two large drips |
| `forest_strata.toml`, `ember_strata.toml`, `dusk_strata.toml`, `orchid_strata.toml` | round 7: the round-6 pieces (same inks, same drips) on a less regular ground: wide calm bands, some near-monochrome and some grading slowly, between stretches of fine striations; the knife only roughens them |
| `match1_thick.toml` | round 8: a study matched by eye to the first reference photo (not included): thick drip paint standing as domes, a dark ground of tonal, irregular blue-grey lines, fans laid out like a knife's load, beads; a low key light |
| `match1.toml` | the same start on the round-7 model (runny drip paint, default light), for comparison |
| `match1_particles.toml` | the study with a brown cloud in the ground and particles: brown grains, fine dark grains in the light paint, a faint granulation |
| `indigo_domes.toml` | round 9: three very large drops at the start fill most of the frame and press into each other; indigo, ultramarine and blue-grey with copper, gold and cream; drip paint with a yield stress (5 Pa), so they stand as tall domes |
| `malachite_dome.toml` | round 9: one very large drop fills the middle of the frame, two smaller ones land on its edge; deep greens and malachite with jade, ivory, gold and bronze |
| `oxblood_cells.toml` | round 9: seven large drops packed like cells fill the frame, the ground squeezed into channels between them; black, maroon, oxblood and crimson with rose, blush and gold, teal for contrast |
| `earth_trail.toml` | round 9: a trail of drops, big to small, across a ground of earth colours (less of the frame covered); umber, sienna, ochre and bone with turquoise and gold; grains in the iron-oxide paints |
| `tidal_thread.toml` | round 10: a thread of paint poured from a moving knife lies across the frame in coils, loops and waves, with a finer one laid over it; navy, prussian blue, sea green and aqua with ivory, saffron and vermilion on black and aubergine |
| `moss_planets.toml` | round 10: seven piles of small drops that fell on one another, each drop carrying partly mixed paint; black, umber, forest, moss and jade with gold, ivory and rust |
| `wine_marble.toml` | round 10: five lumps of partly mixed paint scraped off a palette; black, cherry, wine and slate with cream, gold, rose, steel and teal |
| `night_shells.toml` | round 10: six drops that filled while they hung from the knife, with their tails coiled on top; black, midnight, ultramarine, violet and teal with pearl, lilac, rose gold and gold |
| `ammonites.toml` | round 11: eight coiled pours, each thinner and tighter as the knife runs dry, the smaller ones landing on the big ones; black, umber, garnet and copper beside black, viridian, peacock and indigo, with gold, flame, bone and opal |
| `tide_pool.toml` | round 11, a first layout, run small (256 cells); `tideline.toml` is the finished piece: all five ways off the knife in one frame, with drops stacked on a big hanging drop and on a coil, and a fine thread in open loops; navy, deep teal, kelp and black with coral, ochre, shell, sand and sea foam |
| `tideline.toml` | round 12: that layout with its sizes in balance. The thread pours at an ordinary rate (80 mm³/s from 40 mm up) and runs dry, 0.7 mm thick thinning to 0.3 mm, in pale shell and sand with urchin purple and black; `stretch_drag` keeps its loops and lets the strands sink into each other where they cross |
| `ribbons.toml` | round 13, tried small (256 cells); round 14 at full size: two thick ribbons of runnier paint poured across the frame, a big coil and a hanging drop cut off by its edges, three small drops. In the paint set River |
| `pools.toml` | round 13, tried small: a slow S of paint, two very big drops mostly out of the frame, and drops that land into one another. In Moss |
| `lobes.toml` | round 13, tried small; round 14 at full size: a calm dark lobe and a calm bright one of 6 to 7 mm, each made of few dabs, with small detailed drops against them. In Ember |
| `curtains.toml` | round 13, tried small: three poured bands running down the picture, pushed apart by a hanging drop and a coil. In Dusk |
| `afterglow.toml` | round 14, tried small; round 15 at full size: starts from a photo of a sunset (`photo.jpg`, laid out in paint by `[paint.picture]`, below; name one of your own there). The knife is pulled through the wet picture and turned once, then a ribbon and five drops land, lifted off the same picture |
| `eddy.toml` | round 16: a ribbon and four big drops, then one turn of the knife (`kind = "swirl"`, 230°) through all of it while it is still wet; an orange drop lands in the eye afterwards. In Dusk; a second print of the same run is in Moss (`--paint scenes/paints/moss.toml`) |
| `breaker.toml` | round 16: a wave over a low sun. The wave is one coiled pour let go by a knife that moved up and over (`trail_mm`, `trail_turn_deg = 205`); the sun, a pale drop, was there before. In the paint set Estuary; a second print of the same run is in Sunset, with paints named for each drop in `scenes/breaker_sunset.txt` |
| `whorl.toml` | round 16: three big drops let go by a moving knife, their heads off the edges of the frame, their tails winding round one another. In Ember |
| `nocturne.toml` | round 16: a night sky: a ribbon and four big drops, then two turns of the knife (`kind = "swirl"`, 260° each), a wide one and a smaller one beside it, that wind them into two whirls; a pale moon and small pale drops for stars land after it, a dark frond of a drop stands at the left edge, and one small orange drop is the only warm light. In Estuary |
| `plume.toml` | round 16: three big drops, then the knife's tip drawn through them (`kind = "pull"`), three tines one way and one back; small drops on top. In Porcelain; a second print of the same run is in Sunset (`--paint scenes/paints/sunset.toml`) |
| `oriole.toml` | round 16: a broad ribbon that doubles back on itself and a light drop let go off the top right corner; its tail came out as a beak, and a small dark drop landed where the eye is. In Ember; a second print of the same run is in Sunset (`--paint scenes/paints/sunset.toml`) |
| `kelp.toml`, `shoal.toml` | round 16, tried small only: five fronds in one current, in Moss; and drops let go by a moving knife, big to small, all turning the same way, in Reef |
| `upstream.toml` | round 17, a wide picture (24 x 16 mm): a sturgeon, only suggested. The body is one drop let go by a moving knife, the tail fin two small ones, and the plates on its back a thread that coils because the knife moves on slowly while it pours (`drizzle`); snout and fins are drawn out with the knife's tip (`kind = "pull"`). In the paint set Delta |
| `fan_dance.toml` | round 17, a wide picture (25.5 x 17 mm): a peacock jumping spider, only suggested. The fan is a big drop with one stroke down its middle, the legs are strokes drawn out of a smaller drop below it, one of them up a blade of grass, and the eyes are four dark drops (`tail = 0.0`, so nothing lands on top of them). In Peacock |
| `paints/` | round 13: sets of paint for any piece whose blobs form themselves (`[paint]`, below); not scenes |
| `palettes.toml` | colour sets for `palette_sheet.py` and `render_stills.py --ink` (not a scene) |

To see a sprayed piece without its spray, resume from its state before the
spray with the spray moved past the end (about 12 minutes at print size):
`python make_art.py scenes/sweep.toml --resume out/sweep/state_t04.90.npz --set "flow_aid.times_s=[100.0,101.0]" --out out/sweep_nospray`

Every table and key below is optional; defaults are in brackets.

## `[canvas]`
| key | meaning |
|---|---|
| `size_mm` [20] | simulated square of ink (closed walls) |
| `view_mm` [15] | field of view of the picture, centred: one number for a square, `[width, height]` for a wide or a tall picture (the canvas stays square). A tighter frame can have a smaller canvas: the round-13 layouts show 12 mm of 16 mm, and 768 cells there are about as fine as 1024 on 20 mm (21 µm against 20), and 44% fewer |
| `view_offset_mm` [0, 0] | shift the view |
| `cells` [256] | grid cells per side: 256 for a quick look, 512 for a good look, 1024 for print (20 µm cells); also 3, 5 or 7 times a power of two (384, 640, 896) |
| `seed` [1] | random seed: change it for a different piece with the same recipe |
| `fine_lines` [false] | carry the colour on material maps, finer than the flow grid (round 5): lines, edges and rays as fine as the print's pixels, for about 1.6x the run time and ~5x longer print renders. See below |

**Fine lines.** The flow is solved on the grid (20 µm cells at 1024), but with
`fine_lines` every bit of ink also remembers where it started: in the knife
film's puddles, or in a drip, at which depth. The renderer draws each pixel's
colour from those original patterns (puddle edges, stripes, fan rays), carried
to where the flow took them. The colour then stays as sharp as the original
patterns, finer than the grid, instead of being smeared over a cell. The flow
itself is unchanged: a piece with and without `fine_lines` has the same shapes.
States from such runs re-render with or without it (`render_stills.py --coarse`).

## `[inks]`
The palette, in order. Each entry names a base ink from `inksim/materials.py`
and may tweak it:

```toml
blue = { base = "phthalo_blue", viscosity_scale = 2.0, sigma_offset_mN = -1.0, opacity = 0.3 }
```

Base inks: `phthalo_blue`, `quin_magenta`, `hansa_yellow`, `titanium_white`,
`carbon_black`, `pearl_white` and `pearl_gold` (mica: sparkle), and
`flow_aid` (added automatically when the scene uses flow aid).

* `viscosity_scale`: on top of the global one.
* `sigma_offset_mN`: surface tension in mN/m, added after the contrast dial.
  Lower surface tension spreads over the other inks.
* `opacity`: 0 transparent, 1 opaque. Overrides the global value.
* `color`: a different colour for this ink, either a library pigment's name or
  `"#rrggbb"`, the colour a 0.1 mm layer of it shows on white card in the
  prints. Only the optics change, so the ink flows exactly as before.
* `pearl`: share of pearlescent medium mixed in (0..1; 0.2-0.8 is typical). With
  `fine_lines`, its flakes are laid down and turned by the flow, so the sheen
  follows the ink: satin streaks along the knife's drag, radial sheen on the
  drops. Without `fine_lines` they sparkle at random (round 2's mica). Also
  `pearl_nm` (a coloured interference pearl, peak wavelength in nm) and
  `pearl_reflectance`. Render-time only: try others with
  `render_stills.py out/<piece> --set inks.white.pearl=0.5`.

### Changing colours after a piece is made

Colour never enters the flow, so a finished piece can be re-rendered in other
colours from its saved state, without simulating it again:

```bash
python render_stills.py out/flow_aid --colors        # each ink's colour now, as #rrggbb
python render_stills.py out/flow_aid --times 14 --upsample 1 --ink blue=#1d3f9a --ink magenta=#e0501f
python render_stills.py out/flow_aid --times 14 --upsample 4 --ink blue=#1d3f9a --ink magenta=#e0501f
python palette_sheet.py out/flow_aid scenes/palettes.toml   # several colour sets side by side
```

The first render is a 768 px preview (about 15 s); the second is the
full 3072 px print (2-3 min). `scenes/palettes.toml` holds named colour sets
for `palette_sheet.py`. A hex colour is matched exactly where an ink layer can
show it; very dark colours on opaque inks and colours brighter than the card
come out as the closest one, with a note.

## Paint sets: `[paint]` or `--paint` (round 13)

Up to round 12 every line in a blob was one pure ink, flat and bright. A paint set
replaces the inks with paints made of particles: each paint is a mix of a few
pigments, a dab of it is unevenly mixed (so the knife draws it out into graded,
streaky bands), and part of every pigment is coarse enough to be seen as specks.
The sets are files of their own in `scenes/paints/`:

| set | paints |
|---|---|
| `moss.toml` | greens, dark brown and black; yellow, turquoise and cream lights |
| `river.toml` | deep blues, teal and turquoise beside tan and cream; coral, red and gold touches |
| `dusk.toml` | violet, plum, wine and rust with bone; turquoise and gold touches |
| `ember.toml` | black, slate and steel blue against amber, red, brown and bone |
| `reef.toml` | navy, sea green and jade with shell pink and copper; more sheen than the others |
| `porcelain.toml` | round 14, after the second reference photo: near-white with bronze grain, periwinkle and cobalt on deep indigo, with bronze brown and garnet; a hard red, cyan and old rose |
| `sunset.toml` | round 14, after a photo of an evening sky: gray-blue lavender, haze, cream and clear yellow against near-black; honey and burnt orange touches |
| `estuary.toml` | round 16: River with a straw yellow added, for a pale sun |
| `delta.toml` | round 17: Estuary with olive, stone grey, bone and brass added, for a fish |
| `peacock.toml` | round 17, the colours of a peacock jumping spider in a photo by Jürgen Otto: marigold, vermilion, periwinkle, turquoise and silver against near-black; leaf green, dusky mauve, and a blue-green from dark to nearly white for the light in the eyes |
| `bright.toml`, `base.toml` | what the others share (not for use on their own) |

```bash
python render_stills.py out/tideline --looks scenes/tideline.toml --paint scenes/paints/river.toml --times 2.9 --upsample 1   # a finished piece in other paints
python make_art.py scenes/ribbons.toml                                     # this scene names its set
python make_art.py scenes/ribbons.toml --paint scenes/paints/ember.toml    # the same scene in another one
```

A scene names its set with `[paint]`, `set = "paints/river.toml"` (from the scene
file's folder). It then needs `[canvas] fine_lines = true`, and its drips have to be
`[[drip]]` tables with one of the formed patterns (`hang`, `coil`, `drizzle`,
`stack`, `dollop`). All its paint flows alike, as one ink with the mean properties
of the five library pigments. So the flow doesn't depend on the colours: a finished
piece can be painted again with any set, exactly, and a run takes about a fifth less
time. A finished run keeps the paints it was made with, even if its scene file changes
later. To draw it in others, name them on the command line, with `--paint` or `--set`.
Pieces with formed blobs from rounds 10 to 12 can be painted again too. Their
blobs are formed once more for it (a few minutes, once), checked against the ones the
run used, and kept in `<run>/places.pkl`.

### `[paint.picture]`: a photo as the starting paint (round 14)

Lays a photo out in the set's paints before anything moves: on the palette the knife
works through, so every blob is a swirled piece of it, and as the wet film on the canvas.

```toml
[paint.picture]
file = "photo.jpg"             # from the scene file's folder
on = ["ground", "palette"]
```

```bash
python render_stills.py out/ribbons --times 3.2 --upsample 2 --paint scenes/paints/sunset.toml --picture scenes/photo.jpg    # a finished piece, as if the photo had been its paint
```

Its colours are mixed from the set's pigments, bronze and blue specks included: at most
240 mixes, each graded from one recipe to another. From there on it is paint like any
other. The run prints how far the mixes are from the photo; paint can't be as black as
deep shade or as bright as the sky, so those come out as near as the pigments allow.

| key | meaning |
|---|---|
| `on` [both] | `"ground"`: the wet film; `"palette"`: what the drops are lifted from |
| `crop` [0, 0, 1, 1] | the part of the photo used: left, top, right, bottom, as shares |
| `ground_mm`, `ground_at_mm` [it just covers the canvas] | how wide the photo lies on the canvas, and where its middle is. Beyond its edges it runs back, mirrored |
| `palette_mm` [the palette's 24], `palette_at_mm` [0, 0] | the same on the palette, from its middle. Wider: calmer drops, each from one part of the photo |
| `lilac_deg` [0] | turns the photo's blues this far toward lilac first |
| `sheen` [1] | how much of the pigments' pearl stays. Where the wet picture is nearly level, full pearl shows as pale scratches; `afterglow.toml` keeps 0.15 |
| `pigments`, `dust` | what it may be mixed from, and the specks that go into every mix (the set's `[picture]` table has them) |
| `max_px` [2400], `seed` [1] | the size the photo is read at; another choice of the 240 mixes |

A drip can place the photo its own way: `paint = { picture_mm = 60, picture_at_mm = [4, -9] }`.
On a finished piece, try another spot with `render_stills.py --set drip.0.paint.picture_mm=150`; the flow stays.
The run's folder keeps the photo's mixes in `patterns.pkl`, so treat that file as you would the photo.

A drip can have a `paint` table of its own, which changes the set's `[palette]` for
that drip, for example `paint = { tone = 0.9, dabs = 12 }`:

| key | meaning |
|---|---|
| `tone` [0] | -1 mostly the dark paints, 1 mostly the light ones |
| `dabs`, `seed`, `blend_um`, ... | any key of the set's `[palette]`, below. Fewer dabs make broader, calmer bands |
| `paints`, `weights`, `accents` | by name, so these only count while the piece wears the set the scene was written for. In another set, name them again on the command line: `--paint scenes/paints/sunset.toml --set 'drip.0.paint.paints=["cream", "sunlight"]' --set 'drip.0.paint.weights=[0.7, 1.1]'` keeps a sun pale yellow (round 16) |

What a set file holds. `like = "bright.toml"` starts from another set; a paint of the
same name replaces that set's recipe, everything else is added or changed.

| table | keys |
|---|---|
| `[inks]` | the pigments, written like a scene's `[inks]` |
| `[paints]` | the mixes: `slate = { black = 0.5, white = 0.3, blue = 0.2 }`. A pigment is also a paint, unmixed |
| `[palette]` | `paints` and `weights`: a chain of related paints and how much of each; `accents`, `accent_weights`, `accent_dabs`, `accent_size`: small dabs in between; `dabs`: how many; `seed`; `drift`: how far a dab's recipe goes toward a neighbour in the chain; `blotch`, `blotch_mm`: how blotchy it is; `shuffle`: how loosely related paints lie side by side; `blend_um`, `blend_patchy`, `blend_patch_mm`: how far fine pigment has wandered off the lines (median), how much that differs from place to place, and the size of the places |
| `[base]` | the ground's `ramp`, `tone_weights` and `accents`, by paint; `drift`: as above |
| `[particles]` | per pigment `coarse` (the share seen as particles; at 1 the pigment never tints the paint it is in, so a bright red can carry bronze and blue specks and stay bright), `size_um` and `tilt` (0: equal areas in every octave of size, more: smaller ones). For all: `stray_um`, `stray_patchy` (how far a 10 µm particle has strayed), `patchy`, `patch_mm` (how unevenly they lie), `buried`, `floc_um`, `seen_um`, `glow_um` (the fine clumps and how light softens them), `seed` |
| `[render]` | `exposure_times`: brightness on top of the scene's own; `black_point`: how deep the blacks are; `lens_um`: how much the lens blurs. They go before the scene's |

## `[physics]`
| key | meaning |
|---|---|
| `viscosity_scale` [1] | multiplies every ink's viscosity (inks are ~1.5-2.5 mPa·s; 30 gives a cream-like 45-75 mPa·s). Flow aid is not scaled |
| `sigma_contrast` [1] | multiplies each ink's surface-tension difference from the palette mean: 0 = all equal, 3 = three times the assumed differences |
| `film_mm` [0.1] | wet film left by the knife |
| `marangoni_cap` [0.06] | top speed (m/s) of surface-tension-driven flow |
| `dt_max` [0.02] | largest time step, s |
| `cfl` [0.35] | round 9: how far paint may move per time step, as a share of a cell (the step is cut in half whenever it would reach 0.9). The round-9 print runs were resumed at 0.45 after their first ~0.6 s (about 1.35 times fewer steps while the large drops slump); `afterglow.toml` and the round-16 scenes set 0.45 |
| `solver_mix` [0] | round 12: start each cycle of the pressure solver from the best mixture of its last results; 6 works well. The picture is the same (heights within 0.0001 µm in a test), but thick paint that resists stretching (`stretch_drag`) needs half the cycles or fewer. 0: plain cycles, as in older pieces |
| `solver_quick` [false] | round 16: the same solver written leaner (`inksim/quick.py`; needs `solver_mix`). A solve takes a quarter less time, a whole step about a tenth, and the answer is the same up to rounding. The round-16 scenes turn it on |

## `[tilt]`: tip the canvas while the paint is wet (round 13)

```toml
[tilt]
angle_deg = 25
toward_deg = 60          # downhill: 0 = right, 90 = down the picture
start_s = 1.5
end_s = 3.0
ramp_s = 0.3             # time to tip it, and to lay it flat again [0.3]
```

Paint then runs downhill, fastest where it is thickest, and drops stretch into
tongues. Use `[[tilt]]` for several in turn. The speed at the surface is about
rho g sin(angle) h² / (2 mu): 1.5 mm of paint of 5 Pa·s at 25° moves about 1 mm a
second, so thick drip paint (`body` 1000 or more, 54 Pa·s) hardly runs at all.

## `[drying]`
| key | meaning |
|---|---|
| `set_time_s` [0 = never] | the knife film stops flowing after about this long. Thicker puddles take longer, in proportion to their thickness. This is sped up: real ink takes tens of minutes |
| `start_s` [0] | when drying starts |
| `skin_mm` [none] | round 8: a spot has skinned over (late drops bead on it) once this much water has evaporated from it, mm, as well as by the old rule (set fraction). Thick drips of heavy paint stay soft inside for a long time, but their surface skins like any other: `0.04` lets late beads sit on them. `true` takes `skin_evaporated_mm` from `ASSUMPTIONS.md` |

## `[base]`: puddles on the palette before the knife
| key | meaning |
|---|---|
| `puddles` [18] | number of colour patches |
| `weights` | how much of each ink, e.g. `{ blue = 0.3, white = 0.2 }` |
| `softness_mm` [0.45] | blur of patch edges |
| `warp_mm` [1.0], `warp_scale_mm` [1.5] | how wobbly the patches are |
| `ridge` [0.18] | relief of the knife lanes |
| `kind` ["puddles"] | `"bands"`: the inks laid down in bands with the joins partly blended (below); `"tones"`: fields of graded tone, some finely lined (round 8, below) |

### `kind = "bands"`: inks laid in bands and partly blended (round 6)
A painter lays the inks down side by side and works the joins with the knife, so
the surface grades from one ink into the next. The bands run across
`direction_deg`, bent by a smooth random warp; they take the inks of `order` by a
walk along that list (onward, mostly, else back), so neighbouring bands are
neighbours in the list: order the inks as a ramp, e.g. light to dark. Each join
between two bands blends them over its own width; some stay sharp. Then drag a
knife (`[[stroke]]`) over the bands: along them for long graded streaks, at a
slant for a marbled look, straight across for flame-like fringes.
Round 7: with `fine_share`, wide bands alternate with stretches of fine
striations. A long knife drag combs those into zigzags, so the `_strata` scenes
drag the knife only 0.4 mm, along the bands, with soft lanes. On so short a
drag full hairlines notch the band edges, so their prints are drawn with
`render_stills.py --hairlines 0.3`.
`python base_preview.py scenes/forest.toml` shows the base in a few seconds, in
`out/forest_base.png` (`--vary base.seed 1 2 3 4` for one tile per value,
`--crop x,y,size` for a close-up, `--drips` to outline where the drips land).

| key | meaning |
|---|---|
| `order` [the inks as listed] | the ramp the bands walk along |
| `weights` | each ink's band width factor, e.g. `{ yellow = 0.45 }` for narrow highlights |
| `band_mm` [2.5], `band_jitter` [0.5] | mean band width, and its spread (fraction) |
| `blend_mm` [0.2, 1.0] | range of each join's blend half-width (capped at 0.45 of the narrower band) |
| `sharp_share` [0.3] | share of joins left sharp |
| `direction_deg` [0] | the bands run across this direction |
| `warp_mm` [2.0], `warp_scale_mm` [2.5] | how far, and over what distance, the bands bend |
| `persist` [0.7] | how often the walk keeps going the same way along the ramp |
| `seed` [the canvas seed] | another layout of the bands, with the same drips |
| `accents` | crisp puddles on top: `{ inks = ["black"], weights = [1.0], share = 0.15, puddles = 40, softness_mm = 0.12, warp_mm = 1.0 }`; `share` of the puddles hold an accent ink, the rest show the bands |
| `fine_share` [0] | round 7: share of the ground in stretches of fine striations; the rest is wide bands (below) |
| `stretch_mm` [1.0] | how long the stretches are: wide and fine alternate every 4 or 5 times this, across the bands |
| `fine_band_mm` [0.03, 0.2] | band widths inside a fine stretch (drawn log-uniformly) |
| `fine_persist` [0.3] | the walk along the ramp inside a fine stretch: low, so neighbouring inks alternate |
| `fine_sharp` [0.7] | share of the joins between fine bands left sharp |
| `blend_rel` [none] | e.g. `[0.0, 0.45]`: a join blends over at least this share of the narrower band, so a wide band can grade all the way across |

### `kind = "tones"`: fields of graded tone, some finely lined (round 8)
The reference photos' grounds are not bands of different colours taking turns:
they are fields, mostly shades of one colour family, some calm (one tone or a
slow gradient, crossed by a few thin lines) and some finely lined, where the
lines' shades drift in darker and lighter packets and their widths vary by ten
times. So the inks are given as a `ramp` from dark to light (tone 0 = the first
ink, tone 1 = the second ...; tone 1.5 is a half-and-half mix), and each field
gets a tone on that ramp. Nothing repeats, so no field or stripe sequence recurs
(the "mints" look of round 7's fine stretches came from neighbouring inks
alternating).

| key | meaning |
|---|---|
| `ramp` | the inks, dark to light |
| `direction_deg` [0], `warp_mm` [1.5], `warp_scale_mm` [2.5] | as for bands: the fields run across this direction, bent by a smooth warp |
| `field_mm` [1, 5] | widths of the random fields (log-uniform) |
| `field_step` [1.2] | how far, in ramp steps, one field's tone moves from the last |
| `tone_weights` | how often each tone is chosen, e.g. `{ black = 1.4, white = 0.3 }` |
| `lined_share` [0.45] | share of the random fields that are finely lined |
| `line_mm` [0.02, 0.25] | widths of the lines in a lined field (log-uniform, drifting) |
| `line_spread` [0.45] | how far a line's shade strays from its field's tone, ramp steps |
| `line_corr` [0.8], `line_jitter` [0.15], `width_corr` [0.6] | how the shades and widths drift from line to line (packets) |
| `contrast_rate` [0.08] | share of lines far off the field's tone (light in dark fields, dark in light ones) |
| `accents` | `{ inks = [...], weights = [...], rate = 0.03 }`: a share of lines in an ink off the ramp |
| `gradient_share` [0.5], `gradient_span` [1.5] | share of the calm fields that grade, and by up to how many steps |
| `calm_lines` [0.4] | thin lines per mm across a calm field |
| `line_sharp` [0.35], `line_soft` [0.05, 0.4] | share of joins between lines left sharp; the others blend over this fraction of the narrower line |
| `field_soft_mm` [0.1, 0.8] | blend between fields |
| `snap` [0.3] | share of lines in a pure ramp ink rather than a mix |
| `seed` [the canvas seed] | another ground, the same drips |
| `plan` | explicit fields, laid across from `plan_start_mm` on: `{ width_mm = 2.0, tone = 1.5 }` or `tone = [a, b]` (a gradient), `lined = true`, and per-field `spread`, `contrast_rate`, `accent_rate`, `calm_lines`; `ink = "blue"` for a field of one ink off the ramp. Random fields fill the rest |
| `plan_start_mm` [0] | where the plan starts, across the fields |

`python base_preview.py scenes/match1_thick.toml --fans` shows the ground with
the drips' fans laid flat on it (before they flow), to place them.

**Clouds** (round 8, `[[base.clouds]]`, tones grounds). Uneven patches of one
ink worked into the ground before the drips, like the rust-brown patch in the
first photo. A smooth random field is cut so that a share of the canvas lies
above it; there the ink grades in. Drawn in the bands' own frame and stretched
along them, a cloud follows their bends and catches some lines more than their
neighbours, and the knife and the flow streak it further. Give it a host for
`[[render.grains]]` (below) to draw it as particles. Each cloud has its own
random stream, so adding one moves nothing else.
| key | meaning |
|---|---|
| `ink` | the cloud's ink |
| `share` [0.5] | share of the canvas (or of the disc) the cloud covers |
| `amount` [0.8] | the ink's share of the mix at the cloud's heart |
| `scale_mm` [1.0] | size of the patches (across the bands) |
| `stretch` [1] | how much longer the patches are along the bands than across |
| `soft` [1.0] | how gradually a patch fades out (larger: softer edges) |
| `mottle` [0.5] | a finer field at a quarter of the scale, so patches are patchy inside |
| `at_mm`, `radius_mm`, `edge_mm` [0.3 x radius] | keep the cloud within a disc |
| `seed` [its place in the list] | another layout of this cloud |

`render_stills.py --add-clouds` lays a scene's clouds (e.g. from `--set
'base.clouds=[...]'`) into the saved ground of a run made without them. Their
colour then shows where the flow carried that part of the ground, but the flow
did not feel them (their ink's surface tension and viscosity played no part).

## `[[stroke]]`: tools that shape the base film (applied in order)
`kind = "knife"`: a straight drag; lanes across the blade move different amounts (streaks).
`direction_deg`, `travel_mm`, `lane_mm` (streak width), `contrast` (lane variation),
`depth_exponent` (top of the film moves more), optional `center_mm`, `width_mm`.
Round 6: `hairline_mm` [0.02] and `hairline_contrast` [0] add much finer lanes on
top (a nicked blade, paint that is itself streaked); best with `fine_lines`. They
leave no relief. `--set stroke.0.travel_mm=3` changes the first stroke.

`kind = "comb"`: a marbling comb (parallel tines). `direction_deg`, `travel_mm`,
`spacing_mm`, `sharpness_mm` (how narrow each tine's pull is), `offset_mm`, `width_mm`.

`kind = "swirl"`: a stirring twirl. `center_mm`, `radius_mm`, `angle_deg`
(turn at the centre), `depth_exponent`.

`kind = "stir"` (round 8): the ground worked over as it was laid, a random smooth
flow that keeps areas (so lines bend, crowd together and thin out, but never
cross). `travel_mm` (how far the ink moves), `scale_mm` (size of the eddies),
`seed`. Two of them, one large and slow and one small (0.1 mm over 0.35 mm),
give long bends with a waver along every line.

`kind = "pull"` (round 16): the knife's tip drawn through the paint along a curve. What
it touches is dragged along for a while and left behind, and the paint round it closes in
again, so a round drop comes out as a wing or a feather. `path_mm` (points it passes),
`radius_mm` [0.5] (of the tip), `carry` [0.75] (its speed the paint picks up; paint is
dragged about 2 x radius x carry / (1 - carry): 3 mm for 0.5 mm at 0.75, 5.7 mm at
0.85), `depth_exponent` [1] (the top moves more), `lift` [0.25] (share of the path over
which it is lifted out), `tines` [1] and `spacing_mm` [2.5 x radius] (a fork). Mostly
used late, as a `[[tool]]`, through drops that have landed.

## `[speckle]`: dark grains in the light inks (round 8)
The photos show fine dark grains scattered through the pale paint, in the
ground and in the drips. They are dots of `ink` (e.g. a brown) wherever one of
the `hosts` inks is, placed on a hashed grid so they do not depend on the run.
| key | meaning |
|---|---|
| `ink`, `hosts` | the grains' ink, and the inks they show in |
| `density` [0.2] | chance of a grain in each grid cell |
| `cell_um` [60] | grid cell, µm (0.3 per 150 µm cell is about 13 grains per mm²) |
| `size_um` [5, 15] | grain diameters |
| `strength` [0.9] | how much of the host the grain replaces |
| `ground` [true], `drips` [true] | where they appear |

## `[[tool]]`: the same tools dragged through the wet ink later
Same keys as `[[stroke]]`, plus `t` (seconds). Use it for a swirl after the drips.

## Drips
Explicit drips:

```toml
[[drip]]
t = 0.4                       # landing time, s
at_mm = [8.0, 9.5]
diameter_mm = 1.6
stripes = ["blue", "white", "magenta"]   # inks the knife carried, across the drop
widths = [1.0, 0.4, 0.8]
angle_deg = 30                # stripe direction
swirl = 1.2                   # twist of the stripes at the centre
slide_speed_m_s = 0.5         # sideways speed as it left the knife [0]
slide_direction_deg = 20      # ... and its direction
```

Random drips, `[drips]`: `count`, `diameter_mm = [min, max]`, `height_mm` [30]
(drop height, sets impact speed), `times_s = [first, last]`, either `region_mm =
[x0, x1, y0, y1]` or `path_mm = [[x, y], ...]` (the knife drips as it moves
along this path) with `jitter_mm`, `stripes = [min, max]` inks per drop,
`inks = [...]` and `ink_weights = [...]` to choose from, `swirl` (spread of twist).

How far a drop spreads on impact follows from its size, speed, viscosity and
surface tension (Laan et al. 2014 scaling, calibrated to the Basilisk runs).

**Sideways speed.** A drip that leaves a moving knife keeps the knife's
sideways speed all the way down (air drag takes only ~3 % of it over 3 cm), so
it lands at a slant and skids on. The film round it is pushed aside ahead of
it and closes in behind, which curls the ink on either side of its track into
a pair of eddies.
| key | meaning |
|---|---|
| `slide_speed_m_s` [none] | `[min, max]` sideways speed of each drip, m/s. A knife moved briskly is 0.3-1 m/s |
| `slide_direction_deg` [along `path_mm`, else random] | the way the knife was moving; each drip varies by ±15° |

The skid is U × (D/V + ρ h H / μ): the drop keeps its speed through the
impact (D/V, ~2 ms), then friction on the card stops the puddle (h: puddle
thickness, H: puddle plus the film under it). For the round-2 inks (×30
viscosity) that is 0.5 mm at 0.2 m/s and 2.7 mm at 1 m/s; it is capped at
three drop diameters.

**Trains of drips.** A knife held over one spot drips several times, each drip
smaller as the knife empties, and a main drop can be followed by smaller
satellite drops from the thread behind it. Both land on or beside the first.
| key | meaning |
|---|---|
| `train` [none] | `[min, max]` drips per spot |
| `train_shrink` [0.6, 0.85] | each drip's diameter relative to the one before |
| `train_gap_s` [0.1, 0.6] | time between drips of a train (0.01-0.03 for satellites) |
| `train_scatter_mm` [0.25] | how far from the first drip the later ones land (spread) |

Later drips of a train carry the same inks as the first, with slightly
different stripe widths and angles, and similar sideways speed.

**Fanned drips** (round 4, after the reference photos). As a drip pinches off
the knife, its neck stretches the colour boundaries on its surface toward the
tail, so seen from above after landing they are rays meeting where the tail
came down, often off-centre. `pattern = "fan"` draws every random drip that
way (the default `"stripes"` is the parallel bands with a twist at the centre).
| key | meaning |
|---|---|
| `pattern` ["stripes"] | `"fan"`: stripes as rays from the tail point |
| `apex_offset` [0.0, 0.6] | where the tail lands, in drop radii from the centre |
| `fan_repeats` [1, 3] | how many times the knife's stripes go round the apex |
| `fan_twist` [0.6] | spread of how much the rays curve (radians per drop radius) |

| `fan_streaks` [0] | hairlines of the drip's other inks per stripe, on average (round 5; best with `fine_lines`) |
| `fan_blend` [0], `fan_blend_width` [0.15, 0.45] | share of the joins between a drip's stripes already partly blended on the knife, and their half-width as a fraction of the narrower stripe (round 6) |

Fan parameters come from their own random stream, so switching a scene to
`"fan"` keeps every drip where, when and as big as before. An explicit
`[[drip]]` takes `pattern = "fan"` with `apex`, `apex_deg`, `twist`, `repeats`
and `streaks`.

**A knife's load, not a pinwheel** (round 8). With `fan_repeats` the knife's
stripes went round the apex several times, the same order each time, which
made peppermint-candy pinwheels. `layout = "load"` on a `[[drip]]` (or
`fan_layout = "load"` in `[drips]`) lays the fan out once round instead: a few
broad sectors of the main inks and, between them, streaky zones of many thin
stripes of the other inks, widths drawn log-normally, never the same ink twice
in a row. Hairlines run through the broad sectors, and a broad sector can shade
into another ink across its width.
| key | meaning |
|---|---|
| `broad` | the broad sectors' inks, in order round the apex |
| `broad_widths` | their relative widths |
| `broad_share` [0.45-0.75] | share of the circle the broad sectors take |
| `zone_widths` | how the rest is shared out between the gaps after each broad sector (the streaky zones) |
| `thin` [8, 20] | how many thin stripes in all |
| `thin_sigma` [0.9] | spread of their widths (log-normal) |
| `stripes`, `widths` | the thin stripes' inks and how often each comes |
| `streaks` [0.6] | hairlines per stripe |
| `fade` [0] | chance that a broad sector shades into another ink |
| `fade_only`, `fade_inks` | which sectors may, and into which inks |
| `phase` [random] | turns the whole fan (radians), to put the sectors where wanted |
| `fan_seed` | another draw of the stripes, with nothing else changed |

In `[drips]`, for random drips: `load_broad` [2, 3] sectors, `load_broad_share`,
`load_thin`, `load_thin_sigma`, `load_fade`.

**Blobs that form themselves** (round 10). Nothing is drawn on these drips. A few
dabs of unmixed paint are partly mixed on a palette by strokes of the knife, and
each blob gets its colours from the way it leaves the knife. `pattern` on a
`[[drip]]` picks the way:
| `pattern` | what happens |
|---|---|
| `"hang"` | a drop hangs from the edge and fills through its neck; it tips a little as it falls, and the thread behind it lands on top in coils |
| `"coil"` | a thread of paint coils up on one spot, like honey, and the pile slumps as it grows |
| `"drizzle"` | the same thread from a moving knife: tight coils where the knife is slow, loops, waves, then a straight line where it is faster than the thread falls |
| `"stack"` | many small drops fall on one another; each pushes the older paint aside, keeping its area (the map of paper marbling) |
| `"dollop"` | a lump of the partly mixed paint is scraped up and let go |

```toml
[palette]
inks = ["navy", "sea", "ivory", "saffron", "black"]    # the dabs [all the scene's inks]
weights = [1.3, 1.1, 0.8, 0.45, 1.0]                   # how much of each [equal]
dabs = 26
strokes = 7
seed = 4

[[drip]]
t = 0.0
at_mm = [7.4, 11.6]
diameter_mm = 5.4
pattern = "dollop"
load_mm = [4.2, 3.6]
heading_deg = -45
```

`python palette_view.py scenes/<scene>.toml` draws the mixed palette with a grid,
to choose a `seed` and the spots to load from.

`[palette]`:
| key | meaning |
|---|---|
| `inks`, `weights` | the dabs' inks and how much of each |
| `dabs` [24] | how many dabs |
| `strokes` [6] | how many strokes of the knife: more make finer streaks |
| `seed` [1] | another arrangement of dabs and strokes |
| `size_mm` [24] | width of the palette's paint; positions on it run from -size/2 to size/2 |
| `blade_mm` [8], `depth_mm` [3] | the knife's edge in the paint, and the paint's thickness (it sets how far a stroke drags the paint beside it) |

Every formed `[[drip]]`:
| key | meaning |
|---|---|
| `t`, `at_mm`, `diameter_mm` | when, where, and the diameter of a round drop of the same volume |
| `seed` [1] | another blob of the same kind |
| `load_mm` [a busy spot] | where on the palette the knife picked up its paint |
| `palette` | a table that changes `[palette]` for this drip alone |
| `film_mm` [1] | thickness of the paint on the knife (`hang`, `coil`, `drizzle`): thinner draws on more of the palette, so more and finer stripes |
| `feed_wander_mm` [1] | how far the lowest point of the edge moves meanwhile: bunches the stripes on one side |

One kind only:
| pattern | keys |
|---|---|
| `hang` | `tip_deg` [22] and `tip_toward_deg` [random]: how far it tips over, and which way; `tail` [0.05]: share of the paint in the thread that lands on top (0.0: none, the drop stays round and smooth); `round_ends` [false]: round 11, the tail's ends are rounded instead of cut square |
| `coil`, `drizzle` | `rate_mm3_s` [30]: how fast it pours; `knife_mm` [`height_mm`]: how high the knife is held (higher: thinner thread); `thread_Pa_s` [8]: viscosity while it pours |
| `coil` | `wander_mm` [0.5]: how far the hand drifts; `cap` [0.8]: height of the pile when the pour ends, in drop diameters; `runs_dry` [off]: round 11, the share of the paint on the knife that this coil uses up. The flow falls as the knife empties (as what is left, cubed), so the thread thins and its coils tighten towards the middle: broad bands outside, finer lines inside. 0.3-0.65 looks best with `rate_mm3_s` 400-800; above ~0.7 the last lines are too fine to see. `true` takes `coil_runs_dry` from `ASSUMPTIONS.md` |
| `drizzle` | `path_mm`: points the knife passes, relative to `at_mm`; `times_s` or `duration_s`: when. Its volume is the rate times the time, so no `diameter_mm`; `runs_dry` [off]: round 12, as for `coil` (the thread thins as the knife empties, and its volume is less: at 0.5, a third of the rate times the time) |
| `stack` | `count` [24] drops; `mixed` [0.3]: share of them that carry partly mixed paint; `uneven` [0.8]: spread of their sizes; `scatter` [0.45]: how far apart they land, in radii of the blob; `drift_mm`, `drift_deg`: how the knife moves meanwhile; `sink` [0.8]: share of its footprint a drop clears; `inks`, `weights`: of the plain drops |
| `dollop` | `gather` [1.2, 2.2]: how much palette goes into the lump, along and across the blade, in drop diameters; `heading_deg` [0]: the blade's direction; `shear` [0.5]: how far the lump's top slides over its bottom |

**Let go by a moving knife** (round 16). Up to here a blob lands as round as it formed.
With `trail_mm` the knife moves on while the paint is leaving it: the head lands and
stays, the rest is strung out behind the knife into a tail, straight or curling. A
strand of thick paint keeps its volume as it is drawn out, so where it is stretched
four times it is half as wide and half as high. For `hang`, `coil`, `stack` and `dollop`.
| key | meaning |
|---|---|
| `trail_mm` [none] | how much further the end of the tail lands than it would have |
| `trail_deg` [0] | the way the knife was going: 0 = right, 90 = down the picture |
| `trail_turn_deg` [0] | how far it turned on the way; positive: clockwise. Tried up to 205 |
| `trail_curl` [1] | 0: an even arc; larger: straighter at first and tighter at the tip |
| `trail_power` [2.5] | larger: a rounder head and a thinner tail |

These blobs need `[canvas] fine_lines = true`, and suit thick drip paint (`body`,
`yield_Pa`). `[canvas] blob_um` [6] is the spacing their colours are kept on (four
times finer at the surface). A run forms all its blobs before the flow starts, and
keeps them in `out/_blobs/`; the stroke maps of a palette are kept in
`out/_palettes/`. A second run then starts at once, and both folders can be deleted.
`python make_art.py scenes/<scene>.toml --form` only forms the blobs (a thread that
crosses the frame takes about 3 GB of memory for a moment).

**Composing a layout** (round 16). What worked in that round's eight layouts:
- One strong gesture for the whole frame, such as a wave, a whirl or fronds in one
  current. Everything else is smaller.
- A wide range of sizes: three or four shapes of 4 to 6 mm, one or two of 2 to 3 mm
  and a few of 0.4 to 1 mm.
- The big ones partly off the frame (seen over 12 mm, a 16 mm canvas shows 2 to
  14 mm) and 0.3 to 0.6 s apart, so that they cut one another. Then hardly any
  outline is a full circle.
- Calm areas beside finely lined ones. `coil` with `runs_dry` gives hundreds of
  lines; `stack` and `hang` with `paint = { dabs = 12 }` give a few broad bands.
- Round drops last, few and small, as accents.
- A shape that should be something, such as a sun or a moon, gets its own `paint`
  with only two or three paints in it.
- First a try with `--cells 256`. It takes 6 to 9 minutes, and its forms are those
  of the 768-cell run. Only lines combed by the knife's tip (`pull`) come out shorter
  and softer there (at 128 cells even jagged), so a layout that lives on them, like
  `plume.toml`, gets better in the print run than its try suggests.

**Thick drip paint** (round 8). Paint off a palette knife is often far heavier
than the ink of the ground. `body` in `[drips]` makes every drip's paint that
many times more viscous than the same inks in the ground. The solver carries
how much of each layer is drip paint (it is moved with the flow like the
colours) and raises the viscosity there, in proportion on a log scale. The drips
then stand as domes that keep their size: at `viscosity_scale = 30`, `body =
1000` and 3 mm drops land as domes 6.5-7 mm wide and ~0.9 mm tall, which settle
little before they set and shrink to ~0.55 mm as they dry. With runny drip paint
(no `body`) it takes 1.9 mm drops to reach that width, and they level out to
discs under 0.1 mm tall. Their impact spread follows the thicker paint too. Keep
`skin_mm` in `[drying]` for late beads to sit on them.

**Yield stress** (round 9). Thick paint off a knife does not move at all under
a small push: it has a yield stress. `yield_Pa` in `[drips]` gives the drip
paint one (a Bingham fluid, scaled by how much of the column is drip paint).
Where the shear stress at the bottom of the film is below it, the paint stands
still. It creeps at 1% of its free rate (`yield_creep_floor`), which keeps the
solver stable. Above it, the paint flows at the thin-film Bingham rate:
(1 - r)^2 (1 + r/2) of the Newtonian rate, with r = yield / stress. A dome stops
spreading once its own weight can no longer push its foot along, about
sqrt(2 R tau_y / (rho g)) tall for a dome of radius R. At 5 Pa a 5 mm drop
still stands ~2 mm tall at 14 s; without the yield stress it is 1.1 mm. So
very large drops make tall glossy domes that press into each other instead of
slumping into one flat pool. 2 Pa holds them to only ~1.5 mm, too low for the
light to pick them out.
| key | meaning |
|---|---|
| `body` [none] | the drips' paint viscosity / the ground's (e.g. 100-1000); `true` takes `drip_paint_body` from `ASSUMPTIONS.md` |
| `yield_Pa` [0] | round 9: the drip paint's yield stress, Pa (5 holds big domes ~2 mm tall); `true` takes `drip_paint_yield_stress` from `ASSUMPTIONS.md`; needs `body` |
| `yield_smooth_mm` [0] | round 10: the stress is averaged over this width before it is compared with the yield stress; `true` takes `yield_smoothing` (0.1 mm). Without it, big domes get faint rings of still and moving paint that are not real, and the solver works harder |
| `stretch_drag` [0] | round 12: thick paint resists being pulled longer and thinner as it glides on the wet ink under it. Without it (every piece up to round 11) threads flatten much too fast: in a one-dimensional check a 1 mm thread is nearly 4 mm wide 0.05 s after it lands, where the full equation gives 1.5 mm. `true` takes `drip_paint_stretch` (3) from `ASSUMPTIONS.md`; needs `body`. `python spread_test.py` checks it against the full equation |
| `deposit_height` [none] | round 9: the tallest a drip's deposit may be, in drop diameters (1: no taller than the drop); `true` takes `drip_deposit_max_height`. For thick paint the impact spread (fitted for runny drops) would lay a column ~3x taller than the drop, which then slumps in thousands of tiny steps |
| `crown` [0.03] | round 11: how lobed a landing drop's edge is, as a share of its radius. The lobes stand for the crown that runny ink throws up. Paint this thick lands too gently for one, and the lobes bend the fine lines near a dome's rim, so set 0 with `body` (coils and poured threads never had them) |

**Partial coalescence** (round 4). A drop landing gently on wet ink of its
own kind drains into it only partly when its Ohnesorge number
mu/sqrt(rho sigma R) is low enough. It pinches off a daughter a little under
half its size, which lands back on it a few ms later, and so on. The
threshold is ~0.026 for small drops and falls as the Bond number
rho g R^2/sigma grows (gravity), taken here as 0.026 (1 - Bo). It also needs
wet ink nearly as deep as the drop is wide (a third of its diameter here). So it takes ink about as runny as
straight from the bottle (`viscosity_scale = 1`), a gentle landing
(`height_mm` of a couple of mm) and a deep wet layer (`film_mm`). At
`viscosity_scale = 3`, drips of 1.5-2.1 mm merge completely, and on a 0.3 mm
layer even bottle-thin ink does (Basilisk runs in `basilisk/pc-*`). With the
prints' 0.1 mm film no drip qualifies; `force = true` makes the cascade happen
anyway, as an effect. `cascade = { }` in `[drips]` turns it on.
| key | meaning |
|---|---|
| `oh_max` [0.026] | Ohnesorge number below which a small drop leaves a daughter |
| `bo_max` [1.0] | Bond number at which the threshold reaches zero |
| `ratio` [0.4, 0.5] | daughter diameter / parent diameter |
| `delay` [1.3, 1.8] | from touch-down to the daughter landing, in capillary times sqrt(rho R^3/sigma) |
| `scatter` [0.12] | rms distance from the parent's centre, in parent diameters |
| `speed_m_s` [0.4] | the daughter's landing speed |
| `depth_min` [0.3] | wet-ink depth needed, in drop diameters |
| `force` [false] | cascade whatever the depth (an effect, not physics) |
| `max` [4] | most generations |

## Flow aid
`[flow_aid]`: `sigma_mN` [30] (surface tension of the diluted flow aid), and
random drops `count`, `times_s`, `diameter_mm`, `region_mm`.
`[[flow_aid_drop]]`: explicit drops with `t`, `at_mm`, `diameter_mm`.

Sprayed flow aid: add `bursts` (number of sprays). Then `count` drops in all
land in that many bursts at random times within `times_s`, each burst lasting
`burst_s` [0.05]; sizes are spread evenly in log between `diameter_mm` [0.15,
0.7], so most drops are small. They land at `speed_m_s` [1.5], and anywhere on
the canvas unless `region_mm` is given. A sprayed drop pushes aside at most its
own volume of ink.

What sets the size of a sprayed cell is mostly how runny the ink still is, not
the drop: on fresh ink even 0.04-0.12 mm drops open cells ~1 mm across, while
on ink that has started to set (a viscosity ~50x the fresh value) the same drops
leave dimples of 0.2-0.4 mm. Thin ink sets by `set_time_s`; drips a few tenths
of a mm thick take two to three times longer. So "later" means after the drips
have set too: e.g. `times_s = [14.5, 14.5]` with `set_time_s = 7`.

Each landing resets the time step to 1e-5 s, and it may then grow only 1.25x
per step, so every drop that lands on its own costs ~50 steps (minutes at 1024
cells). `burst_s = 0` lands each burst's drops together, which costs about one
drop's worth per burst; a real spritz spreads its drops over a few hundredths of
a second, less than a cell takes to open.

### A late spritz on any piece: `[spritz]` or `--spritz T`
One burst of fine flow aid at `t_s`, added to a finished piece without
simulating its start again: resume from one of its saved states at or before
`t_s`.

```bash
python make_art.py scenes/fans.toml --resume out/fans/state_t14.00.npz --out out/fans_spritz --spritz 14.5
python render_stills.py out/fans_spritz --times 20 --upsample 4
```

| key | meaning |
|---|---|
| `t_s` | when it lands (`--spritz T` sets it) |
| `count` [45] | drops, anywhere in the view unless `region_mm` is given |
| `diameter_mm` [0.04, 0.12] | sizes, spread evenly in log |
| `burst_s` [0] | spread of landing times |
| `speed_m_s` [1.5] | landing speed |
| `sigma_mN` [30] | the flow aid's surface tension (a scene's `[flow_aid]` value wins) |
| `settle_s` [5.5] | the run goes on at least this long after the spray (unless `--end` says otherwise) |

The spritz draws from its own random stream, so everything before `t_s` stays
exactly as it was. A scene without flow aid gets it loaded for the spritz.

## Beads: `[beads]` or `--beads T`
A drop that lands where the ink has skinned over can't join it: it sits on top
as a bead, a spherical cap at its contact angle. Clear drops (water) become
small lenses that magnify the ink under them and catch the lights; a late drip
of ink becomes a striped dome whose fan rays meet at its tip. Where the ink is
still wet, water mixes in without a mark (not simulated) and drips land as
small fans as usual. A late `[[drip]]` (or any drip) that lands on set ink
beads the same way.

| key | meaning |
|---|---|
| `t_s` | when they land (`--beads T` sets it) |
| `count` [12] | clear drops, in the view unless `region_mm` is given |
| `diameter_mm` [0.12, 0.4] | their sizes, spread evenly in log |
| `ink_count` [0] | small striped drips (satellites from the knife), inks drawn like `[drips]` |
| `ink_diameter_mm` [0.3, 0.8] | their sizes |
| `ink_stripes` [2, 4] | inks per drip |
| `burst_s` [0] | spread of landing times |

Round 8: `[[bead]]` places one clear drop: `t`, `at_mm`, `diameter_mm`.

Round 10: with `bead_light = true` in `[render]`, each bead bends the lamp's light
onto the paint under it. Rays from across the softbox are refracted into the bead
and counted where they land (`bead_light` in `inksim/render.py`): the paint glows on
the side away from the lamp, up to about 2.5 times as bright under a 60 degree lamp,
and a soft shadow lies beyond. Ink beads cast the shadow only. Clear beads are drawn,
not simulated, so they can be moved, added or relit on a finished piece:

```bash
python render_stills.py out/wine_marble --times 19.95 --upsample 4 --format png --focus-stack 8 --tag stack \
       --looks scenes/wine_marble.toml --beads-from scenes/wine_marble.toml
```

Whether a spot has skinned over is `bead_set_fraction` in `inksim/materials.py`
(its viscosity up ~1000x); thin ground sets first, thick drips last. The contact
angles (60° water, 35° ink) are assumptions there too. Beads don't flow and
their evaporation isn't followed: the picture is the moment soon after they
land. Like the spritz, they can be added to a finished piece:

```bash
python make_art.py scenes/pearl_fans.toml --resume out/pearl_fans/state_t14.00.npz \
       --out out/pearl_fans_late --spritz 14.5 --beads 19.9 --set beads.ink_count=4
```

## `[render]`
| key | meaning |
|---|---|
| `substrate` ["white"] | `"white"` card, `"paper"` (warm, fibre texture) or `"metal"` (brushed aluminium) |
| `brush_deg` [20] | brushing direction of the metal |
| `opacity` [0] | 0 transparent inks .. 1 opaque inks (colours stay saturated) |
| `upsample` [3] | print pixels per cell: 15 mm at 1024 cells and upsample 4 = 3072 px. Big prints go quicker with `render_stills.py --jobs 4` (round 14): four processes share the picture, and it comes out the same to the pixel |
| `f_number` [8] | depth of field (smaller = blurrier where the ink is tall) |
| `focus_stack` [1] | round 9: frames of a focus stack, focused evenly from the ground (the median height in view) up to the tallest ink; each pixel comes from the frame it is sharpest in. 1 is a single shot focused on the ground. At f/8 and life size only about 1 mm of height is sharp, so the tops of 2 mm domes blur in a single shot; the round-9 prints use 8 |
| `exposure` [1] | brightness |
| `black_point` [0] | round 13: how much light (white = 1) still shows as black. 0.01 deepens the blacks and strengthens the colours a little, as in developing a photo |
| `lens_um` [10] | round 13, painted pieces: how much the lens blurs (full width at half maximum) |
| `key_azimuth_deg` [225] | direction of the softbox light (270: from the top of the picture) |
| `shading` [0.38] | round 8: how strongly the key light models the relief: the ink is lit (1 - shading) + shading x (slope term), so 0 is flat. 0.9 with a low key brings out domes |
| `[render.studio]` | round 8: the studio's other settings: `key_polar_deg` [38] (the softbox's angle from overhead; 60 grazes the domes), `key_radiance` [9], `ring_radiance` [1.3] (the overhead ring light; lower it to stop a haze over gentle slopes), `ambient` [0.035], `key_half_w_deg` [20], `key_half_h_deg` [13], `key_soft` [0.15] (round 9: the share of the softbox's half-width that fades out; 0.35 softens its reflection on big domes into glare instead of a hard-edged shape) |
| `bead_light` [false] | round 10: beads gather the lamp's light on the paint under them and cast shadows (see Beads) |
| `fine_sharpen` [16] | with `fine_lines`: how crisp the edges between ink bodies are (4 leaves soft halos round the drops) |
| `fine_smooth` [0] | round 15, with `fine_lines`: average the maps of the ink bodies over this many cells before drawing. A sheet of paint thinner than a cell otherwise prints as a row of beads; 1 makes it an even line and leaves hairs and edges as sharp as they were. Drawing only: `render_stills.py --smooth 1` does it for a finished piece |
| `vignette` [0] | darkening toward the corners |

**Particles** (round 8, `[[render.grains]]`). In the photos some colours are
not a tint but specks: dark particles, dense enough to merge where their paint
is concentrated and scattered dots where it thins out. Each entry draws grains
of `ink` wherever its `hosts` inks are, at print resolution and at a fixed size
(particles do not stretch with the flow; their number does). Every cell of a
hashed grid (`cell_um` wide, the same in any crop or tile) holds one grain with
chance sum(load x host share near the surface), so the grains thin out with
their paint. With `tint` < 1 the hosts keep only that share of their smooth
colour and the rest of it is in the grains. They are drawn at render time, so
they can be added to, or tuned on, any finished piece.
| key | meaning |
|---|---|
| `ink` | the grains' colour (an ink of the piece) |
| `hosts` | `{ brown = 1.0, cream = 0.05 }`: chance of a grain per cell where a host is pure |
| `cell_um` [20] | grid cell, µm (one grain at most per cell; grains reach half a cell) |
| `size_um` [6, 14] | grain diameters (log-uniform), capped at the cell |
| `strength` [0.9] | how much of the mix a grain replaces |
| `tint` [1] | share of the hosts' smooth colour kept |
| `seed` | another scatter |

| key | meaning |
|---|---|
| `end_s` [10] | simulated time |
| `stills_s` [end] | times to save a print, a preview and a state |
| `video_fps` [0] | frames per simulated second (0 = no video) |
| `video_play_fps` [24] | playback rate (half of `video_fps` = 2x slow motion) |

## `[materials]`: change any listed parameter for one piece
Every parameter in `ASSUMPTIONS.md` (the `GLOBAL` table in
`inksim/materials.py`) can be changed for one piece without editing that file:

```toml
[materials]              # the first, brighter pearl sheen of round 5
pearl_tint_white = 0.35
pearl_tilt_poured = 0.5
pearl_tilt_drop = 0.15
pearl_tilt_floor = 0.05
```

or `--set materials.pearl_tint_white=0.35` on the command line. The run's
`log.json` lists the values changed. Those used only by the renderer (all the
`pearl_*` ones, `fine_lines_sharpen`) also work with `render_stills.py --set`
on a finished piece; the others change the flow, so they need a new run. A
misspelt name is refused.
