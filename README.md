# paint-sim

Acrylic paint dripped from a palette knife onto a wet surface, as a simulation. A physics model stirs the paint, drops it and lets it spread. A renderer then draws the result like a macro photo of a patch 12 to 26 mm wide.

<a href="docs/images/breaker-estuary.jpg"><img src="docs/images/breaker-estuary.jpg" width="100%" alt="A wave of fine blue, sea-green, tan and coral lines rises from the left and curls over a pale yellow half circle like a low sun; small round drops hang at its crest like foam."></a>

**Breaker**, in the paint set Estuary. A wave over a low sun. The whole wave is one coiled pour, let go by a knife that was still moving up and over, so every line of the coil sweeps along with it. The sun is a pale drop that was there before.

<table>
<tr>
<td width="50%" valign="top">
<a href="docs/images/plume-porcelain.jpg"><img src="docs/images/small/plume-porcelain.jpg" width="100%" alt="Fine blue, white, brown and indigo lines combed into rows of chevrons, like a wing that spreads from the lower left to the upper right."></a>
<br><b>Plume</b>, in Porcelain. Three big drops, then the knife’s tip drawn through them, three tines one way and one back. It combs their lines into chevrons.
</td>
<td width="50%" valign="top">
<a href="docs/images/whorl-ember.jpg"><img src="docs/images/small/whorl-ember.jpg" width="100%" alt="Orange, near-black, slate and bone paint in long curved bands that sweep in from three sides and wind round a point above the center."></a>
<br><b>Whorl</b>, in Ember. Three big drops let go by a moving knife, their heads half out of the frame and their tails winding round one another.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="docs/images/oriole-sunset.jpg"><img src="docs/images/small/oriole-sunset.jpg" width="100%" alt="A shape like a bird’s head in bright yellow, with a gray-blue lavender band behind the beak and a small dark striped eye, above curved bands of burnt orange, near-black, lavender and cream."></a>
<br><b>Oriole</b>, in Sunset. A ribbon that doubles back on itself, and a light drop let go in the top right corner. Its tail came out as a beak, and a small dark drop landed where the eye is.
</td>
<td width="50%" valign="top">
<a href="docs/images/eddy-dusk.jpg"><img src="docs/images/small/eddy-dusk.jpg" width="100%" alt="A whirlpool of fine violet, navy, orange, bone and black lines round a small orange disc, with broad bone and black bands sweeping in from the left."></a>
<br><b>Eddy</b>, in Dusk. A ribbon and four big drops, then one swirl of the knife through all of it while it was still wet. The orange drop landed in the eye afterwards.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="docs/images/upstream-delta.jpg"><img src="docs/images/small/upstream-delta.jpg" width="100%" alt="A long olive and navy shape, like a fish seen from above, lies across bands of green and deep blue. A gold thread curls along its back, its fins are combed into zigzags, and two pale round drops beside it could be bubbles."></a>
<br><b>Upstream</b>, in Delta. A long drop let go by a moving knife, a thread that coils along it, and a few pulls of the knife’s tip. At second glance, it’s a fish.
</td>
<td width="50%" valign="top">
<a href="docs/images/fan-dance-peacock.jpg"><img src="docs/images/small/fan-dance-peacock.jpg" width="100%" alt="A round yellow fan, striped with orange and blue-gray, rises behind a lavender shape with four dark green eyes in a row and drawn-out legs, one of them on a broad green blade. Thin orange and green lines cross the dark brown around it."></a>
<br><b>Fan Dance</b>, in Peacock. Two big drops beside a ribbon of green, a few pulls of the knife’s tip, and four dark dots in a row. At second glance, it’s a jumping spider.
</td>
</tr>
</table>

Click a picture for a larger one. The lines aren’t drawn by hand, and no image generator is involved. A scene file says which paints lie on the palette, where the drops fall and what the knife does, and the rest is worked out from there. Up close, the paint is made of particles:

<p align="center"><img src="docs/images/plume-detail.jpg" width="70%" alt="Rows of bent stripes in blue, white, rust, tan and near-black, all speckled with bronze, white and black grains."></p>
<p align="center"><sub>A piece of Plume, 4.3 mm wide, at the full size of the print.</sub></p>

## How a piece is made

<p align="center">
<img src="docs/images/small/how-1-palette.jpg" width="156" alt="Blots and thin stripes of teal, navy, sage, tan and coral paint, pulled out into long loops.">
<img src="docs/images/small/how-2-sun.jpg" width="156" alt="A glossy round yellow drop, alone on a dark blue ground crossed by an orange line and a few pale ones.">
<img src="docs/images/small/how-3-swell.jpg" width="156" alt="The yellow drop has flattened a little, and a low swell of blue and teal paint lies in front of it.">
<img src="docs/images/small/how-4-wave.jpg" width="156" alt="A smooth wave of blue, teal, tan and orange lines arches over the yellow drop.">
<img src="docs/images/small/how-5-settled.jpg" width="156" alt="The wave has widened and sagged over the drop. Small round drops sit on its crest, and a striped one lies at the lower right.">
</p>

Breaker, step by step: the paint for the wave, the sun on the wet ground (0.3 s), a swell in front of it (0.85 s), the wave just after it comes down (1.0 s), and the end, when everything has slumped and run together a little and drops of spray have landed (2.7 s). The stages are from a small run, like the one under [Try it](#try-it).

1. **The palette.** Dabs of paint lie side by side, none of them quite evenly mixed, and the knife is drawn through them. The flow round the blade is solved exactly, and every point is traced back to the dab it came from. So the lines get finer and finer, but they never blur.
2. **The drops.** The paint leaves the knife in one of five ways: as a drop that fills while it hangs and then breaks off, as a thread that coils like honey, as a thread laid down by a moving knife, as a pile of small drops, or as a lump that is scraped together. If the knife is still moving when it lets go, the drop is strung out into a tail.
3. **The flow.** The drops land on a wet film, which starts as uneven bands of tone, stirred a little. A thin-film model then follows all of it for about three seconds, with the paint’s weight, its surface tension, how thick it is, and the push it needs before it moves at all (its yield stress). So the drops slump, press into each other and come to rest. The grid has cells of 21 to 27 µm. The colors are carried along separately, so that lines much finer than a cell stay sharp.
4. **The picture.** Each pigment absorbs and scatters light in its own way, and part of it is coarse enough to show as specks. A softbox lights the wet surface, and a macro camera looks straight down on it.

## Try it

You need Python 3.11 or newer. It has only been run on Linux so far.

```bash
git clone https://github.com/evgunter/paint-sim
cd paint-sim
pip install -r requirements.txt
```

Start small, with cells three times as coarse:

```bash
python make_art.py scenes/breaker.toml --cells 256 --no-prints --out out/breaker_small
```

The first time, this takes about 11 minutes on four cores: four to compile the code and form the drops, which are both kept for later runs, and the rest for the flow and three pictures. The one to look at is `out/breaker_small/preview_t02.70.jpg`. It needs up to 4.5 GB of memory and 1.3 GB of disk. Most of the disk space is the drops and their palettes, in `out/_blobs` and `out/_palettes`. You can delete those at any time.

At full size, as shown above, a piece takes two commands, one for the simulation and one for the picture:

```bash
python make_art.py scenes/breaker.toml --no-prints --checkpoint-min 10
python render_stills.py out/breaker --times 2.7 --upsample 5 --format png --jobs 4
```

The simulation of Breaker took 107 minutes on one core. Plume, Whorl, Oriole and Eddy took between 79 and 110. If a run is interrupted, add `--resume out/breaker/checkpoint.npz` to the first command, and it goes on from its last save. The picture takes about three minutes on four cores and up to 5.5 GB of memory. It is saved as `out/breaker/stills/state_t02.70_full.png`, 2880 pixels wide, which is 24 cm in print at 300 dpi. A finished run takes up 0.5 to 0.7 GB.

For the other pieces, put these in the two commands:

| piece | scene | finished run |
|---|---|---|
| Plume in Porcelain | `scenes/plume.toml` | `out/plume` |
| Whorl in Ember | `scenes/whorl.toml` | `out/whorl` |
| Oriole in Sunset | `scenes/oriole.toml` | `out/oriole --paint scenes/paints/sunset.toml` |
| Eddy in Dusk | `scenes/eddy.toml` | `out/eddy` |
| Upstream in Delta | `scenes/upstream.toml` | `out/upstream` |
| Fan Dance in Peacock | `scenes/fan_dance.toml` | `out/fan_dance` |

The last two stop at 2.3 seconds, so change `--times 2.7` to `--times 2.3` for them. They took 54 and 99 minutes on two cores. Their pictures take up to eight minutes and are 4389 and 5022 pixels wide, which is 37 and 43 cm at 300 dpi.

## The same flow in other paints

The colors don’t change how the paint flows. So a finished piece can be painted again with any of the ten sets in `scenes/paints/` (moss, river, dusk, ember, reef, porcelain, sunset, estuary, delta and peacock), without simulating it again.

<table>
<tr>
<td width="33%" valign="top"><img src="docs/images/small/oriole-ember.jpg" width="100%" alt="The bird’s head in orange with a round dark eye, above near-black, slate and tan bands."><br>Oriole in Ember, its own set</td>
<td width="33%" valign="top"><img src="docs/images/small/oriole-sunset.jpg" width="100%" alt="The same bird’s head in bright yellow, above bands of burnt orange, near-black, lavender and cream."><br>in Sunset</td>
<td width="33%" valign="top"><img src="docs/images/small/oriole-river.jpg" width="100%" alt="The same bird’s head in turquoise and blue, above bands of navy, coral, sand and turquoise."><br>in River</td>
</tr>
</table>

```bash
python render_stills.py out/oriole --times 2.7 --upsample 5 --format png --jobs 4 \
    --paint scenes/paints/river.toml --tag river
```

## Starting from a photo

A piece can also start from a photo, laid out in paint before anything moves: as the wet film on the canvas, and on the palette the drops are lifted from.

<table>
<tr>
<td width="57%" valign="top"><img src="docs/images/small/photo.jpg" width="100%" alt="An evening sky, gray-blue above and yellow at the horizon, behind a slope with dark trees."><br>The photo, <code>scenes/photo.jpg</code></td>
<td width="43%" valign="top"><a href="docs/images/afterglow.jpg"><img src="docs/images/small/afterglow.jpg" width="100%" alt="Near-black paint torn into fine hairs curls like a wave over a gray-lavender sky, with a small yellow drop in the hollow, a dark ribbon edged in gold below it and large glossy drops around it."></a><br><b>Afterglow</b>, the piece made from it. The knife was pulled through the wet picture once and turned once, and then a ribbon and five drops landed.</td>
</tr>
</table>

```bash
python make_art.py scenes/afterglow.toml --no-prints --checkpoint-min 10
python render_stills.py out/afterglow --times 3.2 --upsample 5 --format png --jobs 4
```

To use a photo of your own, put it in `scenes/` and name it in the scene, at `file = "photo.jpg"`.

## Making your own

Copy a scene in `scenes/` and change it. This is one drop, the wave in Breaker, with a few finer settings left out:

```toml
[[drip]]
t = 0.9                  # when it falls, in seconds
at_mm = [2.6, 13.2]      # where, on a canvas of 16 x 16 mm
diameter_mm = 6.0
pattern = "coil"         # how it leaves the knife: hang, coil, drizzle, stack or dollop
rate_mm3_s = 480         # how fast it pours
runs_dry = 0.5           # the knife is half empty by the end, so the thread gets thinner
trail_mm = 14.0          # the knife moves on while it lets go: the tail ends this much further on,
trail_deg = -62          # it sets off in this direction (0 is right, 90 is down)
trail_turn_deg = 205     # and turns by this much on the way, clockwise
```

[scenes/README.md](scenes/README.md) explains every setting. For a wide picture like Upstream, give the view two numbers, a width and a height: `view_mm = [24, 16]` under `[canvas]`. Three more commands help before a run:

```bash
# the ground, with the drops outlined
python base_preview.py scenes/breaker.toml --drips

# the paint that one drop is made of, here the wave (the first drop is 0)
python palette_view.py scenes/breaker.toml --drip 2

# a small run in another set of paints
python make_art.py scenes/breaker.toml --cells 256 --no-prints \
    --paint scenes/paints/moss.toml --out out/breaker_moss
```

## What is physics and what is made up

The model is built from known equations: thin-film flow, how light passes through pigments, how a thread of honey coils. The paint itself is mostly made up. Of the 150 numbers that describe it and its surroundings, 127 are assumptions, 6 come from the literature and 3 are measurements of acrylic ink; the other 14 belong to the method. [ASSUMPTIONS.md](ASSUMPTIONS.md) lists them all with their reasons, so that they can be replaced when better ones turn up.

A few things are simplified on purpose. Paint sets in seconds here, not in tens of minutes. How far a drop spreads as it lands is a rule, based on full simulations of falling drops (in `basilisk/`), and isn’t solved for each one. Particles are carried along by the flow, but they don’t settle or clump.

## What’s in here

| file | what it does |
|---|---|
| `make_art.py` | runs a scene |
| `render_stills.py` | draws a finished run: at print size, cropped, in other paints or in other light |
| `inksim/` | the model. `formation.py` and `gesture.py` make the drops, `solver.py` lets them flow, `paint.py` and `materials.py` hold the paint, `render.py` is the camera |
| `scenes/` | one file per piece, the paint sets, and the guide to all settings |
| `base_preview.py`, `palette_view.py`, `palette_sheet.py` | quick looks at a ground, a palette, or a piece in several color sets |
| `spray_test.py`, `spread_test.py`, `swirl_study.py`, `run_demo.py` | small experiments and the first demo |
| `basilisk/` | full simulations of a drop hitting a wet film, for [Basilisk](http://basilisk.fr) |
| `docs/notes.md` | working notes, round by round: what was tried, checked and dropped |
| `ASSUMPTIONS.md` | every number, with where it comes from |

## Credits

Inspired by [Dave Gottfried](https://davegottfried.com/)’s macro photos of dripped acrylic ink. The Porcelain paints take their colors from one of his photos, and the `match1` scenes are a study of another. He isn’t involved in this project, and his photos aren’t included.

The reference for Fan Dance was [a photo of a peacock jumping spider](https://en.wikipedia.org/wiki/Maratus#/media/File:MalePeacockSpider.jpg) by Jürgen Otto ([CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)), and the Peacock paints take their colors from it. That photo isn’t included either.

The code was written with [Claude Code](https://claude.com/claude-code).
