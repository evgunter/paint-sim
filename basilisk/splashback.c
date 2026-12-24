/**
# Splash-back test: an ink drop landing on wet ink of a given depth

Same model as impact.c, plus: pool depth, drop size and speed on the command
line, a taller snapshot window, and a log of every separate piece of liquid
(to see whether a jet throws a smaller drop back up).

Usage: ./splashback LEVEL SIGA SIGB TEND_ms MU_Pa_s DEPTH_mm D_mm V0_m_s [DTOUT_ms]

Axisymmetric two-phase Navier-Stokes (liquid/air) with:
 - surface tension depending on local ink composition (Marangoni), via the
   integral formulation (integral.h) + coupled level-set/VOF interface,
 - a VOF-consistent tracer cA = volume fraction of "ink A" (the drop),
 - gravity, no-slip substrate.

Units: mm, ms, mg  (so 1 mg/mm^3 = 1000 kg/m^3, 1 mg/(mm ms) = 1 Pa s,
1 mg/ms^2 = 1 N/m, 1 mm/ms = 1 m/s).

Axis: x = vertical (axis of symmetry, substrate at x = 0), y = radius.
*/
#include "axi.h"
#include "navier-stokes/centered.h"
#include "two-phase-clsvof.h"
#include "integral.h"
#include "reduced.h"
#include "tag.h"

/* ---- parameters (can be overridden on the command line) ---- */
double D      = 1.5;    // drop diameter [mm]
double V0     = 0.77;   // impact speed [m/s] (3 cm fall)
double HFILM  = 0.3;    // film thickness [mm]
double SIGA   = 0.043;  // surface tension of drop ink [N/m]
double SIGB   = 0.043;  // surface tension of film ink [N/m] (Liquitex ink, Chan & Fried 2024)
double RHOL   = 1.0;    // ink density [g/cm^3]
double MUL    = 0.0015; // ink viscosity [Pa s] (Liquitex ink ~1.5 mPa s)
double TEND   = 40.;    // end time [ms]
double DTOUT  = 1.;     // output interval [ms]
int MAXLEVEL  = 9;
const double DOMAIN = 10.; // [mm]

scalar cA[];      // volume fraction of drop ink (VOF tracer, cA <= f)
scalar sigmaf[];  // local surface tension coefficient

/* substrate (left boundary, x = 0): no slip */
u.n[left] = dirichlet(0.);
u.t[left] = dirichlet(0.);
/* top of domain (right, x = DOMAIN): open; far radius (top): default
   free-slip wall, so the film cannot drain out of the domain */
u.n[right] = neumann(0.);
p[right]   = dirichlet(0.);
pf[right]  = dirichlet(0.);

int main (int argc, char * argv[])
{
  if (argc > 1) MAXLEVEL = atoi(argv[1]);
  if (argc > 2) SIGA = atof(argv[2]);
  if (argc > 3) SIGB = atof(argv[3]);
  if (argc > 4) TEND = atof(argv[4]);
  if (argc > 5) MUL = atof(argv[5]);
  if (argc > 6) HFILM = atof(argv[6]);
  if (argc > 7) D = atof(argv[7]);
  if (argc > 8) V0 = atof(argv[8]);
  if (argc > 9) DTOUT = atof(argv[9]);
  fprintf (stderr, "# level %d sigA %g sigB %g tend %g mu %g depth %g D %g V0 %g dtout %g\n",
           MAXLEVEL, SIGA, SIGB, TEND, MUL, HFILM, D, V0, DTOUT);
  size (DOMAIN);
  origin (0., 0.);
  init_grid (1 << 6);
  rho1 = RHOL;  mu1 = MUL;        // liquid (f = 1)
  rho2 = 1.2e-3; mu2 = 1.8e-5;    // air
  G.x = -9.81e-3;                 // gravity [mm/ms^2]
  d.sigmaf = sigmaf;
  f.tracers = {cA};
  cA.inverse = false;
  TOLERANCE = 1e-4;
  run();
}

event init (t = 0)
{
  double xc = HFILM + D/2. + 0.15;
  refine (sqrt(sq(x - xc) + sq(y)) < D/2. + 0.1 && level < MAXLEVEL);
  refine (fabs(x - HFILM) < 0.1 && level < MAXLEVEL);
  foreach() {
    double ddrop = D/2. - sqrt(sq(x - xc) + sq(y));
    double dfilm = HFILM - x;
    d[] = max(ddrop, dfilm);          // > 0 in liquid
  }
  /* drop-ink fraction from the drop distance only */
  vertex scalar phi[];
  foreach_vertex()
    phi[] = D/2. - sqrt(sq(x - xc) + sq(y));
  fractions (phi, cA);
  foreach() {
    u.x[] = - V0*cA[];
    sigmaf[] = SIGB;
  }
}

/* composition-dependent surface tension: sigma = SIGB + (SIGA - SIGB)*phiA,
   with phiA = cA/f in liquid cells, extended into the gas by neighbour
   averaging so that the interfacial value is well defined. */
event properties (i++)
{
  scalar comp[], known[];
  foreach() {
    if (f[] > 0.02) { comp[] = clamp(cA[]/f[], 0., 1.); known[] = 1.; }
    else { comp[] = 0.; known[] = 0.; }
  }
  for (int it = 0; it < 3; it++) {
    scalar c2[], k2[];
    foreach() {
      c2[] = comp[]; k2[] = known[];
      if (known[] < 1.) {
        double s = 0., n = 0.;
        foreach_neighbor(1)
          if (known[] >= 1.) { s += comp[]; n += 1.; }
        if (n > 0.) { c2[] = s/n; k2[] = 1.; }
      }
    }
    foreach() { comp[] = c2[]; known[] = k2[]; }
  }
  foreach()
    sigmaf[] = SIGB + (SIGA - SIGB)*comp[];
}

event adapt (i++) {
  adapt_wavelet ({f, cA, u.x, u.y}, (double[]){1e-3, 2e-3, 2e-2, 2e-2},
                 MAXLEVEL, 5);
}

event logfile (i += 50) {
  double ke = 0., vol = 0., volA = 0.;
  foreach (reduction(+:ke) reduction(+:vol) reduction(+:volA)) {
    double dv = dv();
    vol += f[]*dv; volA += cA[]*dv;
    ke += 0.5*f[]*rho1*(sq(u.x[]) + sq(u.y[]))*dv;
  }
  fprintf (stderr, "t=%g ms  i=%d  dt=%g  cells=%ld  KE=%g  vol=%g volA=%g\n",
           t, i, dt, grid->tn, ke, vol, volA);
  fflush (stderr);
}

/* uniform-grid binary snapshots for Python rendering:
   region x in [0, XS], y in [0, YS]; fields f and phiA */
event snapshot (t = 0; t <= TEND; t += DTOUT) {
  const int NX = 400, NY = 400;
  const double XS = 6.0, YS = 6.0;
  char name[80];
  sprintf (name, "snap-%05.1f.bin", t);
  FILE * fp = fopen (name, "wb");
  int hdr[2] = {NX, NY};
  fwrite (hdr, sizeof(int), 2, fp);
  float * buf = malloc (sizeof(float)*NX*NY*2);
  for (int j = 0; j < NY; j++)
    for (int i = 0; i < NX; i++) {
      double xx = (i + 0.5)*XS/NX, yy = (j + 0.5)*YS/NY;
      double ff = interpolate (f, xx, yy);
      double ca = interpolate (cA, xx, yy);
      if (ff == nodata) ff = 0.;
      if (ca == nodata) ca = 0.;
      buf[2*(j*NX + i)]     = ff;
      buf[2*(j*NX + i) + 1] = ff > 1e-3 ? clamp(ca/ff, 0., 1.) : 0.;
    }
  fwrite (buf, sizeof(float), NX*NY*2, fp);
  free (buf);
  fclose (fp);
}


/* every separate piece of liquid: volume-equivalent diameter, centroid and top */
event pieces (t += 0.25) {
  scalar m[];
  foreach()
    m[] = f[] > 1e-3;
  int n = tag (m);
  double vol[n], xc[n], yc[n], top[n];
  for (int k = 0; k < n; k++) vol[k] = xc[k] = yc[k] = 0., top[k] = 0.;
  foreach (serial)
    if (m[] > 0) {
      int k = m[] - 1;
      double dv = f[]*dv();
      vol[k] += dv; xc[k] += x*dv; yc[k] += y*dv;
      if (f[] > 0.5 && x > top[k]) top[k] = x;
    }
  double xmax = 0.;
  for (int k = 0; k < n; k++) if (top[k] > xmax) xmax = top[k];
  fprintf (stdout, "t %g pieces %d top %g", t, n, xmax);
  for (int k = 0; k < n; k++) {
    double V = 2.*pi*vol[k];
    if (V < 1e-6) continue;
    double deq = cbrt(6.*V/pi);
    if (deq > 3.*D) continue;               /* the pool itself */
    fprintf (stdout, " | d %.3f x %.3f y %.3f", deq, xc[k]/vol[k], yc[k]/vol[k]);
  }
  fprintf (stdout, "\n");
  fflush (stdout);
}

event end (t = TEND) {
  fprintf (stderr, "done t=%g\n", t);
}
