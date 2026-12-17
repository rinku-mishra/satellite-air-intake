# Satellite air intake at 200 km (dsmcFoam)

How much of the oncoming atmosphere does a satellite's air intake actually
deliver to its far end? Satellites in very low Earth orbit could use the thin
air they fly through as propellant for an electric thruster
(atmosphere-breathing electric propulsion). The first number any such design
needs is the intake's **collection efficiency**: the fraction of the mass
flowing into the intake mouth that reaches the thruster entrance.

This is a standard OpenFOAM case for `dsmcFoam` (Direct Simulation Monte
Carlo). It needs nothing but OpenFOAM to run; the optional post-processing
scripts need Python 3 with numpy and matplotlib.

![start-up](docs/media/intake_poster.jpg)

## The problem

| | |
|---|---|
| Orbit | 200 km, circular, 7788 m/s |
| Atmosphere | NRLMSIS 2.1 (0°N 0°E, 2019-06-21 12 UT, F10.7 = 150, Ap = 15): T = 988 K; O 3.55e15, N2 2.92e15, O2 1.24e14 m⁻³ (99 % of the mass) |
| Satellite | box 0.6 m × 0.6 m × 1.2 m, surfaces at 300 K |
| Intake | one square duct 0.2 m × 0.2 m, 0.6 m long (length/width 3), cut into the front face |
| Collector | the far end of the duct; every molecule that reaches it is counted and removed (stands for the thruster entrance) |
| Walls | diffuse re-emission, full thermal accommodation (`MaxwellianThermal`); `wallModel` in `system/caseParameters` switches to `SpecularReflection` or `MixedDiffuseSpecular` |
| Collisions | variable hard sphere + Larsen-Borgnakke (they hardly matter: the mean free path is about 200 m) |
| Symmetry | only z ≥ 0 is meshed; z = 0 is a `symmetryPlane` (molecules reflect specularly) |

Result: `eta = mdot(collector) / mdot(into mouth)`, with the drag on the
satellite and the flow field as by-products.

## Case layout

```
satellite-air-intake/
├── Allrun                  mesh → initialise → run (2 phases) → post
├── Allclean
├── make_run.sh             copy the case to runs/NAME with a wall model and angle
├── 0.orig/                 boundaryT, boundaryU (boundary models) + sampled fields
├── constant/
│   └── dsmcProperties      species, wall model, collision model, inflow model
├── system/
│   ├── caseParameters      ALL physical and numerical inputs (edit only this)
│   ├── blockMeshDict       one block, the whole box
│   ├── topoSetDict         cells of the gas = box − (body − duct)
│   ├── topoSetDict.collector  duct end faces + measuring zone ductCore
│   ├── createPatchDict     duct end → patch "collector"
│   ├── dsmcInitialiseDict  box filled with the free stream at t = 0
│   ├── controlDict         phases, averaging, efficiency / drag monitors
│   ├── runPhase            one line, set by Allrun ("phase movie;" / "phase average;")
│   └── fvSchemes, fvSolution, decomposeParDict
├── post/
│   ├── intake_efficiency.py   eta ± error, drag, panel-theory check (stdlib only)
│   ├── tpmc_reference.py      independent test-particle Monte Carlo (numpy);
│   │                          diffuse / specular / mixed walls, partial capture
│   ├── wall_tradeoff.py       rough vs shiny walls: sweeps and figure
│   ├── fate_movie.py          square movie, molecules coloured by fate
│   ├── plot_fields.py         slices, centreline, start-up curve (matplotlib)
│   └── render_animation.py    the movie (numpy, pillow, ffmpeg)
└── docs/                   results, figures and media from the reference run
```

## Running it

Requires **OpenFOAM v2606 (openfoam.com)**; the case uses `#eval`, `#ifeq`
and `<system>/` include syntax and the v2606 `dsmcFoam`. It should also run on
v2312 and later with no changes, but only v2606 was tested.

```bash
source /path/to/openfoam2606/etc/bashrc     # or: openfoam2606 shell
./Allrun -np 8          # mesh, both phases, efficiency; -np 1 runs serial
./Allrun -np 8 -no-movie   # skip the particle snapshots (saves ~4 GB)
python3 post/plot_fields.py           # figures in post/figures/
python3 post/render_animation.py      # post/intake_startup.mp4
python3 post/tpmc_reference.py --alpha 0 5 10 20   # independent reference
python3 post/tpmc_reference.py --sigma 0 --capture 0.3   # mirror walls, leaky thruster
python3 post/wall_tradeoff.py --compute   # rough vs shiny sweeps, ~4 min
python3 post/fate_movie.py                # docs/media/intake_walls.mp4
./make_run.sh specular_a10 SpecularReflection 10   # a variant in runs/
./Allclean
```

The mesh has 256 512 cells and the run holds about 220 000 to 260 000
simulated molecules (half model). The reference run took 24 min of wall time
on 6 cores of an Apple M1 for 12 000 steps of 2 µs (`-np 6 -no-movie`). Phase 1 writes every molecule every 40 µs, about 5 GB in
`processor*/`. Do not run it inside an
iCloud or Dropbox folder: copy the case to a local disk first.

### What Allrun does

1. `blockMesh` – one uniform block, 2.5 cm cells, covering the box
   x ∈ [−0.6, 2.0], y ∈ [−0.9, 0.9], z ∈ [0, 0.9] m.
2. `topoSet` + `subsetMesh gas -patch satellite` – removes the cells inside
   the satellite (but not the duct). Every newly exposed face becomes the wall
   patch `satellite`, so the body is exactly aligned with cell faces.
3. `topoSet -dict system/topoSetDict.collector` + `createPatch` – moves the
   duct's end wall into the patch `collector` (type `patch`, absorbing) and
   creates the cell zone `ductCore` used for the measurement.
4. `dsmcInitialise` – fills the box with the free stream (impulsive start).
5. `dsmcFoam`, phase **movie** (0–4 ms): writes all molecules every 40 µs.
6. `dsmcFoam`, phase **average** (4–24 ms): the duct takes about 8 ms to
   fill, so averaging starts at 10 ms, in 1 ms windows. The function `intakeMassFlow` integrates the averaged mass flux
   over `ductCore` at every window.
7. `reconstructPar -latestTime`, `postProcess -func writeCellCentres`,
   `post/intake_efficiency.py`.

### Things that are easy to get wrong (and how this case handles them)

* **The collector must not inject gas.** `FreeStream` injects ambient gas
  through *every* boundary of type `patch`. The collector's `boundaryU` is
  set to (1e9 0 0), pointing out of the domain, which makes Bird's inflow
  flux exactly zero in floating point.
* **Collected = reached the collector**, not "entered and stayed". Molecules
  that re-emerge from the mouth are lost, as in a real intake.
* **Single-step DSMC fields are noise.** Only the `*Mean` fields from
  `fieldAverage` are used, and only after the duct has filled (the start-up
  curve in `postProcessing/ductInventory` shows when).
* **The domain can stop 0.6 m upstream.** Without collisions a molecule that
  leaves through the open boundary would never come back, so truncating the
  domain loses nothing; with a 200 m mean free path, collisions are rare.

## Results (reference run, α = 0)

Reference run: 10 December 2026, OpenFOAM v2606, 6 MPI ranks. An earlier run
of the same case on 2 cloud cores (October 2026, `docs/results/NOTE.md`) gave
η = 0.821 ± 0.003, which agrees within 1.4 combined standard errors. The
start-up movie and poster are from that earlier run, the only one that wrote
particle snapshots.

| | dsmcFoam | independent check |
|---|---|---|
| collection efficiency η | **0.827 ± 0.003** (14 windows of 1 ms, 10–24 ms) | 0.827 ± 0.0002 (test-particle MC) |
| mass flow into the mouth / to the collector | 73.7 / 61.0 µg/s | |
| η per species (TPMC) | | O 0.798, N₂ 0.844, O₂ 0.854 |
| drag on the satellite walls | 6.363 ± 0.004 mN (C_D 2.46 on 0.36 m²) | 6.359 mN (Sentman outer walls 6.164 + TPMC duct walls 0.195) |
| gas density in the duct | 12.5 × ambient | |

η against angle of attack (TPMC, same duct): 0° 0.826, 5° 0.780, 10° 0.678,
15° 0.566, 20° 0.467, 30° 0.344.

The duct takes about 8 ms to fill (`docs/figures/startup.png`), which is why
averaging starts at 10 ms. Figures are in `docs/figures/`, numbers in
`docs/results/`, the movie in `docs/media/`. The interactive explainer is
`docs/explainer.html` (open it next to `docs/media/`; rebuild with `python3 docs/build_explainer.py`).

## Rough or shiny walls?

`post/wall_tradeoff.py`, figure `docs/figures/wall_tradeoff.png`, numbers in
`docs/results/wall_tradeoff.json`, movie `docs/media/intake_walls.mp4`.

**With a perfect collector, mirror walls win trivially.** The duct walls are
parallel to the axis, so a specular bounce never changes a molecule's axial
velocity. Every molecule that enters reaches the end: η = 1 at any angle of
attack. A 50 % diffuse wall gives 0.91 at 0° and 0.83 at 10°. Diffuse walls
give 0.83 and 0.68.

**Once the thruster sends gas back, rough walls win.** Let the thruster take
a molecule that reaches it with probability p, and re-emit the rest as
thermal gas at the wall temperature. Each re-emission forgets the past, so

    eta = tau_f p / (p + (1 - p) tau_b)

Here τ_f is the p = 1 efficiency and τ_b the chance that gas leaving the
thruster end escapes through the mouth. τ_b is the duct's Clausing factor:
0.295 for diffuse walls, 0.473 at 50 % diffuse, 1 for mirrors. The
test-particle points fall on this line. A mirror duct gives η = p. A diffuse
duct holds the returning gas back and wins for p < 0.75 aligned and p < 0.55
at 10°. At p = 0.3 the values are 0.49 for rough walls and 0.30 for shiny
ones.

This is the collection-versus-compression trade-off of ABEP intakes: the
intake has to admit the beam *and* resist back-flow. Whether real surfaces
can be made specular in atomic oxygen is open. Most VLEO analyses assume
nearly diffuse walls, and materials that reflect specularly are a research
goal (e.g. the ROAR facility of the DISCOVERER project).

The back-flow curves come from the test-particle model only: dsmcFoam's
collector absorbs everything, so DSMC checks the p = 1 values. It does so at
four points, all within 1.7 standard errors, using all three of dsmcFoam's
wall models. DSMC also shows the other side of the trade-off directly. The
mean gas density in the duct is 12.5× ambient with rough walls (10.3× at
50 % diffuse, 10°) but 1.0× with mirror walls: a mirror duct delivers more
gas but does not compress it.

DSMC check points (dsmcFoam, same case, `runs/`, 6 ranks, 10 to 25 min each):

| run | walls | α | dsmcFoam η | test particles |
|---|---|---|---|---|
| diffuse_a00 | diffuse | 0° | 0.827 ± 0.003 | 0.827 |
| diffuse_a10 | diffuse | 10° | 0.684 ± 0.004 | 0.678 |
| mixed50_a10 | 50 % diffuse | 10° | 0.830 ± 0.003 | 0.829 |
| specular_a10 | specular | 10° | 1.001 ± 0.003 | 1.000 |

## Checks

* `post/tpmc_reference.py` is an independent free-molecular test-particle
  Monte Carlo of the same duct, written without OpenFOAM. Its sampling and
  wall model reproduce Clausing's exact tube transmission (L/R = 1, 2, 4:
  0.672, 0.515, 0.356 vs 0.67198, 0.51423, 0.35657).
* `post/intake_efficiency.py` compares the DSMC drag of the outer walls with
  free-molecular flat-plate (Sentman) theory, which is exact for the convex
  outside of a box at zero angle of attack; the TPMC gives the duct-wall part.
  The two agree to 0.1 %.

## What this case does not claim

* One duct. Real intakes are honeycombs of many small ducts, often behind a
  converging funnel; their efficiency is this kind of channel value times the
  open-area fraction.
* Fully diffuse walls in the reference run. Specular walls raise the
  collection efficiency with a perfect collector, but they also let returned
  gas escape (see above). How specular real surfaces are in atomic oxygen is
  uncertain.
* No thruster: back-flow is modelled only as a capture probability in the
  test-particle code, with no chamber, no ionisation and no reactions
  (dsmcFoam has none).

## References

* Bird, G. A. (1994). *Molecular Gas Dynamics and the Direct Simulation of Gas Flows.* Oxford.
* Clausing, P. (1932). Ann. Physik 12, 961.
* Sentman, L. H. (1961). *Free molecule flow theory and its application to the determination of aerodynamic forces.* Lockheed LMSC-448514.
* Romano, F. et al. (2021). Intake design for an atmosphere-breathing electric propulsion system (ABEP). Acta Astronautica 187, 225.
* Emmert, J. T. et al. (2022). NRLMSIS 2.1. Geophys. Res. Lett. 49.
* OpenFOAM v2606, `tutorials/discreteMethods/dsmcFoam`.
