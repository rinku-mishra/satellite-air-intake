# Satellite air intake at 200 km (dsmcFoam)

Satellites in very low Earth orbit could use the thin air they fly through as
propellant for an electric thruster. This OpenFOAM `dsmcFoam` case asks how
much of the air entering an intake actually reaches the thruster, and whether
rough (diffuse) or shiny (specular) intake walls are better.

![start-up](docs/media/intake_poster.jpg)

## Setup

- 200 km orbit at 7.8 km/s, NRLMSIS 2.1 atmosphere (O, N₂, O₂)
- 0.6 × 0.6 × 1.2 m satellite with a 0.2 × 0.2 × 0.6 m square intake duct
- The far end of the duct absorbs every molecule that reaches it (it stands in for the thruster)
- Wall model set in `system/caseParameters`: diffuse, specular or mixed

## Results

![rough vs shiny walls](docs/figures/wall_tradeoff.png)

| walls | angle | collection efficiency (dsmcFoam) | test-particle model |
|---|---|---|---|
| rough | 0° | 0.827 ± 0.003 | 0.827 |
| rough | 10° | 0.684 ± 0.004 | 0.678 |
| 50 % rough | 10° | 0.830 ± 0.003 | 0.829 |
| shiny | 10° | 1.001 ± 0.003 | 1.000 |

- If the thruster takes everything, shiny walls win: every molecule gets through, at any angle.
- If the thruster sends gas back, rough walls win: they hold the returning gas in the duct.
  At a thruster capture of 30 %, rough walls deliver 49 % and shiny walls 30 %.
- Rough walls pack the duct to 12.5 × ambient density; shiny walls leave it at ambient.

The back-flow curves come from a test-particle model (`post/tpmc_reference.py`),
checked against dsmcFoam at the four points above. More detail is in
[`docs/project_brief.md`](docs/project_brief.md). Movie: `docs/media/intake_walls.mp4`.

## Running it

Needs OpenFOAM v2606 (openfoam.com). The Python scripts need numpy and
matplotlib.

```bash
./Allrun -np 6 -no-movie                         # mesh, run, efficiency (~25 min on 6 cores)
./make_run.sh specular_a10 SpecularReflection 10 # a variant in runs/
python3 post/plot_fields.py                      # figures
python3 post/wall_tradeoff.py --compute          # rough vs shiny sweep
./Allclean
```

## Limits

- One duct, no funnel or honeycomb.
- No real thruster: back-flow is modelled only in the test-particle code.
- How specular real surfaces stay in atomic oxygen is uncertain.

## References

- Bird, G. A. (1994). *Molecular Gas Dynamics and the Direct Simulation of Gas Flows.* Oxford.
- Romano, F. et al. (2021). Intake design for an atmosphere-breathing electric propulsion system. *Acta Astronautica* 187, 225.
- Clausing, P. (1932). *Ann. Physik* 12, 961.

## License

MIT, see [LICENSE](LICENSE).
