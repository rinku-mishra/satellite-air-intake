# Reference run notes (2026-10-07)

* OpenFOAM v2606 (Debian package 2606.0~rc2), dsmcFoam, 2 MPI ranks on a
  cloud machine. Phase 1 (0-4 ms, movie snapshots) and phase 2 (4-24 ms).
* The first attempt at phase 2 stopped at 7 ms: the `dsmcFields` function
  object divides by the averaged number density and hits a floating-point
  exception in the empty cells of the wake. It was removed from controlDict;
  `post/plot_fields.py` computes mean velocity and temperature itself and
  skips empty cells. Phase 2 was rerun from the 4 ms snapshots with
  averaging moved from 6 ms to 10 ms, after the duct inventory showed it was
  still filling at 6 ms.
* Drag: this run still had the forces function object on `fDMean`, written
  only at write times. Its value jumped from step to step (the log prints it
  every step), as if it saw single-step samples. The mean of the per-step
  values printed in `log.dsmcFoam.average` over 10-24 ms is 6.364 mN, which
  matches free-molecular theory (6.359 mN). `postProcessing/satelliteForce/
  0.004/force.dat` was rebuilt from those log lines. The shipped controlDict
  now applies the forces function object to the per-step `fD` every step,
  and `post/intake_efficiency.py` averages it; a short smoke test confirmed
  that pipeline.

# Reference run replaced (2026-12-10)

* Rerun of the same case: OpenFOAM v2606 (macOS app), 6 MPI ranks on an
  Apple M1, `./Allrun -np 6 -no-movie`, 24 min wall time. eta =
  0.8273 +- 0.0030, drag 6.363 +- 0.004 mN, duct density 12.49 x ambient.
  The October run gave 0.8211 +- 0.0033 (difference 1.4 combined standard
  errors). efficiency.txt/json, fields.json and the four field figures now come
  from this run. The movie and poster in docs/media stay from the October run
  (this one wrote no particle snapshots).
* The forces function object on the per-step fD worked as intended: the
  drag comes straight from postProcessing/satelliteForce.
