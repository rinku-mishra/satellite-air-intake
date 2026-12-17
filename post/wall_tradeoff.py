#!/usr/bin/env python3
"""Shiny (specular) or rough (diffuse) intake walls? Test-particle sweeps.

Uses the test-particle Monte Carlo of post/tpmc_reference.py on the same duct
as the dsmcFoam case and asks two questions:

  A. Pointing: collection efficiency eta against angle of attack, for
     diffuse (sigma = 1), mixed (sigma = 0.5) and specular (sigma = 0) walls,
     with a perfectly absorbing collector (the dsmcFoam case).
  B. Back-flow: eta against the probability p that the thruster takes a
     molecule that reaches it (the rest is re-emitted as thermal gas at the
     wall temperature), at 0 and 10 degrees.

For B there is an exact balance for this model (each re-emission forgets the
past):  eta = tau_f p / (p + (1 - p) tau_b),  with tau_f the p = 1 efficiency
and tau_b the probability that wall-temperature gas leaving the collector
escapes through the mouth (Clausing factor of the duct for that wall model).
The script computes tau_b separately and draws the balance as lines over the
test-particle points: a check of both.

dsmcFoam points are read from runs/*/efficiency.json (written by
post/intake_efficiency.py --json), with the wall model from each run's
system/caseParameters.

Usage:  python3 post/wall_tradeoff.py [--compute] [--n 100000]
        (--compute reruns the sweeps, a few minutes on one core; without it
        the figure is redrawn from docs/results/wall_tradeoff.json)
Needs:  numpy, matplotlib
"""
import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import tpmc_reference as T  # noqa: E402

RESULT = os.path.join(CASE, "docs", "results", "wall_tradeoff.json")
FIGURE = os.path.join(CASE, "docs", "figures", "wall_tradeoff.png")
SIGMAS = [1.0, 0.5, 0.0]
NAMES = {1.0: "diffuse (rough)", 0.5: "50 % diffuse", 0.0: "specular (shiny)"}
COLORS = {1.0: "#257de0", 0.5: "#f47230", 0.0: "#00b894"}   # categorical slots 1-3
STYLES = {1.0: ("-", "o"), 0.5: ("--", "s"), 0.0: (":", "^")}
ALPHAS = [0, 2.5, 5, 7.5, 10, 12.5, 15, 20, 25, 30]
CAPTURES = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 1.0]


def eta(P, rng, n, batches, alpha_deg, sigma, capture):
    """Mass collection efficiency, all species, mass-flux weighted."""
    al = math.radians(alpha_deg)
    h, L = P["ductHalfWidth"], P["ductLength"]
    num = den = var = 0.0
    for nkey, m in T.SPECIES.values():
        ca = math.sqrt(2 * T.K_B * P["Tinf"] / m)
        cw = math.sqrt(2 * T.K_B * P["Twall"] / m)
        w = m * T.bird_flux(P[nkey], ca, P["Uorbit"] * math.cos(al) / ca)
        W = np.array([T.transmission(rng, n, P["Uorbit"], al, ca, cw, h, L, sigma, capture)[0]
                      for _ in range(batches)])
        num += w * W.mean()
        den += w
        var += (w * W.std(ddof=1) / math.sqrt(batches)) ** 2
    return num / den, math.sqrt(var) / den


def clausing(P, rng, n, batches, sigma):
    """tau_b: wall-temperature gas emitted from the collector plane that
    leaves through the mouth. By symmetry the same as gas from a still
    reservoir at the mouth reaching the far end. Mass does not matter."""
    m = T.SPECIES["O"][1]
    cw = math.sqrt(2 * T.K_B * P["Twall"] / m)
    W = [T.transmission(rng, n, 0.0, 0.0, cw, cw, P["ductHalfWidth"], P["ductLength"], sigma)[0]
         for _ in range(batches)]
    return float(np.mean(W)), float(np.std(W, ddof=1) / math.sqrt(batches))


def compute(n, batches, seed):
    P = T.read_parameters(CASE)
    rng = np.random.default_rng(seed)
    out = dict(n=n, batches=batches, seed=seed, alphas=ALPHAS, captures=CAPTURES,
               pointing={}, backflow={}, tau_b={})
    for s in SIGMAS:
        key = f"{s:g}"
        out["tau_b"][key] = clausing(P, rng, 4 * n, batches, s)
        out["pointing"][key] = [eta(P, rng, n, batches, a, s, 1.0) for a in ALPHAS]
        out["backflow"][key] = {f"{a:g}": [eta(P, rng, n, batches, a, s, p) for p in CAPTURES]
                                for a in (0, 10)}
        print(f"sigma {s:g}: tau_b {out['tau_b'][key][0]:.4f}  eta(alpha) "
              + " ".join(f"{e:.3f}" for e, _ in out["pointing"][key]), flush=True)
    os.makedirs(os.path.dirname(RESULT), exist_ok=True)
    json.dump(out, open(RESULT, "w"), indent=1)
    return out


def dsmc_points():
    """(sigma, alpha, eta, sem) for every finished run in runs/."""
    pts = []
    for f in sorted(glob.glob(os.path.join(CASE, "runs", "*", "efficiency.json"))):
        run = os.path.dirname(f)
        txt = open(os.path.join(run, "system", "caseParameters")).read()
        wall = re.search(r"^wallModel\s+(\w+);", txt, re.M).group(1)
        fd = float(re.search(r"^diffuseFraction\s+([-+0-9.eE]+);", txt, re.M).group(1))
        sigma = {"MaxwellianThermal": 1.0, "SpecularReflection": 0.0}.get(wall, fd)
        r = json.load(open(f))
        pts.append((sigma, r["alpha_deg"], r["eta"], r["eta_sem"], os.path.basename(run)))
    return pts


def crossover(tf, tb):
    """Capture probability below which a diffuse duct (tf, tb) beats a
    specular one (eta = p): solve tf p / (p + (1 - p) tb) = p."""
    return (tf - tb) / (1 - tb)


def plot(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#888",
                         "axes.labelcolor": "#222", "xtick.color": "#555",
                         "ytick.color": "#555"})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.9), constrained_layout=True)
    pts = dsmc_points()

    # ---- A: pointing --------------------------------------------------------
    for s in SIGMAS:
        k = f"{s:g}"
        e = np.array(R["pointing"][k])
        ls, mk = STYLES[s]
        a1.plot(R["alphas"], e[:, 0], ls, color=COLORS[s], lw=2, marker=mk, ms=5,
                label=NAMES[s] + " walls")
        above = s == 0.0
        a1.annotate(NAMES[s], (R["alphas"][-1], e[-1, 0]), xytext=(0, 9 if above else -10),
                    textcoords="offset points", ha="right", va="bottom" if above else "top",
                    fontsize=9.5, color="#222")
    lab = True
    for s, al, et, se, _ in pts:
        a1.errorbar(al, et, yerr=2 * se, fmt="D", ms=9, mfc="white", mec="#111",
                    mew=1.6, ecolor="#111", zorder=5,
                    label="dsmcFoam (± 2 s.e.)" if lab else None)
        lab = False
    a1.set_xlabel("angle of attack  [deg]")
    a1.set_ylabel("collection efficiency  η")
    a1.set_xlim(-1, 31)
    a1.set_ylim(0, 1.05)
    a1.grid(alpha=0.25)
    a1.set_title("A.  Collector takes everything (p = 1)", loc="left", fontsize=11)
    a1.legend(loc="lower left", frameon=False, fontsize=9)

    # ---- B: back-flow -------------------------------------------------------
    pp = np.linspace(0.02, 1, 200)
    for s in SIGMAS:
        k = f"{s:g}"
        tb = R["tau_b"][k][0]
        ls, mk = STYLES[s]
        for a, alpha_ls_alpha in (("0", 1.0), ("10", 0.45)):
            e = np.array(R["backflow"][k][a])
            tf = e[-1, 0]
            a2.plot(pp, tf * pp / (pp + (1 - pp) * tb), ls, color=COLORS[s], lw=2,
                    alpha=alpha_ls_alpha)
            a2.plot(R["captures"], e[:, 0], mk, color=COLORS[s], ms=5, alpha=alpha_ls_alpha,
                    mec="white", mew=0.8)
    a2.plot([], [], "k-", lw=2, label="0°")
    a2.plot([], [], "k-", lw=2, alpha=0.45, label="10°")
    a2.plot([], [], "o", color="#777", label="test particles")
    a2.plot([], [], "-", color="#777", label="balance  τ_f p / (p + (1−p) τ_b)")
    tf0 = np.array(R["backflow"]["1"]["0"])[-1, 0]
    tb1 = R["tau_b"]["1"][0]
    pc = crossover(tf0, tb1)
    pc10 = crossover(np.array(R["backflow"]["1"]["10"])[-1, 0], tb1)
    a2.axvline(pc, color="#999", lw=1, ls="-", zorder=0)
    a2.axvline(pc10, color="#bbb", lw=1, ls="-", zorder=0)
    a2.annotate(f"rough beats shiny below\np ≈ {pc10:.2f} (10°), {pc:.2f} (0°)", (pc10, 0.04),
                xytext=(-6, 0), textcoords="offset points", ha="right", fontsize=9, color="#333")
    a2.text(0.025, 0.66, "shiny: η = p at any angle\n(0° and 10° coincide)",
            transform=a2.transAxes, ha="left", va="top", fontsize=9, color="#333")
    a2.text(0.025, 0.735, "wall colours as in A", transform=a2.transAxes, ha="left", va="top",
            fontsize=9, color="#555")
    a2.set_xlabel("probability p that the thruster takes a molecule that reaches it")
    a2.set_ylabel("collection efficiency  η")
    a2.set_xlim(0, 1.02)
    a2.set_ylim(0, 1.05)
    a2.grid(alpha=0.25)
    a2.set_title("B.  Thruster sends some gas back (p < 1)", loc="left", fontsize=11)
    a2.legend(loc="upper left", frameon=False, fontsize=9)

    fig.suptitle("Intake collection efficiency for rough and shiny walls: "
                 "one 0.2 m square duct, L/W = 3, 200 km", fontsize=12, x=0.01, ha="left")
    fig.text(0.01, -0.035,
             "Free-molecular test-particle model of the dsmcFoam case (no collisions; "
             "walls at 300 K). A straight specular duct passes every molecule that enters, "
             "at any angle: its axial velocity never changes.\n"
             "Not a full intake: Romano et al. (2021) report η_c < 0.46 (diffuse) and "
             "< 0.94 (specular) for complete designs with a thruster, different geometry.",
             fontsize=8.5, color="#444", ha="left", va="top")
    os.makedirs(os.path.dirname(FIGURE), exist_ok=True)
    fig.savefig(FIGURE, dpi=200, bbox_inches="tight")
    print("wrote", FIGURE)
    for s, al, et, se, name in pts:
        k = f"{s:g}"
        if f"{al:g}" in [f"{a:g}" for a in R["alphas"]]:
            i = [f"{a:g}" for a in R["alphas"]].index(f"{al:g}")
            ref = R["pointing"][k][i][0]
            print(f"  {name:16s} sigma {s:g} alpha {al:g}: dsmcFoam {et:.4f} ± {se:.4f}  "
                  f"TPMC {ref:.4f}  diff {(et-ref)/se:+.1f} s.e.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    R = compute(a.n, a.batches, a.seed) if a.compute or not os.path.exists(RESULT) \
        else json.load(open(RESULT))
    tb = {k: v[0] for k, v in R["tau_b"].items()}
    tf0 = {k: R["pointing"][k][0][0] for k in R["pointing"]}
    print("tau_b " + "  ".join(f"sigma {k}: {v:.4f}" for k, v in tb.items()))
    print(f"diffuse beats specular for p < {crossover(tf0['1'], tb['1']):.3f} at 0 deg, "
          f"p < {crossover(np.array(R['backflow']['1']['10'])[-1, 0], tb['1']):.3f} at 10 deg")
    plot(R)
    return 0


if __name__ == "__main__":
    sys.exit(main())
