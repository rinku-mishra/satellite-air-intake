#!/usr/bin/env python3
"""Intake collection efficiency (and satellite drag) from a finished run.

Reads only text files that dsmcFoam writes in postProcessing/:
  intakeMassFlow   integral of momentumMean over the ductCore zone, at every
                   write time of phase 2. momentumMean is a running average
                   that starts at tAverage, so the average over one window
                   [t_(k-1), t_k] follows exactly from two successive values:
                       w_k = (A_k (t_k - t0) - A_(k-1) (t_(k-1) - t0)) / (t_k - t_(k-1))
                   These window values are nearly independent samples and
                   give the statistical error (standard error of the mean).
  satelliteForce   force on the satellite walls from fDMean.
  ductInventory    real molecules in the duct zone every 5 steps (start-up).

Definitions
  mdot   = integral(rho u_x dV over ductCore) / (length of ductCore)
           (in steady state the net mass flow is the same at every
           cross-section of the duct, so the volume integral is mdot times
           the zone length)
  mdot_in = sum over species of m_i * Gamma_i * A_mouth, with Gamma_i the
           exact drifting-Maxwellian flux through the mouth plane (Bird 4.22)
  eta    = mdot / mdot_in        mass collection efficiency
  Both are for the meshed half (z >= 0); the ratio is the same for the whole.

Usage:  python3 post/intake_efficiency.py [CASE_DIR] [--json out.json]
Needs:  Python 3 standard library only.
"""
import argparse
import glob
import json
import math
import os
import re
import sys

K_B = 1.380649e-23
SPECIES = {"O": ("nO", 2.657e-26), "N2": ("nN2", 4.652e-26), "O2": ("nO2", 5.314e-26)}


def read_parameters(case):
    txt = open(os.path.join(case, "system", "caseParameters")).read()
    txt = re.sub(r"//[^\n]*", "", txt)
    return {k: float(v) for k, v in
            re.findall(r"^\s*(\w+)\s+([-+0-9.eE]+)\s*;", txt, flags=re.M)}


def read_dat(case, func, fname):
    """Rows (time, [numbers...]) from all restart folders of a function."""
    rows = {}
    for f in sorted(glob.glob(os.path.join(case, "postProcessing", func, "*", fname))):
        for line in open(f):
            if line.startswith("#") or not line.strip():
                continue
            nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?",
                                                 line.replace("(", " ").replace(")", " "))]
            rows[nums[0]] = nums[1:]
    return sorted(rows.items())


def bird_flux(n, cmp_, s):
    return n * cmp_ * (math.exp(-s * s) + math.sqrt(math.pi) * s * (1 + math.erf(s))) / (2 * math.sqrt(math.pi))


def sentman(s, gamma, tw_over_t):
    """Free-molecular pressure and shear coefficients of a flat plate face
    (diffuse, full accommodation), normalised by 1/2 rho U^2. gamma = cosine
    of the angle between the flow and the inward face normal."""
    gs = gamma * s
    e, f = math.exp(-gs * gs), 1 + math.erf(gs)
    cp = (gs * e / math.sqrt(math.pi) + (gs * gs + 0.5) * f) / (s * s) \
        + 0.5 * math.sqrt(tw_over_t) * (e + math.sqrt(math.pi) * gs * f) / (s * s)
    ct = math.sqrt(max(0.0, 1 - gamma * gamma)) * (e + math.sqrt(math.pi) * gs * f) / (s * math.sqrt(math.pi))
    return cp, ct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", nargs="?", default=".")
    ap.add_argument("--json", default=None)
    ap.add_argument("--skip", type=int, default=0,
                    help="drop this many leading 1 ms windows (if the duct was still filling)")
    a = ap.parse_args()
    P = read_parameters(a.case)
    al = math.radians(P["alphaDeg"])
    h, L = P["ductHalfWidth"], P["ductLength"]
    zone_len = 4.0 * L / 6.0                 # ductCore spans L/6 .. 5L/6
    A_mouth = 2 * h * h                      # meshed half of the mouth

    rho_inf = mdot_in = 0.0
    for sp, (key, m) in SPECIES.items():
        c = math.sqrt(2 * K_B * P["Tinf"] / m)
        mdot_in += m * bird_flux(P[key], c, P["Uorbit"] * math.cos(al) / c) * A_mouth
        rho_inf += m * P[key]

    rows = [(t, v) for t, v in read_dat(a.case, "intakeMassFlow", "volFieldValue.dat")
            if t > P["tAverage"] * (1 + 1e-9)]
    if len(rows) < 3:
        sys.exit("not enough averaged write times in postProcessing/intakeMassFlow")
    t0 = P["tAverage"]
    windows, prev_t, prev_I = [], t0, 0.0
    for t, v in rows:
        I = v[0]                                         # x component
        w = (I * (t - t0) - prev_I * (prev_t - t0)) / (t - prev_t)
        windows.append(w / zone_len / mdot_in)
        prev_t, prev_I = t, I
    t_first = rows[a.skip - 1][0] if a.skip else t0
    windows = windows[a.skip:]
    n = len(windows)
    eta = sum(windows) / n
    sem = math.sqrt(sum((x - eta) ** 2 for x in windows) / (n - 1) / n)
    eta_cum = rows[-1][1][0] / zone_len / mdot_in       # same thing, all windows at once

    print(f"Satellite air intake, {P['Uorbit']:.0f} m/s, alpha = {P['alphaDeg']:g} deg, "
          f"averaged {t_first*1e3:g}-{rows[-1][0]*1e3:g} ms ({n} windows)")
    print(f"  mass flow into the mouth (full)  {2*mdot_in*1e9:9.4f} ug/s")
    print(f"  mass flow to the collector       {2*eta*mdot_in*1e9:9.4f} ug/s")
    print(f"  collection efficiency eta        {eta:9.4f} +- {sem:.4f}  (1 standard error)")
    print("  per window: " + " ".join(f"{x:.3f}" for x in windows))

    res = dict(alpha_deg=P["alphaDeg"], U=P["Uorbit"], rho_inf=rho_inf,
               mdot_mouth_full=2 * mdot_in, eta=eta, eta_sem=sem, eta_windows=windows,
               eta_cumulative=eta_cum, t_average=[t_first, rows[-1][0]])

    # ---- drag on the satellite walls (both halves) -------------------------
    frows = [(t, v) for t, v in read_dat(a.case, "satelliteForce", "force.dat")
             if t > t0 * (1 + 1e-9)]
    if frows:
        # one row per time step: average the instantaneous force
        Fx = 2 * sum(v[0] for _, v in frows) / len(frows)
        nb = max(1, len(windows))
        chunk = len(frows) // nb
        fw = [2 * sum(v[0] for _, v in frows[i*chunk:(i+1)*chunk]) / chunk for i in range(nb)] if chunk else [Fx]
        Fsem = (sum((f - Fx) ** 2 for f in fw) / max(1, len(fw) - 1) / len(fw)) ** 0.5
        B, Lb = P["bodyHalfWidth"], P["bodyLength"]
        A_front = (2 * B) ** 2
        q = 0.5 * rho_inf * P["Uorbit"] ** 2
        # panel theory, exact for the convex outside of the box (alpha = 0):
        # front face minus mouth + four side faces; duct interior separately
        Fp = 0.0
        for sp, (key, m) in SPECIES.items():
            c = math.sqrt(2 * K_B * P["Tinf"] / m)
            s = P["Uorbit"] / c
            qi = 0.5 * m * P[key] * P["Uorbit"] ** 2
            cp1, _ = sentman(s, 1.0, P["Twall"] / P["Tinf"])
            _, ct0 = sentman(s, 0.0, P["Twall"] / P["Tinf"])
            cpr, _ = sentman(s, -1.0, P["Twall"] / P["Tinf"])
            Fp += qi * (cp1 * (A_front - (2 * h) ** 2) + ct0 * 4 * 2 * B * Lb - cpr * A_front)
        print(f"  drag on satellite walls          {Fx*1e3:9.3f} +- {Fsem*1e3:.3f} mN   (Cd = {Fx/(q*A_front):.3f} "
              f"on the {2*B:g} m x {2*B:g} m front)")
        wall = re.search(r"^\s*wallModel\s+(\w+)\s*;",
                         open(os.path.join(a.case, "system", "caseParameters")).read(), re.M)
        if (wall is None or wall.group(1) == "MaxwellianThermal") and P["alphaDeg"] == 0:
            print(f"  panel theory, outside walls only {Fp*1e3:9.3f} mN   (duct interior: see tpmc_reference.py)")
        else:
            print("  (panel-theory check skipped: it is for diffuse walls at alpha = 0)")
            Fp = float("nan")
        res.update(drag_N=Fx, drag_sem_N=Fsem, Cd=Fx / (q * A_front), panel_outside_N=Fp, q_inf=q, A_front=A_front)

    # ---- start-up: molecules in the duct -----------------------------------
    inv = read_dat(a.case, "ductInventory", "volFieldValue.dat")
    if inv:
        V_zone = zone_len * A_mouth
        n_inf = sum(P[k] for k, _ in SPECIES.values())
        res["duct_inventory"] = [[t, v[0] / (V_zone * n_inf)] for t, v in inv[::10]]
        late = [v[0] for t, v in inv if t > t_first]
        if late:
            res["duct_density"] = sum(late) / len(late) / (V_zone * n_inf)
            print(f"  mean gas density in the duct      {res['duct_density']:9.2f} x ambient")

    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
