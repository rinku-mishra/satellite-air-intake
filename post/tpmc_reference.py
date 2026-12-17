#!/usr/bin/env python3
"""Independent check of the intake result: test-particle Monte Carlo (TPMC).

Written without OpenFOAM. In free-molecular flow (no collisions) the fate of
each molecule entering the intake depends only on the duct walls, so it can be
followed on its own:

  1. Draw a molecule from the flux of a drifting Maxwellian gas through the
     mouth plane (species mass, ambient T, orbital velocity, angle of attack).
  2. Fly it in a straight line to the next wall of the square duct.
  3. At a wall, with probability sigma re-emit it diffusely: cosine-law
     direction, Maxwellian speed at the wall temperature (full accommodation,
     same as MaxwellianThermal); otherwise reflect it like a mirror (flip the
     normal velocity, same as SpecularReflection). sigma = 1 is the dsmcFoam
     reference case, sigma = 0 a perfectly specular wall, anything between is
     Maxwell's model (MixedDiffuseSpecular, diffuseFraction = sigma).
  4. At the far end, with probability p the molecule is collected (the
     thruster takes it). Otherwise it is re-emitted diffusely back into the
     duct at the wall temperature (gas the thruster did not swallow and that
     has thermalised in its chamber). p = 1 is the dsmcFoam case: a perfect
     sink. A molecule that crosses the mouth outward is lost (once outside,
     moving away from the flush front face, it cannot return).

Note: the duct walls are parallel to the axis, so a mirror reflection never
changes the axial velocity. With sigma = 0 and p = 1 every molecule that
enters reaches the end: eta = 1 at any angle of attack. The price of mirror
walls shows up only when p < 1: gas sent back by the thruster also streams
straight out of the mouth, while a diffuse duct holds it back (Clausing).

The mass collection efficiency is  eta = sum_i m_i G_i W_i / sum_i m_i G_i,
with G_i the inflow number flux and W_i the transmitted fraction of species i.
Gas outside the duct never matters: molecules re-emitted from the front face
start in its plane and move away from it.

Usage:  python3 post/tpmc_reference.py [CASE_DIR] [--n 400000] [--alpha 0 5 10]
                [--sigma 1.0] [--capture 1.0]
Needs:  numpy
"""
import argparse
import math
import os
import re
import sys

import numpy as np

K_B = 1.380649e-23
SPECIES = {"O": ("nO", 2.657e-26), "N2": ("nN2", 4.652e-26), "O2": ("nO2", 5.314e-26)}


def read_parameters(case):
    """Plain 'name value;' entries of system/caseParameters."""
    txt = open(os.path.join(case, "system", "caseParameters")).read()
    txt = re.sub(r"//[^\n]*", "", txt)
    out = {}
    for k, v in re.findall(r"^\s*(\w+)\s+([-+0-9.eE]+)\s*;", txt, flags=re.M):
        out[k] = float(v)
    return out


def bird_flux(n, cmp_, s):
    """Number flux of a drifting Maxwellian through a plane (Bird eq. 4.22)."""
    return n * cmp_ * (math.exp(-s * s) + math.sqrt(math.pi) * s * (1 + math.erf(s))) / (2 * math.sqrt(math.pi))


def sample_inflow(rng, n, U, alpha, cmp_):
    """Velocities of molecules crossing x = 0 in +x, flux weighted."""
    ux0, uy0 = U * math.cos(alpha), U * math.sin(alpha)
    sig = cmp_ / math.sqrt(2.0)
    umax = max(ux0, 0.0) + 6.0 * cmp_
    out = np.empty(0)
    while out.size < n:
        u = rng.normal(ux0, sig, 2 * n)
        u = u[(u > 0) & (rng.random(u.size) < u / umax)]
        out = np.concatenate([out, u])
    vx = out[:n]
    vy = rng.normal(uy0, sig, n)
    vz = rng.normal(0.0, sig, n)
    return np.stack([vx, vy, vz], axis=1)


def diffuse_velocity(rng, m, cmp_wall, axis, sign):
    """m velocities re-emitted diffusely from a wall whose normal (into the
    gas) is sign * e_axis: cosine-law flux, Maxwellian at the wall."""
    v = rng.normal(0.0, cmp_wall / math.sqrt(2), (m, 3))
    v[np.arange(m), axis] = sign * cmp_wall * np.sqrt(-np.log(1.0 - rng.random(m)))
    return v


def transmission(rng, n, U, alpha, cmp_amb, cmp_wall, h, L, sigma=1.0, capture=1.0,
                 max_hits=1000000):
    """Fraction of n inflowing molecules that are collected at x = L, and the
    mean axial velocity each inflowing molecule gives up to the duct side
    walls (sum over its wall hits of v_x before minus v_x after), for the
    duct-wall drag. sigma: diffuse fraction of the side walls; capture:
    probability that a molecule reaching x = L is collected."""
    v = sample_inflow(rng, n, U, alpha, cmp_amb)
    p = np.zeros((n, 3))
    p[:, 1] = rng.uniform(-h, h, n)
    p[:, 2] = rng.uniform(-h, h, n)
    collected = 0
    dvx = 0.0
    alive = np.arange(n)
    for _ in range(max_hits):
        if alive.size == 0:
            break
        pv, vv = p[alive], v[alive]
        # time to each bounding plane
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(vv[:, 0] > 0, (L - pv[:, 0]) / vv[:, 0],
                          np.where(vv[:, 0] < 0, -pv[:, 0] / vv[:, 0], np.inf))
            ty = np.where(vv[:, 1] > 0, (h - pv[:, 1]) / vv[:, 1],
                          np.where(vv[:, 1] < 0, (-h - pv[:, 1]) / vv[:, 1], np.inf))
            tz = np.where(vv[:, 2] > 0, (h - pv[:, 2]) / vv[:, 2],
                          np.where(vv[:, 2] < 0, (-h - pv[:, 2]) / vv[:, 2], np.inf))
        t = np.minimum(tx, np.minimum(ty, tz))
        hit_x = tx <= np.minimum(ty, tz)
        at_end = hit_x & (vv[:, 0] > 0)
        taken = at_end & (rng.random(at_end.size) < capture)
        collected += int(taken.sum())
        back = at_end & ~taken                 # thruster sends it back
        if back.any():
            ib = alive[back]
            pb = pv[back] + vv[back] * t[back, None]
            pb[:, 0] = L
            p[ib] = pb
            v[ib] = diffuse_velocity(rng, ib.size, cmp_wall, 0, -1.0)
        stay = ~hit_x
        idx = alive[stay]
        pn = pv[stay] + vv[stay] * t[stay, None]
        # wall normal (into the gas) for the wall that was hit
        wy = ty[stay] <= tz[stay]
        nrm = np.zeros((idx.size, 3))
        nrm[wy, 1] = -np.sign(vv[stay][wy, 1])
        nrm[~wy, 2] = -np.sign(vv[stay][~wy, 2])
        # diffuse re-emission at the wall temperature (or mirror, below)
        m = idx.size
        vn = cmp_wall * np.sqrt(-np.log(1.0 - rng.random(m)))
        t1 = rng.normal(0, cmp_wall / math.sqrt(2), m)
        t2 = rng.normal(0, cmp_wall / math.sqrt(2), m)
        vnew = np.zeros((m, 3))
        vnew[:, 0] = t1                                  # x is always tangential
        on_y = np.abs(nrm[:, 1]) > 0
        vnew[on_y, 1] = vn[on_y] * nrm[on_y, 1]
        vnew[on_y, 2] = t2[on_y]
        vnew[~on_y, 2] = vn[~on_y] * nrm[~on_y, 2]
        vnew[~on_y, 1] = t2[~on_y]
        # keep the molecule exactly on the wall it hit
        pn[on_y, 1] = h * -nrm[on_y, 1]
        pn[~on_y, 2] = h * -nrm[~on_y, 2]
        if sigma < 1.0:
            mirror = rng.random(m) >= sigma
            vs = vv[stay][mirror].copy()
            vs[on_y[mirror], 1] *= -1.0
            vs[~on_y[mirror], 2] *= -1.0
            vnew[mirror] = vs
        dvx += float((vv[stay][:, 0] - vnew[:, 0]).sum())
        p[idx], v[idx] = pn, vnew
        alive = np.concatenate([idx, alive[back]]) if back.any() else idx
    return collected / n, dvx / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", nargs="?", default=".")
    ap.add_argument("--n", type=int, default=400000, help="test molecules per species and batch")
    ap.add_argument("--batches", type=int, default=5)
    ap.add_argument("--alpha", type=float, nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--sigma", type=float, default=1.0,
                    help="diffuse fraction of the duct walls (1 diffuse, 0 specular)")
    ap.add_argument("--capture", type=float, default=1.0,
                    help="probability that a molecule reaching the far end is collected")
    ap.add_argument("--json", default=None, help="write the results to this file")
    a = ap.parse_args()
    P = read_parameters(a.case)
    rng = np.random.default_rng(a.seed)
    h, L = P["ductHalfWidth"], P["ductLength"]
    alphas = a.alpha if a.alpha is not None else [P["alphaDeg"]]
    print(f"square duct {2*h:g} m x {2*h:g} m, length {L:g} m, U {P['Uorbit']:g} m/s, "
          f"T {P['Tinf']:g} K, wall {P['Twall']:g} K, sigma {a.sigma:g}, capture {a.capture:g}")
    out = dict(sigma=a.sigma, capture=a.capture, alpha=[], eta=[], err=[], species=[], duct_drag=[])
    for adeg in alphas:
        al = math.radians(adeg)
        num = den = fduct = 0.0
        parts = []
        for sp, (nkey, m) in SPECIES.items():
            n_amb = P[nkey]
            ca = math.sqrt(2 * K_B * P["Tinf"] / m)
            cw = math.sqrt(2 * K_B * P["Twall"] / m)
            G = bird_flux(n_amb, ca, P["Uorbit"] * math.cos(al) / ca)
            res = np.array([transmission(rng, a.n, P["Uorbit"], al, ca, cw, h, L, a.sigma, a.capture)
                            for _ in range(a.batches)])
            W = res[:, 0]
            # axial force on the duct walls of the full duct [N]
            fduct += m * G * (2 * h) ** 2 * res[:, 1].mean()
            Wm, We = W.mean(), W.std(ddof=1) / math.sqrt(len(W))
            parts.append((sp, Wm, We, P["Uorbit"] / ca))
            num += m * G * Wm
            den += m * G
        eta = num / den
        # error: species errors combined with their mass-flux weights
        err = math.sqrt(sum((m * bird_flux(P[k], math.sqrt(2*K_B*P['Tinf']/m),
                         P['Uorbit']*math.cos(al)/math.sqrt(2*K_B*P['Tinf']/m)) / den * e) ** 2
                         for (k, m), (_, _, e, _) in zip(SPECIES.values(), parts)))
        txt = "  ".join(f"{sp} W={w:.4f}±{e:.4f} (s={s:.1f})" for sp, w, e, s in parts)
        out["alpha"].append(adeg); out["eta"].append(eta); out["err"].append(err)
        out["species"].append([w for _, w, _, _ in parts]); out["duct_drag"].append(fduct)
        print(f"alpha {adeg:5.1f} deg: eta_mass = {eta:.4f} ± {err:.4f}   [{txt}]  "
              f"duct-wall drag (full duct) {fduct*1e3:.3f} mN")
    if a.json:
        i0 = out["alpha"].index(min(out["alpha"], key=abs))
        out.update(eta0=out["eta"][i0], err0=out["err"][i0],
                   species_all=out["species"], duct_drag_all=out["duct_drag"])
        out["species"], out["duct_drag"] = out["species"][i0], out["duct_drag"][i0]
        import json
        json.dump(out, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
