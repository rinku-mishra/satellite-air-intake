#!/usr/bin/env python3
"""Pictures and data of the time-averaged flow (latest time of the run).

Writes to post/figures/:
  density_symmetry_plane.png   n / n_inf on the symmetry plane (log scale)
  temperature_symmetry_plane.png  translational temperature
  centreline.png               n / n_inf and mean u along the duct axis
  startup.png                  molecules in the duct vs time
  fields.json                  the same slices, coarsened, for the explainer

Needs: numpy, matplotlib. Run after Allrun (it calls
'postProcess -func writeCellCentres -latestTime', which this script reads).
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from intake_efficiency import SPECIES, read_dat, read_parameters  # noqa: E402

_LIST = re.compile(rb"internalField\s+nonuniform\s+List<(\w+)>\s*\n?\s*(\d+)\s*\n?\(")


def read_internal(path):
    b = open(path, "rb").read()
    m = _LIST.search(b)
    if not m:
        u = re.search(rb"internalField\s+uniform\s+([^;]+);", b)
        raise ValueError(f"{path}: uniform field {u.group(1) if u else ''}")
    kind, n, s = m.group(1), int(m.group(2)), m.end()
    nc = 3 if kind == b"vector" else 1
    if re.search(rb"format\s+binary", b[:3000]):
        a = np.frombuffer(b[s:s + 8 * n * nc], "<f8")
    else:
        body = b[s:].decode().replace("(", " ").replace(")", " ")
        a = np.array(body.split()[: n * nc], float)
    return a.reshape(n, nc) if nc > 1 else a


def latest_time(case):
    ts = []
    for d in os.listdir(case):
        try:
            ts.append((float(d), d))
        except ValueError:
            pass
    ts = [t for t in ts if os.path.exists(os.path.join(case, t[1], "rhoNMean"))]
    if not ts:
        sys.exit("no time directory with rhoNMean (reconstruct the latest time first)")
    return max(ts)[1]


def to_grid(P, C, *fields):
    """Cells of the uniform blockMesh grid -> 3D arrays (NaN inside the body)."""
    cs = P["cellSize"]
    nx = int(round((P["xMax"] - P["xMin"]) / cs))
    ny = int(round(2 * P["yHalf"] / cs))
    nz = int(round(P["zMax"] / cs))
    i = np.floor((C[:, 0] - P["xMin"]) / cs).astype(int)
    j = np.floor((C[:, 1] + P["yHalf"]) / cs).astype(int)
    k = np.floor(C[:, 2] / cs).astype(int)
    out = []
    for f in fields:
        g = np.full((nx, ny, nz) + f.shape[1:], np.nan)
        g[i, j, k] = f
        out.append(g)
    x = P["xMin"] + cs * (np.arange(nx) + 0.5)
    y = -P["yHalf"] + cs * (np.arange(ny) + 0.5)
    z = cs * (np.arange(nz) + 0.5)
    return (x, y, z), out


def outline(ax, P, **kw):
    B, Lb, h, Ld = P["bodyHalfWidth"], P["bodyLength"], P["ductHalfWidth"], P["ductLength"]
    xs = [0, Lb, Lb, 0, 0, Ld, Ld, 0, 0]
    ys = [-B, -B, B, B, h, h, -h, -h, -B]
    ax.plot(xs, ys, **kw)
    ax.plot([Ld, Ld], [-h, h], color="#ff8a2a", lw=2.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", nargs="?", default=".")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    P = read_parameters(a.case)
    t = latest_time(a.case)
    d = os.path.join(a.case, t)
    C = read_internal(os.path.join(d, "C"))
    # macroscopic quantities from the averaged sums (as the dsmcFields
    # function object would, but safe in empty cells of the wake)
    rhoN = read_internal(os.path.join(d, "rhoNMean"))
    rhoM = read_internal(os.path.join(d, "rhoMMean"))
    mom = read_internal(os.path.join(d, "momentumMean"))
    lke = read_internal(os.path.join(d, "linearKEMean"))
    ok = rhoM > 0
    UM = np.zeros_like(mom)
    UM[ok] = mom[ok] / rhoM[ok, None]
    T = np.full(rhoN.shape, np.nan)
    T[ok] = 2.0 / (3.0 * 1.380649e-23 * rhoN[ok]) * (lke[ok] - 0.5 * rhoM[ok] * (UM[ok] ** 2).sum(1))
    n_inf = sum(P[k] for k, _ in SPECIES.values())
    (x, y, z), (gn, gu, gT) = to_grid(P, C, rhoN / n_inf, UM, T)
    outdir = os.path.join(a.case, "post", "figures")
    os.makedirs(outdir, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12})
    ext = [x[0] - P["cellSize"] / 2, x[-1] + P["cellSize"] / 2,
           y[0] - P["cellSize"] / 2, y[-1] + P["cellSize"] / 2]

    # symmetry plane = first cell layer above z = 0
    sn, su, sT = gn[:, :, 0], gu[:, :, 0], gT[:, :, 0]
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    im = ax.imshow(sn.T, origin="lower", extent=ext, cmap="magma",
                   norm=LogNorm(vmin=0.05, vmax=30), interpolation="nearest")
    outline(ax, P, color="w", lw=1)
    ax.set_xlabel("x [m]  (flow direction)")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Time-averaged number density on the symmetry plane, n / n∞  (t = {float(t)*1e3:g} ms)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="n / n∞")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "density_symmetry_plane.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    im = ax.imshow(np.where(sn > 0.02, sT, np.nan).T, origin="lower", extent=ext,
                   cmap="inferno", vmin=0, vmax=np.nanpercentile(sT, 99.5), interpolation="nearest")
    outline(ax, P, color="w", lw=1)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Translational temperature [K] (spread of molecular velocities)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="K")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "temperature_symmetry_plane.png"))
    plt.close(fig)

    # duct axis: y = 0 lies on a cell face, so average the two middle rows
    jm = len(y) // 2
    cl_n = 0.5 * (gn[:, jm - 1, 0] + gn[:, jm, 0])
    cl_u = 0.5 * (gu[:, jm - 1, 0, 0] + gu[:, jm, 0, 0])
    fig, ax1 = plt.subplots(figsize=(9, 4.5), dpi=150)
    m = x <= P["ductLength"] + 1e-9
    ax1.semilogy(x[m], cl_n[m], color="#d1495b", lw=2, label="n / n∞")
    ax1.set_xlabel("x along the duct axis [m]  (mouth at 0, collector at %.1f m)" % P["ductLength"])
    ax1.set_ylabel("n / n∞", color="#d1495b")
    ax2 = ax1.twinx()
    ax2.plot(x[m], cl_u[m] / 1e3, color="#2e86ab", lw=2)
    ax2.set_ylabel("mean u [km/s]", color="#2e86ab")
    for xx in (0, P["ductLength"]):
        ax1.axvline(xx, color="0.6", lw=0.8, ls="--")
    ax1.set_title("Along the axis: ram compression in front, intake gas inside")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "centreline.png"))
    plt.close(fig)

    inv = read_dat(a.case, "ductInventory", "volFieldValue.dat")
    zone_v = 4.0 * P["ductLength"] / 6.0 * 2 * P["ductHalfWidth"] ** 2
    ti = np.array([r[0] for r in inv])
    ni = np.array([r[1][0] for r in inv]) / (zone_v * n_inf)
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    ax.plot(ti * 1e3, ni, color="#6a4c93", lw=1)
    ax.axvline(P["tAverage"] * 1e3, color="0.5", ls="--", lw=1)
    ax.text(P["tAverage"] * 1e3, ax.get_ylim()[1] * 0.35, "  averaging starts", va="center", color="0.4")
    ax.set_xlabel("time [ms]")
    ax.set_ylabel("mean n / n∞ in the duct")
    ax.set_title("Start-up: the duct fills with gas and settles")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "startup.png"))
    plt.close(fig)

    # coarsened slices for the explainer (every 2nd cell, 3 significant digits)
    def pack(arr):
        return [[None if not np.isfinite(v) else float(f"{v:.3g}") for v in row] for row in arr]
    st = 2
    js = dict(time=float(t), cell=P["cellSize"] * st, x0=float(x[0]), y0=float(y[0]),
              nx=len(x[::st]), ny=len(y[::st]),
              n=pack(sn[::st, ::st].T), T=pack(sT[::st, ::st].T),
              ux=pack(su[::st, ::st, 0].T),
              axis_x=[float(v) for v in x[m]], axis_n=[float(f"{v:.4g}") for v in cl_n[m]],
              axis_u=[float(f"{v:.4g}") for v in cl_u[m]],
              startup_t=[float(v) for v in ti[::4] * 1e3], startup_n=[float(f"{v:.4g}") for v in ni[::4]])
    json.dump(js, open(os.path.join(outdir, "fields.json"), "w"), separators=(",", ":"))
    print("wrote", ", ".join(sorted(os.listdir(outdir))), "in", outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
