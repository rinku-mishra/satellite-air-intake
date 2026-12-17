#!/usr/bin/env python3
"""Render the start-up of the intake flow as a movie, from the dsmcFoam
particle snapshots of phase 1 (every simulated molecule, every dtFrame).

What you see
  * every simulated molecule as a short streak along its own velocity
    (a motion-blur exposure of `--exposure` seconds), mirrored across the
    symmetry plane z = 0 so that the whole satellite is shown
  * colour = molecular speed: blue-white for the oncoming atmosphere
    (~7.8 km/s), amber for molecules re-emitted by the walls (< 1.5 km/s,
    they have been thermalised at 300 K)
  * between two snapshots, molecules move ballistically (p + U t), exactly
    as DSMC moves them between collisions; `--sub` frames are made per
    snapshot. A wall hit inside a sub-frame interval shows up at the next
    snapshot. Molecules carried into a wall are hidden by the depth test.
  * molecules fade out over the last 0.25 m before the edge of the
    computational box, so that the box itself does not show

Usage:  python3 post/render_animation.py [CASE_DIR] [--size 1920x1080] [--sub 4]
          [--out post/intake_startup.mp4] [--frames-only]
Needs:  numpy, pillow, ffmpeg on PATH (matplotlib only for a nicer font)
"""
import argparse
import glob
import math
import os
import re
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from intake_efficiency import read_parameters  # noqa: E402

# ----------------------------------------------------------------------------
# Reading OpenFOAM binary lagrangian data
# ----------------------------------------------------------------------------
_COUNT = re.compile(rb"\n(\d+)\s*\n\(")


def _payload(path):
    b = open(path, "rb").read()
    m = _COUNT.search(b, b.index(b"}", b.index(b"FoamFile")))
    return b, int(m.group(1)), m.end()


def read_positions(path):
    """'positions' file: per particle '\\n(' x y z (double) celli (int32) ')'."""
    b, n, s = _payload(path)
    if not re.search(rb"format\s+binary", b[:3000]):
        raise SystemExit("render_animation.py expects writeFormat binary")
    dt = np.dtype([("o", "S2"), ("p", "<f8", (3,)), ("c", "<i4"), ("e", "S1")])
    return np.frombuffer(b[s:s + n * dt.itemsize], dtype=dt)["p"].copy()


def read_field(path, dtype, ncomp):
    b, n, s = _payload(path)
    a = np.frombuffer(b[s:s + n * ncomp * np.dtype(dtype).itemsize], dtype=dtype)
    return a.reshape(n, ncomp) if ncomp > 1 else a.copy()


def load_snapshot(case, t):
    """All particles of time directory t (decomposed or reconstructed)."""
    dirs = sorted(glob.glob(os.path.join(case, "processor*", t, "lagrangian", "dsmc")))
    if not dirs:
        dirs = [os.path.join(case, t, "lagrangian", "dsmc")]
    P, U = [], []
    for d in dirs:
        if not os.path.exists(os.path.join(d, "positions")):
            continue
        P.append(read_positions(os.path.join(d, "positions")))
        U.append(read_field(os.path.join(d, "U"), "<f8", 3))
    return np.concatenate(P), np.concatenate(U)


def snapshot_times(case, tmax):
    roots = glob.glob(os.path.join(case, "processor0")) or [case]
    ts = []
    for d in os.listdir(roots[0]):
        try:
            t = float(d)
        except ValueError:
            continue
        if 0 < t <= tmax * (1 + 1e-9) and os.path.isdir(os.path.join(roots[0], d, "lagrangian")):
            ts.append((t, d))
    return sorted(ts)


# ----------------------------------------------------------------------------
# Camera and rasterisation
# ----------------------------------------------------------------------------
class Camera:
    def __init__(self, eye, target, up, fov_deg, W, H):
        f = np.asarray(target, float) - eye
        f /= np.linalg.norm(f)
        r = np.cross(f, up)
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        self.R = np.stack([r, u, f])
        self.eye = np.asarray(eye, float)
        self.foc = 0.5 * H / math.tan(math.radians(fov_deg) / 2)
        self.W, self.H = W, H

    def project(self, X):
        c = (X - self.eye) @ self.R.T
        z = c[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            px = self.W / 2 + self.foc * c[:, 0] / z
            py = self.H / 2 - self.foc * c[:, 1] / z
        return px, py, z


def box_quads(P):
    """Lower half (z <= 0) of the satellite as quads with outward normals,
    plus the section face at z = 0. The movie is a cut-away: the camera looks
    down onto the symmetry plane, so the duct interior is in view."""
    B, Lb, h, Ld = P["bodyHalfWidth"], P["bodyLength"], P["ductHalfWidth"], P["ductLength"]
    Q = []

    def quad(a, b, c, d, n, kind):
        Q.append((np.array([a, b, c, d], float), np.array(n, float), kind))

    # front face (x = 0) around the mouth, lower half
    quad((0, -B, -B), (0, B, -B), (0, B, -h), (0, -B, -h), (-1, 0, 0), "front")
    quad((0, -B, -h), (0, -h, -h), (0, -h, 0), (0, -B, 0), (-1, 0, 0), "front")
    quad((0, h, -h), (0, B, -h), (0, B, 0), (0, h, 0), (-1, 0, 0), "front")
    # duct walls (normals point into the duct), floor and collector
    quad((0, -h, -h), (Ld, -h, -h), (Ld, -h, 0), (0, -h, 0), (0, 1, 0), "duct")
    quad((0, h, -h), (Ld, h, -h), (Ld, h, 0), (0, h, 0), (0, -1, 0), "duct")
    quad((0, -h, -h), (Ld, -h, -h), (Ld, h, -h), (0, h, -h), (0, 0, 1), "duct")
    quad((Ld, -h, -h), (Ld, h, -h), (Ld, h, 0), (Ld, -h, 0), (-1, 0, 0), "collector")
    # sides, bottom, rear
    quad((0, -B, -B), (Lb, -B, -B), (Lb, -B, 0), (0, -B, 0), (0, -1, 0), "side")
    quad((0, B, -B), (Lb, B, -B), (Lb, B, 0), (0, B, 0), (0, 1, 0), "side")
    quad((0, -B, -B), (Lb, -B, -B), (Lb, B, -B), (0, B, -B), (0, 0, -1), "side")
    quad((Lb, -B, -B), (Lb, B, -B), (Lb, B, 0), (Lb, -B, 0), (1, 0, 0), "side")
    # section at z = 0 (solid material), around the duct slot
    quad((0, -B, 0), (Lb, -B, 0), (Lb, -h, 0), (0, -h, 0), (0, 0, 1), "cut")
    quad((0, h, 0), (Lb, h, 0), (Lb, B, 0), (0, B, 0), (0, 0, 1), "cut")
    quad((Ld, -h, 0), (Lb, -h, 0), (Lb, h, 0), (Ld, h, 0), (0, 0, 1), "cut")
    return Q


def rasterise_body(cam, quads, light):
    """Depth buffer, shaded colour and visible edges of the satellite."""
    W, H = cam.W, cam.H
    depth = np.full((H, W), np.inf)
    col = np.zeros((H, W, 3))
    base = {"front": (0.26, 0.27, 0.30), "side": (0.21, 0.22, 0.25),
            "duct": (0.13, 0.14, 0.16), "collector": (0.85, 0.42, 0.14),
            "cut": (0.30, 0.31, 0.34)}
    edges = []
    for V, n, kind in quads:
        # back-face culling: keep faces whose outward normal looks at the eye
        cen = V.mean(axis=0)
        if np.dot(n, cam.eye - cen) <= 0:
            continue
        if kind == "side":
            ex, ey, _ = cam.project(V)
            edges.append(list(zip(ex, ey)))
        lam = 0.25 + 0.75 * max(0.0, float(np.dot(n, light)))
        c = np.array(base[kind]) * lam
        if kind == "collector":
            c = np.array(base[kind])          # self-lit marker of the thruster entrance
        px, py, pz = cam.project(V)
        for tri in ((0, 1, 2), (0, 2, 3)):
            x, y, z = px[list(tri)], py[list(tri)], pz[list(tri)]
            if np.any(z <= 0):
                continue
            x0, x1 = int(max(0, np.floor(x.min()))), int(min(W - 1, np.ceil(x.max())))
            y0, y1 = int(max(0, np.floor(y.min()))), int(min(H - 1, np.ceil(y.max())))
            if x0 > x1 or y0 > y1:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            d = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
            if abs(d) < 1e-12:
                continue
            l0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / d
            l1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / d
            l2 = 1 - l0 - l1
            inside = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
            # perspective-correct depth: interpolate 1/z
            zz = 1.0 / (l0 / z[0] + l1 / z[1] + l2 / z[2])
            sub_d = depth[y0:y1 + 1, x0:x1 + 1]
            upd = inside & (zz < sub_d)
            sub_d[upd] = zz[upd]
            col[y0:y1 + 1, x0:x1 + 1][upd] = c
    return depth, col, edges


# ----------------------------------------------------------------------------
# Space background: Earth seen from orbit altitude, its limb, and stars
# ----------------------------------------------------------------------------
R_EARTH = 6371.0e3
HORIZON_TILT = 19.0  # deg: view axis below the local horizontal (horizon dip is 14 deg)


def _value_noise(rng, n, cells):
    g = rng.random((cells + 1, cells + 1))
    t = np.linspace(0, cells, n, endpoint=False)
    i = t.astype(int)
    f = t - i
    f = f * f * (3 - 2 * f)
    a = g[i][:, i] * (1 - f)[None, :] + g[i][:, i + 1] * f[None, :]
    b = g[i + 1][:, i] * (1 - f)[None, :] + g[i + 1][:, i + 1] * f[None, :]
    return a * (1 - f)[:, None] + b * f[:, None]


class SpaceBackground:
    """Static backdrop. The orbit frame: the satellite flies along +x, the
    nadir (towards the Earth's centre) is `nadir`. Only the look matters
    here; it has no influence on the simulation."""

    def __init__(self, altitude, nadir, seed=7, tex=2048, span=4.4e6):
        rng = np.random.default_rng(seed)
        self.h = altitude
        self.nadir = np.asarray(nadir, float) / np.linalg.norm(nadir)
        self.centre = self.nadir * (R_EARTH + altitude)
        # local surface frame: east = flight direction, north completes it
        self.e1 = np.array([1.0, 0, 0])
        self.e2 = np.cross(-self.nadir, self.e1)
        fbm = sum(_value_noise(rng, tex, c) / (k + 1) ** 1.1
                  for k, c in enumerate((6, 13, 29, 61, 127, 263)))
        fbm = (fbm - fbm.min()) / (fbm.max() - fbm.min())
        self.cloud = np.clip((fbm - 0.38) / 0.22, 0, 1) ** 1.1
        self.tex, self.span = tex, span
        # sun: high in the sky, a little towards the north and ahead
        sun = -self.nadir * 0.85 + self.e2 * 0.40 + self.e1 * 0.33
        self.sun = sun / np.linalg.norm(sun)
        # stars: fixed directions
        d = rng.normal(size=(5000, 3))
        self.stars = d / np.linalg.norm(d, axis=1)[:, None]
        self.star_mag = rng.random(5000) ** 6

    def render(self, cam):
        W, H = cam.W, cam.H
        jx, jy = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        dc = np.stack([(jx - W / 2) / cam.foc, -(jy - H / 2) / cam.foc, np.ones_like(jx)], -1)
        d = dc @ cam.R
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        # ray from the satellite (origin) to the Earth sphere
        c = self.centre
        b = d @ c
        disc = b * b - (c @ c - R_EARTH ** 2)
        hit = (disc > 0) & (b > 0)
        tt = np.where(hit, b - np.sqrt(np.maximum(disc, 0)), 0.0)
        img = np.zeros((H, W, 3))
        # sky: deep space with a faint blue near the limb
        closest = np.where(b > 0, np.sqrt(np.maximum(c @ c - b * b, 0)) - R_EARTH, self.h)
        limb = np.where(~hit, np.exp(-np.maximum(closest, 0) / 22e3), 0.0)   # lowest altitude of the ray
        img += limb[..., None] * np.array([0.30, 0.58, 1.0]) * 0.9
        img += np.array([0.004, 0.006, 0.014])
        # Earth surface
        P = d * tt[..., None]
        nrm = (P - c) / R_EARTH
        u = (P @ self.e1) / self.span + 0.5
        v = (P @ self.e2) / self.span + 0.5
        iu = np.clip((u * self.tex).astype(int), 0, self.tex - 1)
        iv = np.clip((v * self.tex).astype(int), 0, self.tex - 1)
        cl = self.cloud[iv, iu]
        lam = np.clip(nrm @ self.sun, 0, 1)
        ocean = np.array([0.015, 0.06, 0.16])
        surf = ocean * (0.35 + 0.65 * lam[..., None]) + cl[..., None] * np.array([0.78, 0.80, 0.84]) * (0.15 + 0.85 * lam[..., None])
        # atmosphere seen at grazing angles: haze towards the horizon
        mu = np.clip(-(nrm * d).sum(-1), 0.02, 1)
        haze = 1 - np.exp(-0.06 / mu)
        surf = surf * (1 - haze[..., None]) + haze[..., None] * np.array([0.35, 0.60, 1.0]) * 0.6
        img = np.where(hit[..., None], surf * 0.8, img)
        # stars (only on the sky)
        sp = self.stars @ cam.R.T
        ok = sp[:, 2] > 0
        sx = (W / 2 + cam.foc * sp[ok, 0] / sp[ok, 2]).astype(int)
        sy = (H / 2 - cam.foc * sp[ok, 1] / sp[ok, 2]).astype(int)
        mag = self.star_mag[ok]
        inb = (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H)
        sx, sy, mag = sx[inb], sy[inb], mag[inb]
        sky = ~hit[sy, sx]
        img[sy[sky], sx[sky]] += (0.25 + 0.9 * mag[sky])[:, None] * np.array([0.9, 0.93, 1.0])
        return np.clip(img, 0, 1)


def blur(img, r):
    """Fast approximate Gaussian blur (three box passes) per channel."""
    out = img
    for _ in range(3):
        for ax in (0, 1):
            c = np.cumsum(out, axis=ax)
            pad = [(0, 0)] * out.ndim
            pad[ax] = (r + 1, r)
            c = np.pad(c, pad, mode="edge")
            sl_hi = [slice(None)] * out.ndim
            sl_lo = [slice(None)] * out.ndim
            n = out.shape[ax]
            sl_hi[ax] = slice(2 * r + 1, 2 * r + 1 + n)
            sl_lo[ax] = slice(0, n)
            out = (c[tuple(sl_hi)] - c[tuple(sl_lo)]) / (2 * r + 1)
    return out


# speed colour map: amber (slow, wall-emitted) -> white -> blue (orbital stream)
_STOPS = np.array([0.0, 900.0, 1800.0, 4500.0, 7000.0, 9500.0])
_COLS = np.array([[1.00, 0.42, 0.08], [1.00, 0.68, 0.25], [1.00, 0.92, 0.75],
                  [0.70, 0.82, 1.00], [0.32, 0.56, 1.00], [0.45, 0.70, 1.00]])
_GAIN = np.array([1.5, 1.4, 1.2, 1.3, 1.9, 1.9])


def speed_colour(v):
    rgb = np.stack([np.interp(v, _STOPS, _COLS[:, k]) for k in range(3)], axis=1)
    return rgb * np.interp(v, _STOPS, _GAIN)[:, None]


def render(cam, depth, body_col, X, U, fade, exposure, nseg, gain, bg):
    W, H = cam.W, cam.H
    acc = np.zeros((3, H * W))
    rgb = speed_colour(np.linalg.norm(U, axis=1)) * (fade * gain)[:, None]
    for k in range(nseg):
        Y = X - U * (exposure * k / max(1, nseg - 1))
        px, py, pz = cam.project(Y)
        ix, iy = px.astype(np.int64), py.astype(np.int64)
        ok = (pz > 0) & (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        ix, iy, pz = ix[ok], iy[ok], pz[ok]
        vis = pz < depth[iy, ix]                     # hidden behind the satellite?
        lin = iy[vis] * W + ix[vis]
        w = rgb[ok][vis] / nseg
        for ch in range(3):
            acc[ch] += np.bincount(lin, weights=w[:, ch], minlength=H * W)
    img = np.moveaxis(acc.reshape(3, H, W), 0, -1)
    glow = img + 0.9 * blur(img, 2) + 0.6 * blur(img, 9)
    light = 1.0 - np.exp(-glow)                      # soft tone mapping
    body = np.isfinite(depth)[..., None]
    out = np.where(body, body_col, bg)
    out = 1.0 - (1.0 - out) * (1.0 - light)          # screen blend
    return (np.clip(out, 0, 1) ** (1 / 1.1) * 255).astype(np.uint8)


def font(size):
    try:
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    except Exception:
        return ImageFont.load_default()


def annotate(img, t_ms, W, H, edges=()):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")
    s = H / 1080
    for poly in edges:                               # thin outline of the satellite
        d.line(poly + (poly[:1] if len(poly) > 2 else []), fill=(200, 210, 225, 70),
               width=max(1, int(1.5 * s)))
    f1, f2 = font(int(30 * s)), font(int(22 * s))
    d.text((int(60 * s), int(50 * s)), f"t = {t_ms:5.2f} ms", font=f1, fill=(230, 235, 245))
    d.text((int(60 * s), int(92 * s)), "200 km  ·  7.8 km/s", font=f2, fill=(150, 160, 180))
    # speed legend
    x0, y0, w, hh = W - int(420 * s), H - int(90 * s), int(340 * s), int(10 * s)
    v = np.linspace(0, 9000, w)
    bar = np.clip(1 - np.exp(-speed_colour(v) * 0.9), 0, 1)
    for i in range(w):
        d.line([(x0 + i, y0), (x0 + i, y0 + hh)], fill=tuple(int(255 * c) for c in bar[i]))
    d.text((x0, y0 + int(18 * s)), "0", font=f2, fill=(170, 175, 190))
    d.text((x0 + w - int(70 * s), y0 + int(18 * s)), "9 km/s", font=f2, fill=(170, 175, 190))
    d.text((x0, y0 - int(34 * s)), "molecular speed", font=f2, fill=(170, 175, 190))
    return np.asarray(im)


def camera_at(u, target, W=1920, H=1080):
    """Slow orbit from upstream-left to the side, looking down on the cut."""
    ease = 0.5 - 0.5 * math.cos(math.pi * u)
    az = math.radians(-148 + 38 * ease)
    el = math.radians(40 - 8 * ease)
    rad = 3.2 - 0.3 * ease
    eye = target + rad * np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
    return Camera(eye, target, np.array([0, 0, 1.0]), 34, W, H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", nargs="?", default=".")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--sub", type=int, default=4, help="frames per particle snapshot")
    ap.add_argument("--exposure", type=float, default=2.0e-5, help="streak length in seconds of flight")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--gain", type=float, default=0.75, help="particle brightness")
    ap.add_argument("--hold", type=float, default=0.0, help="extra seconds of orbit on the last snapshot")
    ap.add_argument("--out", default=None)
    ap.add_argument("--frames-only", action="store_true")
    ap.add_argument("--only", type=int, default=None, help="render just this movie frame (test)")
    a = ap.parse_args()
    W, H = map(int, a.size.lower().split("x"))
    P = read_parameters(a.case)
    snaps = snapshot_times(a.case, P["tMovie"])
    if not snaps:
        sys.exit("no particle snapshots found (phase 1 of Allrun writes them)")
    out = a.out or os.path.join(a.case, "post", "intake_startup.mp4")
    fdir = os.path.join(a.case, "post", "frames")
    os.makedirs(fdir, exist_ok=True)

    quads = box_quads(P)
    light = np.array([-0.55, -0.45, 0.70])
    light /= np.linalg.norm(light)
    target = np.array([0.45, 0.0, -0.15])
    lo = np.array([P["xMin"], -P["yHalf"], -P["zMax"]])
    hi = np.array([P["xMax"], P["yHalf"], 1e9])            # z = 0 is the cut, no fade
    n_inf_box = (P["nO"] + P["nN2"] + P["nO2"]) / P["nEquivalentParticles"]
    # brightness per molecule: keeps the look independent of nEquivalentParticles
    gain = a.gain * (3.3e4 / n_inf_box) * (W * H / (1920 * 1080))

    # Earth fixed in the world: the local horizontal is chosen so that, seen
    # from the middle of the camera path, the horizon runs level across the
    # upper part of the frame
    cm = camera_at(0.5, target)
    zen = np.array([0.0, math.cos(math.radians(HORIZON_TILT)), -math.sin(math.radians(HORIZON_TILT))]) @ cm.R
    space = SpaceBackground(200e3, nadir=-zen)
    dt_snap = P["dtFrame"]
    frames = [(i, k) for i in range(len(snaps)) for k in range(a.sub)]
    n_hold = int(a.hold * a.fps)
    total = len(frames) + n_hold
    cache = {}
    for j in range(total):
        if a.only is not None and j != a.only:
            continue
        i, k = frames[min(j, len(frames) - 1)]
        if j >= len(frames):
            k = a.sub - 1
        cam = camera_at(j / max(1, total - 1), target, W, H)
        depth, body_col, edges = rasterise_body(cam, quads, light)
        if i not in cache:
            cache.clear()
            X, U = load_snapshot(a.case, snaps[i][1])
            X = X * [1, 1, -1]                               # computed half z>=0,
            U = U * [1, 1, -1]                               # shown mirrored below the cut
            cache[i] = (X, U)
        X, U = cache[i]
        tau = dt_snap * k / a.sub
        Xs = X + U * tau
        edge = np.minimum((Xs - lo).min(axis=1), (hi - Xs).min(axis=1))
        fade = np.clip(edge / 0.25, 0, 1) ** 2
        img = render(cam, depth, body_col, Xs, U, fade, a.exposure, 7, gain, space.render(cam))
        img = annotate(img, (snaps[i][0] + tau) * 1e3, W, H, edges)
        Image.fromarray(img).save(os.path.join(fdir, f"frame_{j:05d}.png"))
        print(f"\rframe {j+1}/{total}", end="", flush=True)
    print()
    if a.frames_only or a.only is not None:
        return 0
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found; frames are in " + fdir)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps),
                    "-i", os.path.join(fdir, "frame_%05d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow",
                    "-movflags", "+faststart", out], check=True)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
