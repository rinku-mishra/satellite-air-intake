#!/usr/bin/env python3
"""Rough or shiny intake walls: a square movie of molecule fates.

Two copies of the intake duct, side view: rough (diffuse) walls on top,
shiny (specular) walls below. Every molecule that enters the mouth is
coloured by what happens to it in the end: green if the thruster takes it,
red if it leaves through the mouth again. Grey molecules hit the front face
of the satellite and never enter.

Three acts, each in statistical steady state (the duct is pre-filled by
starting the arrivals long before the act begins):
  1. intake aligned with the flow, the thruster takes every molecule (p = 1)
  2. intake 10 degrees off the flow, p = 1
  3. aligned, the thruster takes only 30 % (p = 0.3) and re-emits the rest
     into the duct as thermal gas at the wall temperature

The counters are the mass of collected over collected-plus-escaped
molecules, counted from the start of each act. In steady state this ratio is
the collection efficiency eta.

Model: the free-molecular test-particle Monte Carlo of post/tpmc_reference.py
(3D square duct 0.2 m x 0.2 m x 0.6 m, O / N2 / O2 at 200 km, walls at
300 K), followed molecule by molecule. The picture is the projection on the
plane of the tilt; bounces off the side walls in z show up as kinks in
mid-air. Time runs 200 microseconds per second of video.

Usage:  python3 post/fate_movie.py [--out docs/media/intake_walls.mp4] [--size 1080]
                                  [--preview SECONDS]   (one PNG frame per act)
Needs:  numpy, pillow, ffmpeg (matplotlib only for the font)
"""
import argparse
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
CASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import tpmc_reference as T  # noqa: E402

TS = 200e-6          # physical seconds per second of video
FPS = 30
ACT = 7.5            # seconds of video per act
GAP = 1.3            # seconds of the caption card between acts
END = 3.5            # final card
PREFILL = 60.0       # video seconds of arrivals before an act starts
RATE_MOUTH = 260.0   # molecules per video second through the mouth
FACE_Y = 0.45        # front face sampled for |y| in [h, FACE_Y] (duct frame)

BG = (246, 245, 240)
INK = (34, 34, 34)
INK2 = (105, 105, 105)
BODY = (206, 210, 216)
BODY_EDGE = (120, 126, 134)
THRUSTER = (52, 56, 64)
C_IN = (95, 95, 95)          # on its way in
C_FACE = (178, 178, 178)     # bounced off the front face
C_GOOD = (22, 150, 72)       # will reach / reached the thruster
C_BAD = (214, 40, 110)       # will escape / escaped (magenta-red: CVD-safer vs green)

ACTS = [
    dict(alpha=0.0, capture=1.0,
         head="Intake pointed straight into the flow",
         sub="the thruster takes every molecule that reaches it"),
    dict(alpha=10.0, capture=1.0,
         head="Intake pointed 10° off the flow",
         sub="the thruster still takes every molecule"),
    dict(alpha=0.0, capture=0.3,
         head="Now the thruster takes only 30 %",
         sub="and sends the other 70 % back into the duct (still pointed straight)"),
]
PANELS = [(1.0, "Rough walls (diffuse)"), (0.0, "Shiny walls (mirror)")]


# ---------------------------------------------------------------------------
# Test-particle simulation that keeps the trajectories
# ---------------------------------------------------------------------------
def sample_species(rng, n, P, alpha):
    """Species index of n molecules, drawn by number flux through a plane."""
    G = []
    for nkey, m in T.SPECIES.values():
        c = math.sqrt(2 * T.K_B * P["Tinf"] / m)
        G.append(T.bird_flux(P[nkey], c, P["Uorbit"] * math.cos(alpha) / c))
    G = np.array(G) / sum(G)
    return rng.choice(len(G), n, p=G)


def inflow(rng, P, alpha, n):
    """Velocities (n,3), masses and wall thermal speeds of n molecules that
    cross the plane x = 0 in +x, species and velocities flux weighted."""
    sp = sample_species(rng, n, P, alpha)
    masses = np.array([m for _, m in T.SPECIES.values()])
    v = np.empty((n, 3))
    for i, m in enumerate(masses):
        k = sp == i
        if k.any():
            ca = math.sqrt(2 * T.K_B * P["Tinf"] / m)
            v[k] = T.sample_inflow(rng, int(k.sum()), P["Uorbit"], alpha, ca)
    cw = np.sqrt(2 * T.K_B * P["Twall"] / masses[sp])
    return v, masses[sp], cw


def diffuse(rng, cw, axis, sign):
    m = cw.size
    v = rng.normal(0.0, 1.0, (m, 3)) * (cw / math.sqrt(2))[:, None]
    v[np.arange(m), axis] = sign * cw * np.sqrt(-np.log(1.0 - rng.random(m)))
    return v


def simulate(rng, P, sigma, capture, alpha_deg, t_lo, t_hi):
    """Molecules arriving between t_lo and t_hi (physical seconds).
    Returns segments (ts, te, x0, y0, vx, vy, kind) and events
    (t, mass, collected). kind: 0 incoming, 1 will be collected,
    2 will escape / escaped, 3 front-face bounce."""
    h, L = P["ductHalfWidth"], P["ductLength"]
    al = math.radians(alpha_deg)
    span = (t_hi - t_lo) / TS
    segs = []

    # ---- molecules that hit the front face (only for the picture) ---------
    nf = rng.poisson(RATE_MOUTH * span * (FACE_Y - h) / h)
    vf, _, cwf = inflow(rng, P, al, nf)
    tf = rng.uniform(t_lo, t_hi, nf)
    yf = rng.uniform(h, FACE_Y, nf) * rng.choice([-1.0, 1.0], nf)
    up = 1e-3
    segs.append(np.stack([tf - up, tf, -vf[:, 0] * up, yf - vf[:, 1] * up,
                          vf[:, 0], vf[:, 1], np.full(nf, 3.0)], 1))
    mirror = rng.random(nf) >= sigma
    vr = diffuse(rng, cwf, 0, -1.0)
    vr[mirror] = vf[mirror] * np.array([-1.0, 1.0, 1.0])
    segs.append(np.stack([tf, tf + 5e-2, np.zeros(nf), yf, vr[:, 0], vr[:, 1],
                          np.full(nf, 3.0)], 1))

    # ---- molecules that enter the mouth ------------------------------------
    n = rng.poisson(RATE_MOUTH * span)
    v, mass, cw = inflow(rng, P, al, n)
    t = rng.uniform(t_lo, t_hi, n)
    p = np.zeros((n, 3))
    p[:, 1] = rng.uniform(-h, h, n)
    p[:, 2] = rng.uniform(-h, h, n)
    fate = np.zeros(n, dtype=int)                 # 1 collected, 2 escaped
    tfate = np.zeros(n)
    inside = []                                   # (id, ts, te, x0, y0, vx, vy)
    segs.append(np.stack([t - up, t, -v[:, 0] * up, p[:, 1] - v[:, 1] * up,
                          v[:, 0], v[:, 1], np.zeros(n)], 1))
    alive = np.arange(n)
    while alive.size:
        pv, vv = p[alive], v[alive]
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(vv[:, 0] > 0, (L - pv[:, 0]) / vv[:, 0],
                          np.where(vv[:, 0] < 0, -pv[:, 0] / vv[:, 0], np.inf))
            ty = np.where(vv[:, 1] > 0, (h - pv[:, 1]) / vv[:, 1],
                          np.where(vv[:, 1] < 0, (-h - pv[:, 1]) / vv[:, 1], np.inf))
            tz = np.where(vv[:, 2] > 0, (h - pv[:, 2]) / vv[:, 2],
                          np.where(vv[:, 2] < 0, (-h - pv[:, 2]) / vv[:, 2], np.inf))
        dt = np.minimum(tx, np.minimum(ty, tz))
        t0 = t[alive]
        inside.append(np.stack([alive, t0, t0 + dt, pv[:, 0], pv[:, 1], vv[:, 0], vv[:, 1]], 1))
        pn = pv + vv * dt[:, None]
        tn = t0 + dt
        hit_x = tx <= np.minimum(ty, tz)
        out_mouth = hit_x & (vv[:, 0] < 0)
        at_end = hit_x & (vv[:, 0] > 0)
        taken = at_end & (rng.random(alive.size) < capture)
        back = at_end & ~taken
        ids = alive[out_mouth]
        fate[ids], tfate[ids] = 2, tn[out_mouth]
        inside.append(np.stack([ids, tn[out_mouth], tn[out_mouth] + 5e-2, np.zeros(ids.size),
                                pn[out_mouth, 1], vv[out_mouth, 0], vv[out_mouth, 1]], 1))
        ids = alive[taken]
        fate[ids], tfate[ids] = 1, tn[taken]
        # thruster sends it back as thermal gas
        ib = alive[back]
        pb = pn[back]
        pb[:, 0] = L
        p[ib], t[ib] = pb, tn[back]
        v[ib] = diffuse(rng, cw[ib], 0, -1.0)
        # side walls
        wall = ~hit_x
        iw = alive[wall]
        pw, vw = pn[wall], vv[wall].copy()
        on_y = ty[wall] <= tz[wall]
        ax = np.where(on_y, 1, 2)
        sgn = -np.sign(vw[np.arange(iw.size), ax])
        pw[np.arange(iw.size), ax] = -h * sgn
        vnew = np.empty_like(vw)
        for a in (1, 2):
            for s_ in (-1.0, 1.0):
                k = (ax == a) & (sgn == s_)
                if k.any():
                    vnew[k] = diffuse(rng, cw[iw[k]], a, s_)
        mirror = rng.random(iw.size) >= sigma
        vm = vw[mirror]
        vm[np.arange(vm.shape[0]), ax[mirror]] *= -1.0
        vnew[mirror] = vm
        p[iw], v[iw], t[iw] = pw, vnew, tn[wall]
        alive = np.concatenate([iw, ib])
    ins = np.concatenate(inside)
    ids = ins[:, 0].astype(int)
    kind = np.where(fate[ids] == 1, 1.0, 2.0)
    segs.append(np.column_stack([ins[:, 1:], kind]))
    S = np.concatenate(segs)
    S = S[S[:, 1] > 0]                            # drop what ended before the act
    ev = np.stack([tfate, mass, (fate == 1).astype(float)], 1)
    ev = ev[(tfate >= 0) & (tfate <= t_hi)]
    return S, ev[np.argsort(ev[:, 0])]


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def font(size, bold=False):
    try:
        import matplotlib.font_manager as fm
        path = fm.findfont(fm.FontProperties(family="DejaVu Sans",
                                             weight="bold" if bold else "normal"))
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


class Panel:
    """Maps duct-frame metres to pixels of one panel; the duct is rotated by
    -alpha about its midpoint so that the flow is always horizontal."""

    def __init__(self, w, hpx, P, scale):
        self.w, self.h, self.P, self.s = w, hpx, P, scale
        self.x_left = -0.40

    def xform(self, x, y, alpha_deg):
        a = -math.radians(alpha_deg)
        L = self.P["ductLength"]
        xc, yc = x - L / 2, y
        xr = xc * math.cos(a) - yc * math.sin(a) + L / 2
        yr = xc * math.sin(a) + yc * math.cos(a)
        return (xr - self.x_left) * self.s, self.h / 2 - yr * self.s

    def body(self, d, alpha_deg):
        h, L = self.P["ductHalfWidth"], self.P["ductLength"]
        big = 3.0
        for poly, fill in (([(0, h), (big, h), (big, big), (0, big)], BODY),
                           ([(0, -h), (big, -h), (big, -big), (0, -big)], BODY),
                           ([(L, -h), (L + 0.07, -h), (L + 0.07, h), (L, h)], THRUSTER),
                           ([(L + 0.07, -h), (big, -h), (big, h), (L + 0.07, h)], BODY)):
            pts = [self.xform(x, y, alpha_deg) for x, y in poly]
            d.polygon(pts, fill=fill)
        lw = max(2, int(self.s * 0.006))
        for seg in (((0, big), (0, h), (L, h)), ((0, -big), (0, -h), (L, -h))):
            d.line([self.xform(x, y, alpha_deg) for x, y in seg], fill=BODY_EDGE, width=lw)


def draw_molecules(d, panel, S, tp, alpha_deg, ss):
    m = (S[:, 0] <= tp) & (S[:, 1] > tp)
    A = S[m]
    if not A.size:
        return
    ttail = np.maximum(A[:, 0], tp - 0.03 * TS)
    x1, y1 = A[:, 2] + A[:, 4] * (tp - A[:, 0]), A[:, 3] + A[:, 5] * (tp - A[:, 0])
    x0, y0 = A[:, 2] + A[:, 4] * (ttail - A[:, 0]), A[:, 3] + A[:, 5] * (ttail - A[:, 0])
    a = -math.radians(alpha_deg)
    L = panel.P["ductLength"]

    def X(x, y):
        xc = x - L / 2
        return ((xc * math.cos(a) - y * math.sin(a) + L / 2 - panel.x_left) * panel.s,
                panel.h / 2 - (xc * math.sin(a) + y * math.cos(a)) * panel.s)
    X0, Y0 = X(x0, y0)
    X1, Y1 = X(x1, y1)
    keep = (X1 > -20) & (X1 < panel.w + 20) & (Y1 > -20) & (Y1 < panel.h + 20)
    colours = {0: C_IN, 1: C_GOOD, 2: C_BAD, 3: C_FACE}
    r = 2.2 * ss
    for k in (3, 0, 2, 1):
        sel = keep & (A[:, 6] == k)
        col = colours[k]
        for a0, b0, a1, b1 in zip(X0[sel], Y0[sel], X1[sel], Y1[sel]):
            d.line((a0, b0, a1, b1), fill=col, width=int(1.6 * ss))
            d.ellipse((a1 - r, b1 - r, a1 + r, b1 + r), fill=col)


def text(d, xy, s, f, fill=INK, anchor="la"):
    d.text(xy, s, font=f, fill=fill, anchor=anchor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(CASE, "docs", "media", "intake_walls.mp4"))
    ap.add_argument("--size", type=int, default=1080)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--preview", type=float, default=None,
                    help="write one PNG per act at this many seconds into it, no movie")
    a = ap.parse_args()
    P = T.read_parameters(CASE)
    rng = np.random.default_rng(a.seed)
    ss = 2                                   # supersampling
    W = a.size * ss
    u = W / 1080.0                           # layout unit
    top, ph, gap = int(150 * u), int(370 * u), int(18 * u)
    panel_px = Panel(W, ph, P, scale=(W) / 1.22)
    F = dict(t=font(int(46 * u), True), s=font(int(29 * u)), p=font(int(30 * u), True),
             n=font(int(64 * u), True), c=font(int(23 * u)), k=font(int(25 * u)),
             big=font(int(54 * u), True))

    # simulate every act and panel
    sims = []
    for act in ACTS:
        row = []
        for sigma, _ in PANELS:
            S, ev = simulate(rng, P, sigma, act["capture"], act["alpha"],
                             -PREFILL * TS, ACT * TS)
            row.append((S, ev))
            final = ev[ev[:, 2] == 1, 1].sum() / max(ev[:, 1].sum(), 1e-40)
            print(f"act alpha {act['alpha']:g} p {act['capture']:g} sigma {sigma:g}: "
                  f"{S.shape[0]} segments, {ev.shape[0]} fates, eta in act {final:.3f}",
                  flush=True)
        sims.append(row)

    def frame(ai, tv, fade=0.0):
        act = ACTS[ai]
        img = Image.new("RGB", (W, W), BG)
        d = ImageDraw.Draw(img)
        tp = tv * TS
        text(d, (40 * u, 34 * u), act["head"], F["t"])
        text(d, (40 * u, 94 * u), act["sub"], F["s"], INK2)
        for pi, (sigma, label) in enumerate(PANELS):
            S, ev = sims[ai][pi]
            pim = Image.new("RGB", (W, ph), BG)
            pd = ImageDraw.Draw(pim)
            panel_px.body(pd, act["alpha"])
            draw_molecules(pd, panel_px, S, tp, act["alpha"], ss)
            y0 = top + pi * (ph + gap)
            img.paste(pim, (0, y0))
            d.rectangle((0, y0, W - 1, y0 + ph), outline=(220, 220, 214), width=int(2 * u))
            lw_ = d.textlength(label, font=F["p"])
            d.rounded_rectangle((14 * u, y0 + 10 * u, 42 * u + lw_, y0 + 58 * u),
                                radius=8 * u, fill=BG)
            text(d, (28 * u, y0 + 18 * u), label, F["p"])
            d.rounded_rectangle((W - 290 * u, y0 + 10 * u, W - 14 * u, y0 + 118 * u),
                                radius=10 * u, fill=BG)
            done = ev[ev[:, 0] <= tp]
            if done.shape[0] > 30:
                eta = done[done[:, 2] == 1, 1].sum() / done[:, 1].sum()
                s_eta = f"{100 * eta:.0f} %"
            else:
                s_eta = "…"
            text(d, (W - 30 * u, y0 + 10 * u), s_eta, F["n"], C_GOOD, "ra")
            text(d, (W - 30 * u, y0 + 82 * u), "reaches the thruster", F["c"], INK2, "ra")
        # legend and source
        yl = top + 2 * ph + gap + 26 * u
        x = 40 * u
        for col, lab in ((C_GOOD, "reaches the thruster"), (C_BAD, "escapes again"),
                         (C_FACE, "hits the front face")):
            d.ellipse((x, yl + 6 * u, x + 18 * u, yl + 24 * u), fill=col)
            text(d, (x + 28 * u, yl), lab, F["k"])
            x += d.textlength(lab, font=F["k"]) + 70 * u
        text(d, (40 * u, yl + 46 * u),
             "Test-particle model of a 0.2 m square, 0.6 m long intake at 200 km, "
             "checked against", F["c"], INK2)
        text(d, (40 * u, yl + 76 * u),
             "dsmcFoam (OpenFOAM). Flow from the left at 7.8 km/s, slowed 5000×.",
             F["c"], INK2)
        if fade > 0:
            img = Image.blend(img, Image.new("RGB", (W, W), BG), min(1.0, fade))
        return img

    def card(lines):
        img = Image.new("RGB", (W, W), BG)
        d = ImageDraw.Draw(img)
        y = W / 2 - len(lines) * 40 * u
        for s, f, col in lines:
            text(d, (W / 2, y), s, F[f], col, "ma")
            y += (80 if f == "big" else 52) * u
        return img

    def down(img):
        return img.resize((a.size, a.size), Image.LANCZOS)

    if a.preview is not None:
        stem = os.path.splitext(a.out)[0]
        for ai in range(len(ACTS)):
            down(frame(ai, a.preview)).save(f"{stem}_preview{ai + 1}.png")
            print("wrote", f"{stem}_preview{ai + 1}.png")
        return 0

    # final numbers from the simulated acts, for the end card
    etas = [[ev[ev[:, 2] == 1, 1].sum() / ev[:, 1].sum() for _, ev in row] for row in sims]
    conv = None
    res = os.path.join(CASE, "docs", "results", "wall_tradeoff.json")
    if os.path.exists(res):                  # converged values for the end card
        import json
        R = json.load(open(res))
        conv = []
        for act in ACTS:
            row = []
            for sigma, _ in PANELS:
                k = f"{sigma:g}"
                if act["capture"] == 1.0:
                    row.append(R["pointing"][k][R["alphas"].index(act["alpha"])][0])
                else:
                    row.append(R["backflow"][k][f"{act['alpha']:g}"][
                        R["captures"].index(act["capture"])][0])
            conv.append(row)
    card_eta = conv or etas
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-s", f"{a.size}x{a.size}", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                           "-preset", "slow", "-movflags", "+faststart", a.out],
                          stdin=subprocess.PIPE)
    cards = [None,
             [("Now point it 10° off the flow", "big", INK)],
             [("Now let the thruster", "big", INK), ("send 70 % of the gas back", "big", INK)]]
    nact, ngap = int(ACT * FPS), int(GAP * FPS)
    for ai in range(len(ACTS)):
        if cards[ai]:
            c = down(card(cards[ai]))
            for _ in range(ngap):
                ff.stdin.write(c.tobytes())
        for i in range(nact):
            tv = i / FPS
            fade = max(0.0, (tv - (ACT - 0.4)) / 0.4) if ai < len(ACTS) - 1 else 0.0
            ff.stdin.write(down(frame(ai, tv, fade)).tobytes())
        print(f"act {ai + 1} rendered", flush=True)
    end = Image.new("RGB", (W, W), BG)
    d = ImageDraw.Draw(end)
    y = 300 * u
    text(d, (W / 2, y), "Share that reaches the thruster", F["big"], INK, "ma")
    y += 120 * u
    xl, xr, xs = 110 * u, 790 * u, 980 * u           # label, rough, shiny columns
    text(d, (xr, y), "rough", F["p"], INK2, "ra")
    text(d, (xs, y), "shiny", F["p"], INK2, "ra")
    y += 62 * u
    rows = ("Pointed into the flow", "10° off the flow", "Thruster takes only 30 %")
    for i, lab in enumerate(rows):
        r, sh = card_eta[i]
        text(d, (xl, y), lab, F["s"], INK)
        text(d, (xr, y), f"{100 * r:.0f} %", F["p"], C_GOOD if r > sh else INK, "ra")
        text(d, (xs, y), f"{100 * sh:.0f} %", F["p"], C_GOOD if sh > r else INK, "ra")
        y += 58 * u
    d.line((xl, y - 6 * u, xs, y - 6 * u), fill=(215, 215, 208), width=int(2 * u))
    y += 40 * u
    text(d, (W / 2, y), "Shiny walls let more gas in, and let more back out.", F["p"], INK, "ma")
    y += 60 * u
    text(d, (W / 2, y), "Test-particle model; the first two rows checked against "
         "dsmcFoam (OpenFOAM).", F["c"], INK2, "ma")
    e = down(end)
    for _ in range(int(END * FPS)):
        ff.stdin.write(e.tobytes())
    ff.stdin.close()
    ff.wait()
    print("wrote", a.out, " etas (rough, shiny) per act:",
          [[round(x, 3) for x in r] for r in etas])
    return 0


if __name__ == "__main__":
    sys.exit(main())
