#!/usr/bin/env python3
"""
ASCII novogodisnje drvo koje JE QR kod (i moze da se skenira).

Svaki modul QR-a (tamni i svetli) je komad povrsine drveta. Sa strane vidis samo drvo.
Kad pritisnes Space ili levi klik, kamera glatko poleti iznad drveta, drvo se poravna i odozgo se vidi
QR bez bele podloge: tamni moduli su tamni, svetli moduli su svetli, a pozadina ostaje tamna.

Instalacija:   pip install pygame-ce numpy pillow
Pokretanje:    python drvo_qr.py
Svoj QR:       python drvo_qr.py --qr moj_qr.png      (crno-beli PNG)

Tasteri:  Space / levi klik / Enter = drvo <-> pogled odozgo (QR)     P = pauza     R = ispocetka     Esc = izlaz
"""
import argparse
import math
import os
import sys
import time

import numpy as np

# ------------------------------------------------------------------ podesavanja
COLS, ROWS = 230, 134            # velicina "ekrana" u karakterima
FONT_SIZE = 6
FPS = 24
RAMP = ".,:;-~=+*#%@"            # od retkog do gustog; indeks 12 = pun blok
SOLID = 12
PITCH = 0.13                     # kamera malo gleda odozgo
FOCAL = 90.0
ROT_SPEED = 0.42                 # rad/s, rotacija drveta
PPU_FRAC = 0.0255                # pikseli po jedinici sveta = ovo * visina prozora

GROW_T = 5.5                     # drvo (i traka sa svetlima) rastu od dna ka vrhu
MORPH_T = 2.4                    # koliko traje gladak let kamere iznad drveta

RED = np.array([0.94, 0.12, 0.24], np.float32)
GRAYS = np.array([[0.88, 0.88, 0.90], [0.74, 0.74, 0.77], [0.97, 0.95, 0.95]], np.float32)
GREEN = np.array([0.32, 0.66, 0.48], np.float32)
PALE = np.array([0.97, 0.97, 0.95], np.float32)      # svetli moduli kad se gleda odozgo
DARK_K = 0.20                                         # tamni moduli odozgo = boja materijala * ovo
RED_K = 0.55                                          # crvena je vec tamnija, pa je manje stamvamo

# ugradjeni QR (29 x 29): 1 = tamni modul
QR_ROWS = [
    "#######.#.#..###..###.#######",
    "#.....#.#.#..#..#.....#.....#",
    "#.###.#...##....#..##.#.###.#",
    "#.###.#.###.#.##.##.#.#.###.#",
    "#.###.#..##...#.#..#..#.###.#",
    "#.....#......#.#####..#.....#",
    "#######.#.#.#.#.#.#.#.#######",
    "........###.#..###..#........",
    "#.##.###...###.#.##...#..#.##",
    ".......#..##.###.####.###...#",
    "..##.###.....#..##..#.....##.",
    "#...##....#.....#.###.......#",
    "..#..##..#....##.#..#....##..",
    ".###.#.###..#.#.#..#..#...###",
    "..#####.##.#.#.######.....###",
    "#.###...#.##..#.#....####..#.",
    "..#..##..#....##...###..##.#.",
    ".####...#.#...#.##..#..#.###.",
    "#.#..##......#####..#..##.#..",
    "........##.#########.#....#..",
    ".####.##..#..##############..",
    "........#.###.....#.#...#####",
    "#######.#.....#.#####.#.##.#.",
    "#.....#.#....##.....#...##..#",
    "#.###.#...#....#.#..#####.##.",
    "#.###.#.###.##.###...#.###..#",
    "#.###.#.#.###.#.#...#..#..#.#",
    "#.....#..##.##.##...#...##.#.",
    "#######.##.#..#.#.#.#.##.#.#.",
]


# ---------------------------------------------------------------- pomocne fje
def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def smootherstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def ease_out(x):
    x = np.clip(x, 0.0, 1.0)
    return 1.0 - (1.0 - x) ** 3


def unit(v):
    v = np.asarray(v, np.float32)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


LIGHT = unit([-0.45, 0.65, 0.75])


# ------------------------------------------------------------------ QR matrica
def qr_from_rows(rows):
    return np.array([[ch == "#" for ch in r] for r in rows], bool)


def qr_from_image(path):
    """Ocita QR iz crno-bele slike: nadje okvir, iz sirine gornjeg levog markera (7 modula) izracuna modul."""
    from PIL import Image
    dark = np.array(Image.open(path).convert("L")) < 128
    ys, xs = np.where(dark)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    run = 0
    for v in dark[y0 + 2, x0:x1 + 1]:
        if not v:
            break
        run += 1
    mod = run / 7.0
    n = int(round((x1 - x0 + 1) / mod))
    if n < 21 or n > 177 or (n - 17) % 4:
        sys.exit("Ne mogu da ocitam QR iz slike (dobio sam %d modula)." % n)
    step = (x1 - x0 + 1) / n
    m = np.zeros((n, n), bool)
    for r in range(n):
        for c in range(n):
            m[r, c] = dark[int(y0 + (r + .5) * step), int(x0 + (c + .5) * step)]
    return m


def pick_module(n, cw, chh):
    """Koliko karaktera (sirina x visina) je jedan modul, da bude sto kvadratniji u pikselima.
    Mora da stane QR + svetla ivica (quiet zone) od q modula sa svake strane; probamo q = 4, pa 2, pa 1."""
    for q in (4, 2, 1):
        best = None
        for mh in range(2, 12):
            for mw in range(2, 20):
                if (n + 2 * q) * mw > COLS or (n + 2 * q) * mh > ROWS:
                    continue
                asp = abs(mw * cw - mh * chh) / (mh * chh)
                score = (asp > 0.10, asp > 0.05, -mw * mh, asp)
                if best is None or score < best[0]:
                    best = (score, mw, mh)
        if best is not None:
            return best[1], best[2], q
    sys.exit("QR je prevelik za ovu velicinu ekrana (povecaj COLS/ROWS).")


# --------------------------------------------------------------------- drvo
TIERS = [  # (y_dno, y_vrh, poluprecnik)
    (0.8, 8.2, 11.3),
    (5.0, 12.0, 9.2),
    (9.0, 15.4, 7.3),
    (12.8, 18.6, 5.4),
    (16.2, 21.4, 3.5),
]
STAR_Y = 22.9
YC = 12.2                         # visina koja ide u sredinu ekrana
BODY, ORN, STAR, LAMP, GARL, FILL, LITE = 0, 1, 2, 3, 4, 5, 6
GOLD = np.array([1.0, 0.80, 0.40], np.float32)
BULBS = np.array([[1.0, 0.95, 0.75], [1.0, 0.80, 0.35], [0.75, 0.90, 1.0]], np.float32)


def tier_height(x, z, lobe_ph):
    """Visina drveta iznad tacke (x, z): najvisi sprat koji pokriva tu tacku (kao da gledas odozgo)."""
    r = np.hypot(x, z)
    th = np.arctan2(z, x)
    y = np.full(r.shape, -1.0)
    for k, (yb, yt, R) in enumerate(TIERS):
        r0 = 0.10 * R
        a = np.clip((r - r0) / (R - r0), 0, 1)
        lobe = 0.5 + 0.5 * np.cos((6 + k) * th + lobe_ph[k])
        yk = yt - (yt - yb) * a - 1.3 * lobe * a ** 3
        y = np.maximum(y, np.where(r <= R, yk, -1.0))
    return y


def star_radius(phi):
    """Poluprecnik petokrake zvezde u pravcu phi (spoljni 2.5, unutrasnji 1.05)."""
    ro, ri = 2.5, 1.05
    sec = 2 * np.pi / 5
    f = np.mod(phi, sec)
    f = np.where(f > sec / 2, sec - f, f)
    v0 = np.array([ro, 0.0])
    v1 = np.array([ri * np.cos(sec / 2), ri * np.sin(sec / 2)])
    e = v1 - v0
    dx, dy = np.cos(f), np.sin(f)
    return (v0[0] * e[1] - v0[1] * e[0]) / (dx * e[1] - dy * e[0])


def build_tree(M, mw, mh, rng):
    """Drvo = QR: SVAKI modul (tamni i svetli) je komad povrsine drveta.
    Vraca tacke, normale, boje (pogled sa strane), boje za pogled odozgo (CQ), vrste, ofset zvezde i velicinu modula."""
    n = M.shape[0]
    u = (TIERS[0][2] - 0.1) / (0.7071 * n)            # velicina modula u svetu (ceo QR stane u krug drveta)
    lobe_ph = rng.random(len(TIERS)) * 2 * np.pi
    rr, cc = np.indices((n, n))
    rr, cc = rr.ravel(), cc.ravel()
    dark = M[rr, cc]
    K = len(rr)
    finder = np.zeros((n, n), bool)
    for (fr, fc) in ((0, 0), (0, n - 7), (n - 7, 0)):
        finder[fr:fr + 7, fc:fc + 7] = True
    mx, mz = (cc + 0.5 - n / 2) * u, (rr + 0.5 - n / 2) * u

    mtype = np.full(K, BODY)
    mtype[~dark] = LITE                                    # svetli moduli = sneg/ispuna drveta
    red = dark & (finder[rr, cc] | (rng.random(K) < 0.10))  # crveni moduli = kugle na drvetu
    mtype[red] = ORN

    # traka: spirala koja se u 5 krugova penje uz drvo (gledana odozgo)
    sv = np.linspace(0, 1, 4000)
    sy = 1.6 + 19.0 * sv
    srad = np.maximum(11.0 - 0.487 * (sy - 0.8), 0.5) + 0.55
    sx, sz = srad * np.cos(2 * np.pi * 5 * sv), srad * np.sin(2 * np.pi * 5 * sv)
    dist = np.sqrt(((mx[:, None] - sx) ** 2 + (mz[:, None] - sz) ** 2)).min(1)
    mtype[(dist < 0.6 * u) & dark & ~red] = GARL

    mcol = GRAYS[rng.choice(3, K, p=[0.45, 0.30, 0.25])].copy()
    mcol[red] = RED * (0.92 + 0.08 * rng.random((red.sum(), 1)))
    garl = mtype == GARL
    mcol[garl] = GOLD * (0.9 + 0.1 * rng.random((garl.sum(), 1)))
    lite = mtype == LITE
    mcol[lite] = GREEN * (0.8 + 0.4 * rng.random((lite.sum(), 1)))
    nb = 34                                                # sijalice na traci
    for i in range(nb):
        s = (i + 0.5) / nb
        k0 = int(s * 3999)
        d = np.hypot(mx - sx[k0], mz - sz[k0])
        d[np.isin(mtype, (ORN, LAMP, LITE))] = 1e9
        j = int(np.argmin(d))
        mtype[j] = LAMP
        mcol[j] = BULBS[i % 3]

    # boja za pogled odozgo: tamni moduli tamni (zadrze nijansu), svetli moduli svetli
    mq = mcol * DARK_K
    mq[mtype == ORN] = mcol[mtype == ORN] * RED_K
    mq[lite] = PALE

    # tacke unutar modula: mreza tacno po celijama gledanim odozgo + jos jedna slucajna garnitura
    gi_, gj_ = np.meshgrid(np.arange(mw), np.arange(mh))
    base = np.stack([(gi_.ravel() + 0.5) / mw, (gj_.ravel() + 0.5) / mh], 1)
    cell = np.array([1.0 / mw, 1.0 / mh])
    lat = np.concatenate([base + rng.uniform(-0.12, 0.12, base.shape) * cell,
                          base + rng.uniform(-0.30, 0.30, base.shape) * cell])      # (L, 2) u [0,1)
    L = len(lat)
    X = ((cc[:, None] + lat[None, :, 0] - n / 2) * u).ravel()
    Z = ((rr[:, None] + lat[None, :, 1] - n / 2) * u).ravel()
    lu = np.tile(lat[:, 0] - 0.5, K)
    lv = np.tile(lat[:, 1] - 0.5, K)
    kind = np.repeat(mtype, L)
    col = np.repeat(mcol, L, axis=0)
    colq = np.repeat(mq, L, axis=0)

    Y = tier_height(X, Z, lobe_ph)
    e = 0.12
    gx = (tier_height(X + e, Z, lobe_ph) - tier_height(X - e, Z, lobe_ph)) / (2 * e)
    gz = (tier_height(X, Z + e, lobe_ph) - tier_height(X, Z - e, lobe_ph)) / (2 * e)
    N = unit(np.stack([-np.clip(gx, -2.5, 2.5), np.ones_like(X), -np.clip(gz, -2.5, 2.5)], -1))
    pillow = (kind == ORN) | (kind == LAMP)
    dome = np.clip(1 - (np.abs(2 * lu) ** 3 + np.abs(2 * lv) ** 3) / 2, 0, 1)
    amp = np.where(kind == ORN, 0.30, 0.22)
    Y = Y + np.where(pillow, amp * dome, rng.normal(0, 0.04, Y.shape))
    N = np.where(pillow[:, None], unit(N + np.stack([2.4 * lu, np.zeros_like(lu), 2.4 * lv], -1)), N)
    P = np.stack([X, Y, Z], -1)
    Ls = np.zeros_like(P)

    # ispuna izvan QR kvadrata (samo za izgled sa strane; kad kamera poleti gore nestane)
    cand = rng.uniform(-1, 1, (16000, 2)) * (TIERS[0][2] - 0.05)
    half = n * u / 2
    keep = (np.hypot(cand[:, 0], cand[:, 1]) <= TIERS[0][2] - 0.05) & ((np.abs(cand[:, 0]) > half) | (np.abs(cand[:, 1]) > half))
    FX, FZ = cand[keep, 0], cand[keep, 1]
    FY = tier_height(FX, FZ, lobe_ph) + rng.normal(0, 0.05, FX.shape)
    fgx = (tier_height(FX + e, FZ, lobe_ph) - tier_height(FX - e, FZ, lobe_ph)) / (2 * e)
    fgz = (tier_height(FX, FZ + e, lobe_ph) - tier_height(FX, FZ - e, lobe_ph)) / (2 * e)
    FN = unit(np.stack([-np.clip(fgx, -2.5, 2.5), np.ones_like(FX), -np.clip(fgz, -2.5, 2.5)], -1))
    FC = GREEN * (0.8 + 0.4 * rng.random((len(FX), 1)))
    P = np.concatenate([P, np.stack([FX, FY, FZ], -1)])
    N = np.concatenate([N, FN])
    col = np.concatenate([col, FC])
    colq = np.concatenate([colq, FC])
    kind = np.concatenate([kind, np.full(len(FX), FILL)])
    Ls = np.concatenate([Ls, np.zeros((len(FX), 3))])

    # zvezda na vrhu (uvek okrenuta ka kameri; nestaje kad kamera poleti gore)
    ns = 1500
    th = rng.random(ns) * 2 * np.pi
    rb = star_radius(th - np.pi / 2)
    rho = np.sqrt(rng.random(ns)) * rb
    lx, ly = rho * np.cos(th), rho * np.sin(th)
    lz = 0.5 * (1 - (rho / rb) ** 2)
    Ns = unit(np.stack([lx / rb * 0.5, ly / rb * 0.5, np.ones(ns)], -1))
    star_col = np.tile([1.0, 0.97, 0.80], (ns, 1))
    P = np.concatenate([P, np.tile([0.0, STAR_Y, 0.0], (ns, 1))]).astype(np.float32)
    N = np.concatenate([N, Ns]).astype(np.float32)
    C = np.concatenate([col, star_col]).astype(np.float32)
    CQ = np.concatenate([colq, star_col]).astype(np.float32)
    Kd = np.concatenate([kind, np.full(ns, STAR)]).astype(np.int8)
    Ls = np.concatenate([Ls, np.stack([lx, ly, lz], -1)]).astype(np.float32)
    return P, N, C, CQ, Kd, Ls, u


# ---------------------------------------------------------------- scena
class Scene:
    def __init__(self, M, cw, chh, seed=5):
        rng = np.random.default_rng(seed)
        n = M.shape[0]
        self.n = n
        self.cw, self.chh = cw, chh
        self.mw, self.mh, self.q = pick_module(n, cw, chh)
        mw, mh = self.mw, self.mh
        self.P, self.N, self.C, self.CQ, self.K, self.L, u = build_tree(M, mw, mh, rng)
        m = len(self.P)
        self.rnd = rng.random(m).astype(np.float32)
        self.sp = rng.uniform(1.2, 3.5, m).astype(np.float32)
        self.ph = rng.uniform(0, 6.28, m).astype(np.float32)
        self.ppu = PPU_FRAC * ROWS * chh                       # zumiranje: pogled sa strane
        self.ppu_top = mw * cw / u                             # pogled odozgo: modul = tacno mw x mh celija
        self.off_x = round(COLS / 2 - n * mw / 2) - (COLS / 2 - n * mw / 2)
        self.off_y = round(ROWS / 2 - n * mh / 2) - (ROWS / 2 - n * mh / 2)

        # pozadina: zvezde, sneg, pod
        k = 700
        x, y = rng.uniform(0, COLS, k), rng.uniform(0, ROWS, k)
        band = rng.random(k) < 0.35
        tt = rng.uniform(0, 1, band.sum())
        x[band] = tt * COLS + rng.normal(0, COLS * 0.05, band.sum())
        y[band] = (1 - tt) * ROWS * 0.9 + ROWS * 0.05 + rng.normal(0, ROWS * 0.05, band.sum())
        self.st_c = np.clip(x, 0, COLS - 1).astype(int)
        self.st_r = np.clip(y, 0, ROWS - 1).astype(int)
        self.st_base = rng.random(k) ** 1.5 * 0.75 + 0.25
        self.st_sp = rng.uniform(0.6, 2.4, k)
        self.st_ph = rng.uniform(0, 6.28, k)
        tints = np.array([[1.0, 1.0, 1.0], [0.72, 0.82, 1.0], [1.0, 0.92, 0.72]])
        self.st_col = tints[rng.choice(3, k, p=[0.55, 0.3, 0.15])]
        ns = 80
        self.sn_c, self.sn_r = rng.uniform(0, COLS, ns), rng.uniform(0, ROWS, ns)
        self.sn_v, self.sn_ph = rng.uniform(3.0, 7.0, ns), rng.uniform(0, 6.28, ns)
        self.sn_big = rng.random(ns) < 0.35
        fp = []
        for r in np.arange(2.5, 16.5, 1.4):
            q = int(r * 5)
            a = np.arange(q) * 2 * np.pi / q + rng.random() * 6
            fp.append(np.stack([r * np.cos(a), np.full(q, 0.0), r * np.sin(a)], 1))
        self.floor = np.concatenate(fp).astype(np.float32)

    # ---- kamera: nagib i zum idu ka pogledu odozgo, perspektiva nestaje (ortografski = QR bez izoblicenja)
    def project(self, P, ang, L=None, star=None, pitch=PITCH, cam=0.0):
        ca, sa = math.cos(ang), math.sin(ang)
        cp, sp = math.cos(pitch), math.sin(pitch)
        px, py, pz = P[:, 0], P[:, 1] - YC, P[:, 2]
        x = px * ca + pz * sa
        z = -px * sa + pz * ca
        y2 = py * cp - z * sp
        z2 = py * sp + z * cp
        if L is not None:
            x = np.where(star, P[:, 0] + L[:, 0], x)
            y2 = np.where(star, y2 + L[:, 1], y2)
            z2 = np.where(star, z2 + L[:, 2], z2)
        w = 1.0 / (1.0 - z2 * (1.0 - cam) / FOCAL)
        ppu = self.ppu + (self.ppu_top - self.ppu) * cam
        col = COLS / 2 + self.off_x * cam + x * w * ppu / self.cw
        row = ROWS / 2 + self.off_y * cam - y2 * w * ppu / self.chh
        return col, row, z2

    # ---- jedan kadar -> (indeksi karaktera, boje) po celijama
    def frame(self, t, ang, prog):
        cam = float(smootherstep(prog))
        pitch = PITCH + (math.pi / 2 - PITCH) * float(smooth(prog))
        gi = np.full(ROWS * COLS, -1, np.int8)
        gc = np.zeros((ROWS * COLS, 3), np.float32)
        bg_fade = float(smooth(1.0 - cam * 1.15))
        floor_a = float(smooth(1.0 - cam * 1.45))
        self._background(gi, gc, t, ang, 0.12 + 0.88 * bg_fade, floor_a, pitch)
        self._particles(gi, gc, t, ang, cam, pitch)
        return gi.reshape(ROWS, COLS), gc.reshape(ROWS, COLS, 3)

    def _background(self, gi, gc, t, ang, bgf, floor_a, pitch):
        tw = 0.65 + 0.35 * np.sin(t * self.st_sp + self.st_ph)
        br = np.clip(self.st_base * tw, 0, 1) * bgf
        idx = self.st_r * COLS + self.st_c
        gi[idx] = np.clip((br * 7).astype(int), 0, 7)
        gc[idx] = np.clip(self.st_col * (0.55 + 0.60 * br[:, None]), 0, 1)

        if floor_a > 0.01:
            cx, cy, _ = self.project(self.floor, ang, pitch=pitch)
            ci, ri = np.floor(cx).astype(int), np.floor(cy).astype(int)
            ok = (ci >= 0) & (ci < COLS) & (ri >= 0) & (ri < ROWS)
            d = np.linalg.norm(self.floor[:, [0, 2]], axis=1) / 16.5
            a = (1 - d) ** 0.7 * floor_a * 0.9
            idx = (ri * COLS + ci)[ok]
            gi[idx] = 0
            gc[idx] = (np.array([0.80, 0.84, 0.95]) * a[ok, None]).astype(np.float32)

        if bgf > 0.02:
            sr = (self.sn_r + self.sn_v * t) % ROWS
            sc = (self.sn_c + 3.0 * np.sin(t * 0.7 + self.sn_ph)) % COLS
            idx = sr.astype(int) * COLS + sc.astype(int)
            gi[idx] = np.where(self.sn_big, 8, 0)
            gc[idx] = (np.array([0.85, 0.9, 1.0]) * (0.8 * bgf)).astype(np.float32)

    def _particles(self, gi, gc, t, ang, cam, pitch):
        K = self.K
        star = K == STAR
        cx, cy, zc = self.project(self.P, ang, self.L, star, pitch, cam)

        # osvetljenje (kad je kamera gore, sve se izravnava u pune, ravne module)
        fin = float(smooth(cam))
        ca, sa = math.cos(ang), math.sin(ang)
        cp, sp = math.cos(pitch), math.sin(pitch)
        nx = self.N[:, 0] * ca + self.N[:, 2] * sa
        nz = -self.N[:, 0] * sa + self.N[:, 2] * ca
        ny = self.N[:, 1] * cp - nz * sp
        nz = self.N[:, 1] * sp + nz * cp
        nx, ny, nz = (np.where(star, self.N[:, 0], nx), np.where(star, self.N[:, 1], ny),
                      np.where(star, self.N[:, 2], nz))
        dot = nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2]
        lum = np.clip(0.42 + 0.58 * dot, 0, 1)
        tw = 0.82 + 0.18 * np.sin(t * self.sp + self.ph)

        r1 = self.rnd
        ci_body = np.where(r1 < 0.70, (lum * 2.4).astype(int),
                           np.where(r1 < 0.92, 4 + (lum * 3.99).astype(int), 9 + (lum * 2.99).astype(int)))
        col_body = self.C * (0.80 + 0.45 * (lum * tw))[:, None]
        ci_orn = 5 + (lum * 6.99).astype(int)
        spec = np.clip((lum - 0.85) / 0.15, 0, 1)[:, None]
        col_orn = self.C * (0.80 + 0.55 * lum)[:, None] * (1 - 0.7 * spec) + 0.7 * spec
        ci_star = 10 + (lum * 1.99).astype(int)
        col_star = self.C * (1.0 + 0.25 * tw)[:, None]
        ci_garl = 6 + (lum * 3.99).astype(int)
        col_garl = self.C * (0.75 + 0.5 * lum * tw)[:, None]
        bright = np.clip(0.5 + 0.8 * np.sin(t * self.sp * 1.5 + self.ph), 0, 1)
        ci_lamp = np.where(bright > 0.6, 11, 8)
        col_lamp = self.C * (0.4 + 0.8 * bright)[:, None]

        # ispuna drveta: FILL (izvan QR-a) se rastvori, LITE (svetli moduli QR-a) ostaje i postaje svetao
        ci_fill = np.where(r1 < 0.78, (lum * 2.4).astype(int), 4 + (lum * 2.99).astype(int))
        fadeF = float(smootherstep(cam * 1.45))
        keepf = np.where(K == FILL, 1.0 - fadeF, 1.0)[:, None]
        col_fill = self.C * (0.65 + 0.7 * lum * tw)[:, None] * keepf
        isfill = ((K == FILL) | (K == LITE))[:, None]
        ci = np.select([K == BODY, K == ORN, K == STAR, K == GARL, isfill[:, 0]],
                       [ci_body, ci_orn, ci_star, ci_garl, ci_fill], ci_lamp)
        col = np.select([(K == BODY)[:, None], (K == ORN)[:, None], (K == STAR)[:, None], (K == GARL)[:, None],
                         isfill], [col_body, col_orn, col_star, col_garl, col_fill], col_lamp)

        vis = np.ones(len(ci), bool)
        if cam > 0.0:                                  # ispuna izvan QR-a se rastvori
            vis &= (K != FILL) | (self.rnd < 1.0 - fadeF)
        if cam > 0.0:                                  # zvezda se glatko rastvori kad kamera krene gore
            fadeS = float(smootherstep(cam * 1.85))
            vis &= ~star | (self.rnd < 1.0 - fadeS)
        g = float(ease_out(t / GROW_T))                # drvo i traka rastu od dna ka vrhu
        if g < 1.0:
            ymax = g * (STAR_Y + 3.2)
            vis &= self.P[:, 1] <= ymax
            fl = np.clip(1 - (ymax - self.P[:, 1]) / 1.6, 0, 1)[:, None]
            col = col + fl * 0.5
            ci = np.where(fl[:, 0] > 0.4, np.maximum(ci, 9), ci)

        if fin > 0.0:                                  # pogled odozgo: pun blok, tamni modul tamno, svetli svetlo
            ci = np.rint(ci * (1 - fin) + SOLID * fin).astype(int)
            col = col * (1 - fin) + self.CQ * fin

        cc, rr = np.floor(cx).astype(int), np.floor(cy).astype(int)
        ok = vis & (cc >= 0) & (cc < COLS) & (rr >= 0) & (rr < ROWS)
        cell = (rr * COLS + cc)[ok]
        order = np.argsort(zc[ok], kind="stable")      # od daleke ka bliskoj
        cell = cell[order]
        gi[cell] = np.clip(ci[ok][order], 0, SOLID).astype(np.int8)
        gc[cell] = np.clip(col[ok][order], 0, 1)


# ------------------------------------------------------------- iscrtavanje
def build_atlas(pygame):
    names = "couriernew,consolas,dejavusansmono,menlo,liberationmono,monospace"
    font = pygame.font.SysFont(names, FONT_SIZE, bold=True)
    cw, chh = font.size("M")[0], font.get_linesize()
    atlas = np.zeros((SOLID + 2, chh, cw), np.float32)             # 0 = prazno, 1..12 = RAMP, 13 = pun blok
    for i, ch in enumerate(RAMP):
        cell = pygame.Surface((cw, chh), pygame.SRCALPHA)
        cell.blit(font.render(ch, True, (255, 255, 255)), (0, 0))
        atlas[i + 1] = np.clip(pygame.surfarray.array_alpha(cell).T / 255.0 * 1.8, 0, 1)   # deblji glifovi = svetlija slika
    atlas[SOLID + 1] = 1.0
    return atlas, cw, chh


def compose(atlas, gi, gc):
    chh, cw = atlas.shape[1:]
    mask = atlas[gi.astype(np.intp) + 1]                                   # (R, C, h, w)
    img = mask[..., None] * gc[:, :, None, None, :]                        # (R, C, h, w, 3)
    img = img.transpose(0, 2, 1, 3, 4).reshape(ROWS * chh, COLS * cw, 3)
    return (np.clip(img + 0.01, 0, 1) * 255).astype(np.uint8)


# ------------------------------------------------------------- vremenska linija
class Cycle:
    """Drvo stoji i rotira dok ne pritisnes Space/klik. Tada se rotacija umiri tako da je QR uspravan
    i kamera glatko poleti iznad drveta. Ponovni klik vraca kameru sa strane."""
    NEXT = {"to_qr": "qr", "to_tree": "tree"}

    def __init__(self):
        self.state, self.t0 = "tree", 0.0
        self.a0, self.tr0 = 0.0, 0.0            # rotacija = a0 + ROT_SPEED * (t - tr0)
        self.a_cur = self.a_end = 0.0
        self.prog_start = 0.0

    def update(self, t):
        if self.state in self.NEXT and t - self.t0 >= MORPH_T:
            self.t0 += MORPH_T
            self.state = self.NEXT[self.state]
            self.prog_start = 1.0 if self.state == "qr" else 0.0
            if self.state == "tree":
                self.a0, self.tr0 = self.a_end + ROT_SPEED * MORPH_T * 0.5, self.t0

    def poke(self, t):
        self.update(t)
        if self.state == "tree" and t > GROW_T + 0.3:
            self.a_cur = self.angle(t)
            self.a_end = self.a_cur + (-self.a_cur) % (2 * math.pi)      # sledeci pun krug = QR uspravan
            self.prog_start = self.prog(t)
            self.state, self.t0 = "to_qr", t
        elif self.state in ("qr", "to_qr"):
            self.prog_start = self.prog(t)
            self.state, self.t0 = "to_tree", t
        elif self.state == "to_tree":
            self.a_cur = self.angle(t)
            self.a_end = self.a_cur + (-self.a_cur) % (2 * math.pi)
            self.prog_start = self.prog(t)
            self.state, self.t0 = "to_qr", t

    def angle(self, t):
        u = float(np.clip((t - self.t0) / MORPH_T, 0, 1))
        if self.state == "tree":
            return self.a0 + ROT_SPEED * (t - self.tr0)
        if self.state == "to_qr":
            return self.a_cur + (self.a_end - self.a_cur) * float(smootherstep(u))
        if self.state == "qr":
            return self.a_end
        return self.a_end + ROT_SPEED * MORPH_T * 0.5 * float(smootherstep(u))

    def prog(self, t):
        u = float(np.clip((t - self.t0) / MORPH_T, 0, 1))
        if self.state == "tree":
            return 0.0
        if self.state == "qr":
            return 1.0
        if self.state == "to_qr":
            return self.prog_start + (1.0 - self.prog_start) * u
        return self.prog_start * (1.0 - u)


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="ASCII drvo -> QR kod")
    ap.add_argument("--qr", help="slika QR koda (crno-beli PNG); bez ovoga se koristi ugradjeni QR")
    ap.add_argument("--shot", nargs=2, action="append", metavar=("SEKUNDA", "FAJL.png"),
                    help="snimi kadar u tom trenutku i izadji (moze vise puta)")
    ap.add_argument("--klik", type=float, action="append", default=[],
                    help="uz --shot: u ovoj sekundi simuliraj Space/klik (moze vise puta)")
    args = ap.parse_args()

    if args.shot:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame
    pygame.init()
    pygame.font.init()

    M = qr_from_image(args.qr) if args.qr else qr_from_rows(QR_ROWS)
    atlas, cw, chh = build_atlas(pygame)
    scene = Scene(M, cw, chh)
    size = (COLS * cw, ROWS * chh)
    screen = pygame.display.set_mode(size)
    pygame.display.set_caption("Drvo = QR   |   Space / levi klik = pogled odozgo   P = pauza   R = ispocetka")

    def render(t, prog, ang):
        gi, gc = scene.frame(t, ang, prog)
        return compose(atlas, gi, gc)

    if args.shot:
        shots = sorted((float(s), f) for s, f in args.shot)
        cyc, tt, clicks = Cycle(), 0.0, sorted(args.klik)
        for sec, fname in shots:
            while tt < sec:
                tt = min(tt + 1 / FPS, sec)
                while clicks and clicks[0] <= tt:
                    cyc.poke(clicks.pop(0))
                cyc.update(tt)
            t0 = time.time()
            img = render(sec, cyc.prog(sec), cyc.angle(sec))
            ms = (time.time() - t0) * 1000
            pygame.image.save(pygame.surfarray.make_surface(img.swapaxes(0, 1)), fname)
            print("t=%.1fs  stanje=%s  modul=%dx%d  ivica=%d  %.0f ms/kadar -> %s"
                  % (sec, cyc.state, scene.mw, scene.mh, scene.q, ms, fname))
        return

    clock = pygame.time.Clock()
    cyc, t, paused = Cycle(), 0.0, False
    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_p:
                    paused = not paused
                elif ev.key == pygame.K_SPACE:
                    cyc.poke(t)
                elif ev.key == pygame.K_r:
                    cyc, t = Cycle(), 0.0
                elif ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    cyc.poke(t)
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                cyc.poke(t)
        if not paused:
            t += dt
        cyc.update(t)
        img = render(t, cyc.prog(t), cyc.angle(t))
        pygame.surfarray.blit_array(screen, img.swapaxes(0, 1))
        pygame.display.flip()
    pygame.quit()


if __name__ == "__main__":
    main()