"""The cast and props, drawn with clay.py."""
import numpy as np
from clay import hexc

C = {k: hexc(v) for k, v in dict(
    coat="#f0b92c", coatd="#d79a1c", skin="#eaa57e", nose="#e07f6a", white="#f4efe4",
    pupil="#1d1a1c", mouth="#5a1f1f", tache="#cfc7bb", boat="#c9442b", boatd="#8f2c1e",
    rod="#6b4a2e", reel="#8a8f96", line="#2a2626", bob_r="#e0332c", bob_w="#f3efe6",
    fish="#2f9c8c", belly="#dfe9a4", fin="#e7883a", splash="#a9d8f0",
    gull="#f3f2ee", gullw="#9aa5b1", gullk="#2b2b2e", beak="#f2b234", leg="#e8915a",
    boot="#6b4a32", sole="#2b2420", bread="#e2b878", lettuce="#7cbf4a", ham="#e48f8f",
    oar="#a8784a", lantern="#ffd36b", lamp="#3a3f46",
).items()}

FISH_KINDS = {
    "hero": (1.3, "#2f9c8c", "#dfe9a4", "#e7883a"),
    "tiny": (0.55, "#b9c8cf", "#f0e6c8", "#e5873a"),
    "big": (4.4, "#3b5a52", "#8fa98e", "#516f60"),
}


def sm(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def ramp(t, a, b):
    return sm((t - a) / (b - a))


def rot(p, c, a):
    ca, sa = np.cos(a), np.sin(a)
    x, y = p[0] - c[0], p[1] - c[1]
    return np.array([c[0] + x * ca - y * sa, c[1] + x * sa + y * ca])


def ik(sh, hand, l1, l2, bend=1):
    d = hand - sh
    dist = np.clip(np.linalg.norm(d), 1e-3, l1 + l2 - 1e-3)
    a = np.arccos(np.clip((l1 ** 2 + dist ** 2 - l2 ** 2) / (2 * l1 * dist), -1, 1))
    base = np.arctan2(d[1], d[0])
    ang = base + bend * a
    return sh + l1 * np.array([np.cos(ang), np.sin(ang)])


def bezier(p0, p1, p2, n=10):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.asarray(p0) + 2 * (1 - t) * t * np.asarray(p1) + t ** 2 * np.asarray(p2)


HIP = np.array([800.0, 690.0])
PIVOT = np.array([790.0, 745.0])
OARLOCK = np.array([905.0, 690.0])

DEFAULT_POSE = dict(
    bx=0.0, by=0.0, bob=0.0, roll=0.0, lean=0.0, head=0.0, lid=0.1, gx=0.9, gy=0.25,
    mouth_o=0.0, grit=0.0, grin=0.0, frown=0.0, red=0.0, sweat=0.0, wet=0.0,
    rod="held", rod_a=-0.62, rod_bend=0.03, arms="rod", row=0.0,
    hnx=900.0, hny=600.0, hfx=930.0, hfy=590.0,
    hat="head", hat_sq=0.0, hat_tilt=0.0, hat_dx=0.0, hat_dy=0.0, hat_rot=0.0,
    item=None, brow=0.0, cheeks=0.0, visible=1.0, sink=0.0,
)


class Rig:
    def __init__(self, P):
        self.P = P

    def boat(self, p):
        p = rot(np.asarray(p, float), PIVOT, self.P["roll"])
        return p + np.array([self.P["bx"], self.P["bob"] + self.P["by"]])

    def body(self, p):
        p = np.asarray(p, float) + np.array([0, self.P["sink"]])
        return self.boat(rot(p, HIP, self.P["lean"]))

    def headf(self, p):
        return self.body(rot(np.asarray(p, float), np.array([805.0, 525.0]), self.P["head"]))

    def hat_top(self):
        return self.headf([812.0, 372.0])

    def rod(self):
        P = self.P
        if P["rod"] == "held":
            butt = self.body([872.0, 655.0])
            a = P["rod_a"] + P["roll"]
        else:
            butt = self.boat([968.0, 703.0])
            a = -1.0 + P["roll"]
        d = np.array([np.cos(a), np.sin(a)])
        perp = np.array([-d[1], d[0]])
        s = np.linspace(0, 1, 12)[:, None]
        sign = 1 if np.cos(a) >= 0 else -1
        return butt + s * 470.0 * d + (s ** 2) * P["rod_bend"] * 470.0 * perp * sign

    def oar(self):
        """Rowing stroke: the blade sweeps forward deep in the water (drive), then back, lifted (recovery)."""
        ph = self.P["row"] * 2 * np.pi
        piv = self.boat(OARLOCK)
        bxo = -120 * np.cos(ph)
        byo = 70 + 95 * max(np.sin(ph), 0) - 25 * max(-np.sin(ph), 0)
        blade = piv + np.array([bxo, byo])
        handle = piv - (blade - piv) * 0.42
        return handle, piv, blade

    def hands(self):
        P = self.P
        if P["arms"] == "rod":
            rp = self.rod()
            a = P["rod_a"] + P["roll"]
            d = np.array([np.cos(a), np.sin(a)])
            return rp[0] + d * 40, rp[0] + d * 105
        if P["arms"] == "oars":
            hn = self.oar()[0]
            return hn, hn + np.array([22, -8])
        return self.body([P["hnx"], P["hny"]]), self.body([P["hfx"], P["hfy"]])


def draw_boat_back(F, R, P, wl, lantern=0.0):
    """Parts of the boat behind the man: the far oar and the lantern pole."""
    if lantern > 0:
        pole0, pole1 = R.boat([585, 690]), R.boat([565, 560])
        F.capsule(pole0, pole1, 4, -30, C["lamp"], seed=91)
        lp = R.boat([560, 585])
        F.capsule(R.boat([565, 562]), lp + [0, -18], 1.5, -25, C["lamp"], flat=True, bump=0)
        F.sphere(lp, 15, -20, C["lantern"] * (0.5 + 0.8 * lantern), emit=lantern, recv=0, bump=0.2, thick=-1)
        F.ellipsoid(lp + [0, -16], 12, 5, -18, 6, C["lamp"], seed=92)
        F.glows.append((lp[0], lp[1], 120, np.array([0.40, 0.26, 0.08]) * lantern))
        F.glows.append((lp[0], lp[1], 30, np.array([0.6, 0.45, 0.2]) * lantern))


def draw_boat(F, R, P, wl):
    roll = P["roll"]
    hull_c = R.boat([790, 728])
    gl = R.boat([545, 688]), R.boat([1035, 688])

    def gun_line(x):
        k = (x - gl[0][0]) / (gl[1][0] - gl[0][0])
        return gl[0][1] + k * (gl[1][1] - gl[0][1])
    hull_clip = lambda x: wl(x) + 34
    F.ellipsoid(hull_c, 262, 112, 15, 80, C["boat"], rot=roll, spec=0.3, seed=11,
                clip=hull_clip, recv=1.0, clip_top=gun_line)
    F.chain([R.boat([560, 688]), R.boat([700, 694]), R.boat([880, 694]), R.boat([1020, 688])],
            12, 12, 72, C["boatd"], seed=12)
    for yy in (722, 752):
        F.chain([R.boat([575, yy - 8]), R.boat([790, yy + 3]), R.boat([1005, yy - 8])], 3.5, 3.5, 90,
                C["boatd"], clip=hull_clip, seed=13)
    # name painted on the bow: a little clay fish badge
    F.ellipsoid(R.boat([955, 712]), 15, 7, 92, 5, C["white"], rot=roll, seed=14, bump=0.4)


def draw_oar(F, R, P, wl):
    hn, piv, blade = R.oar()
    F.sphere(piv, 7, 98, C["lamp"], seed=93)
    F.capsule(hn, blade, 5, 140, C["oar"], seed=94, clip=lambda x: wl(x) + 4, thick=12)
    d = (blade - piv) / (np.linalg.norm(blade - piv) + 1e-6)
    F.ellipsoid(blade + d * 20, 34, 11, 135, 8, C["oar"], rot=np.arctan2(d[1], d[0]), seed=95,
                clip=lambda x: wl(x) + 4, thick=14)


def draw_rod(F, R, P, line, wl):
    rp = R.rod()
    F.chain(list(rp), 7.5, 2.6, 150, C["rod"], spec=0.5, seed=21, thick=14)
    reel = rp[0] + (rp[1] - rp[0]) * 0.6 + np.array([0, 14])
    F.sphere(reel, 13, 150, C["reel"], spec=0.7, seed=22)
    tip = rp[-1]
    if line is None:
        return tip
    kind = line.get("kind", "to")
    if kind == "to":
        to = np.asarray(line["to"], float)
        mid = (tip + to) / 2 + np.array([line.get("sx", 0.0), line.get("sag", 40.0)])
        pts = bezier(tip, mid, to, 10)
        clip = (lambda x: wl(x) + 2) if line.get("under") else None
    else:  # a broken end dangling from the tip
        ln = line.get("len", 60)
        pts = bezier(tip, tip + np.array([8, ln * 0.6]), tip + np.array([-4 + 6 * np.sin(line.get("t", 0) * 3), ln]), 6)
        clip = None
    F.chain(list(pts), 1.6, 1.6, line.get("z", 200), C["line"], bump=0, spec=0, flat=True, thick=4, clip=clip)
    return tip


def draw_man(F, R, P, t, j):
    hb, hf = R.body, R.headf
    wet = P["wet"]
    coat = C["coat"] * (1 - 0.22 * wet)
    coatd = C["coatd"] * (1 - 0.22 * wet)
    skin = C["skin"] * (1 - P["red"]) + hexc("#e2584a") * P["red"]
    F.ellipsoid(hb([800, 618]) + j(), 74, 96, 0, 58, coat, rot=P["lean"] + P["roll"], seed=1, spec=0.35 + 0.3 * wet)
    for yy in (585, 625):
        F.sphere(hb([858, yy]), 5, 50, coatd, seed=2)
    near_hand, far_hand = R.hands()
    sh_f = hb([785, 560])
    el_f = ik(sh_f, far_hand, 62, 66, bend=1)
    F.chain([sh_f, el_f, far_hand], 17, 15, -40, coatd, seed=3)
    F.sphere(far_hand, 16, 130, C["skin"], seed=4)

    hc = hf([815, 468]) + j() * 0.5
    ha = P["lean"] + P["roll"] + P["head"]
    F.ellipsoid(hc, 62, 64, 30, 62, skin, rot=ha, seed=5, spec=0.3 + 0.3 * wet)
    F.ellipsoid(hf([772, 476]), 13, 19, 60, 12, skin, rot=ha, seed=6)
    for (hx, hy, a, b) in ((768, 448, 12, 18), (786, 432, 13, 12)):       # grey hair round the back
        F.ellipsoid(hf([hx, hy]), a, b, 70, 10, C["tache"], rot=ha, seed=29, bump=1.6)
    gx, gy = P["gx"], P["gy"]
    for (ex, ey, er, zz) in ((833, 454, 16, 72), (866, 452, 13.5, 64)):
        ec = hf([ex, ey])
        F.sphere(ec, er, zz, C["white"], spec=0.8, seed=7, bump=0.2)
        pc = ec + np.array([gx, gy]) * er * 0.45
        F.sphere(pc, er * 0.45, zz + er * 0.75, C["pupil"], spec=1.0, bump=0.1)
        lid = P["lid"]
        if lid > 0.02:
            lc = ec + np.array([0, -er * 2 * (1 - lid)]) @ np.array([[np.cos(ha), np.sin(ha)], [-np.sin(ha), np.cos(ha)]])
            F.ellipsoid(lc, er * 1.15, er * 1.05, zz + 2, er * 1.1, skin, rot=ha, seed=8)
    brow_up = 6 * P["mouth_o"] - 5 * P["grit"] + 6 * P["brow"]
    angry = P["red"] * 0.6 + P["grit"] * 0.3
    for (bx, by) in ((834, 432), (866, 431)):
        bc = hf([bx, by - brow_up])
        F.ellipsoid(bc, 13, 4.5, 96, 6, C["tache"], rot=ha - 0.15 + angry - 0.25 * P["frown"], seed=9)
    F.sphere(hf([878, 478]), 25, 78, C["nose"] * (1 - P["red"] * 0.3) + hexc("#d8443a") * P["red"] * 0.3,
             seed=10, spec=0.45)
    mo, gr, gn = P["mouth_o"], P["grit"], P["grin"]
    mc = hf([862, 516])
    if mo > 0.05:
        F.ellipsoid(mc + [0, 4], 9 * mo + 3, 12 * mo + 2, 72, 5, C["mouth"], rot=ha, seed=14, spec=0.1, bump=0.2)
    elif gr > 0.05:
        F.ellipsoid(mc, 21, 3.5 * gr + 1, 74, 4, C["white"], rot=ha, seed=15, spec=0.4, bump=0.2)
        F.ellipsoid(mc, 23, 6 * gr + 1.5, 70, 4, C["mouth"], rot=ha, seed=15)
        F.capsule(hf([846, 516]), hf([878, 516]), 0.9, 79, C["mouth"], bump=0, flat=True)
    else:
        w = 12 + 12 * gn
        curve = 2 + 11 * gn - 9 * P["frown"]
        us = np.linspace(-1, 1, 9)
        arc = lambda dy, ww: [hf([862 + ww * u, 518 + dy - curve * u * u + (curve if curve < 0 else 0)]) for u in us]
        if gn > 0.05:
            F.chain(arc(2 + 3 * gn, w), 3 + 3 * gn, 3 + 3 * gn, 72, C["mouth"], seed=16, bump=0.2)
            F.chain(arc(-1, w * 0.78), 1 + 3.2 * gn, 1 + 3.2 * gn, 75, C["white"], seed=26, bump=0.2, spec=0.5)
        else:
            F.chain(arc(0, w), 3.5, 3.5, 74, C["mouth"], seed=16, bump=0.2)
    ck = max(gn, P["cheeks"])
    if ck > 0.05:
        for (cx_, cy_, cr) in ((832, 494, 15), (884, 500, 11)):
            F.sphere(hf([cx_, cy_ - 4 * ck]), cr * ck, 76, C["nose"] * 0.5 + C["skin"] * 0.5, seed=27)
    F.ellipsoid(hf([856, 500]), 22, 8, 86, 9, C["tache"], rot=ha + 0.15, seed=17)
    F.ellipsoid(hf([882, 500]), 16, 7, 84, 8, C["tache"], rot=ha - 0.25, seed=18)
    if P["sweat"] > 0.05:
        for (sx, sy, ph) in ((852, 440, 0.0), (800, 445, 0.5)):
            k = (t * 1.3 + ph) % 1.0
            F.ellipsoid(hf([sx, sy + 40 * k]), 4 * P["sweat"], 6 * P["sweat"], 100, 4, C["splash"], spec=1.0,
                        seed=30, bump=0.2, thick=-1)

    # hat
    if P["hat"] == "head":
        sq = P["hat_sq"]
        hrot = ha + P["hat_tilt"]
        hp = lambda p: rot(hf(p), hf([812, 425]), P["hat_tilt"]) + np.array([P["hat_dx"], P["hat_dy"]])
        F.ellipsoid(hp([810, 410 + 14 * sq]), 60 * (1 + 0.3 * sq), 42 * (1 - sq), 40, 52, coat, rot=hrot, seed=19, spec=0.45)
        F.ellipsoid(hp([815, 428]), 96, 13, 70, 30, coat, rot=hrot - 0.12, seed=20, spec=0.45)
        F.ellipsoid(hp([808, 428]), 92, 9, 72, 26, coatd, rot=hrot - 0.12, seed=20, spec=0.2)

    sh_n = hb([828, 565])
    el_n = ik(sh_n, near_hand, 62, 66, bend=1)
    F.chain([sh_n, el_n, near_hand], 19, 16, 105, coat, seed=24, spec=0.35)
    F.sphere(near_hand, 17, 150, C["skin"], seed=25)

    if P["hat"] == "hand":
        # held by the brim, crown up, like an umbrella or a fan
        hr = P["hat_rot"]
        c = near_hand + rot(np.array([0.0, -28.0]), np.zeros(2), hr)
        F.ellipsoid(c + rot(np.array([0.0, -16.0]), np.zeros(2), hr), 60, 42, 150, 52, coat, rot=hr, seed=19, spec=0.45)
        F.ellipsoid(c, 96, 13, 175, 30, coat, rot=hr, seed=20, spec=0.45)
        F.sphere(near_hand, 17, 205, C["skin"], seed=25)
    if P["item"]:
        draw_item(F, P["item"], near_hand + np.array([4, -14]), t)


def draw_item(F, item, p, t, z=230, ang=0.0):
    if item == "sandwich":
        draw_sandwich(F, p, ang, z)
    elif item == "sandwich_bitten":
        draw_sandwich(F, p, ang, z, bitten=True)
    elif item in ("tiny", "hero"):
        draw_fish(F, dict(c=p + np.array([0, -10]), ang=-np.pi / 2 + 0.15 * np.sin(t * 9), flap=0.4 * np.sin(t * 25)),
                  kind=item, z=z)


def draw_sandwich(F, p, ang, z, bitten=False):
    p = np.asarray(p, float)
    for (dy, a, b, col, dz) in ((6, 26, 8, "bread", 0), (0, 28, 4, "lettuce", 6), (-3, 25, 4, "ham", 8),
                                (-9, 26, 9, "bread", 12)):
        F.ellipsoid(p + rot(np.array([0.0, dy]), np.zeros(2), ang), a, b, z + dz, 10, C[col], rot=ang,
                    seed=80 + dz, spec=0.15)
    if bitten:
        F.sphere(p + rot(np.array([24.0, -3.0]), np.zeros(2), ang), 11, z + 30, C["sole"] * 0 + np.array([0, 0, 0]),
                 thick=-1, opacity=0.0)


def draw_fish(F, fs, kind="hero", z=230):
    S, body, belly, fin = FISH_KINDS[kind]
    body, belly, fin = hexc(body), hexc(belly), hexc(fin)
    c, a = np.asarray(fs["c"], float), fs["ang"]
    clip = fs.get("clip")
    d = np.array([np.cos(a), np.sin(a)])
    pp = np.array([-d[1], d[0]])
    sq = fs.get("squash", 0.0)
    nc = dict(thick=-1, clip=clip, opacity=fs.get("opacity", 1.0))
    back = c - d * 40 * S
    fl = fs.get("flap", 0.0)
    for side in (-1, 1):
        ta = a + np.pi + side * 0.55 + fl
        tc = back + 16 * S * np.array([np.cos(ta), np.sin(ta)])
        F.ellipsoid(tc, 20 * S, 9 * S, z - 10, 8 * S, fin, rot=ta, seed=70 + side, spec=0.4, **nc)
    F.ellipsoid(c + pp * -14 * S, 14 * S, 7 * S, z - 5, 6 * S, fin, rot=a + 0.4, seed=73, **nc)
    F.ellipsoid(c, 46 * S * (1 + sq), 21 * S * (1 - sq), z, 22 * S, body, rot=a, color2=belly, split=0.25,
                seed=74, spec=0.8, **nc)
    e = c + d * 24 * S - pp * 6 * S
    F.sphere(e, 7 * S, z + 16 * S, C["white"], spec=0.9, bump=0.1, **nc)
    F.sphere(e + d * 2.5 * S / 1.3, 3.8 * S, z + 23 * S, C["pupil"], spec=1.0, bump=0.1, **nc)
    F.ellipsoid(c + d * 2 * S + pp * 6 * S, 10 * S, 5 * S, z + 10 * S, 6 * S, fin, rot=a + 0.6, seed=75, **nc)
    return c + d * 44 * S


def draw_boot(F, top, swing, z=230, drip_t=None):
    """A sodden old boot hanging by its heel loop from the line at `top`."""
    top = np.asarray(top, float)
    R = lambda v: top + rot(np.asarray(v, float), np.zeros(2), swing)
    F.capsule(R([0, 6]), R([0, 62]), 17, z, C["boot"], seed=81, thick=-1)
    F.ellipsoid(R([22, 72]), 34, 16, z + 4, 16, C["boot"], rot=swing, seed=82, thick=-1)
    F.capsule(R([-14, 88]), R([52, 86]), 5, z + 12, C["sole"], seed=83, thick=-1)
    F.ellipsoid(R([0, 4]), 18, 6, z + 14, 6, C["sole"], rot=swing, seed=84, thick=-1)
    if drip_t is not None:
        for i in range(3):
            k = (drip_t * 1.6 + i / 3) % 1.0
            F.sphere(R([30 - i * 14, 92]) + np.array([0, 70 * k * k]), 4, z + 20, C["splash"], spec=1.0, thick=-1)


def draw_gull(F, G, t):
    """G: x, y, face (+1 right / -1 left), mode 'stand'|'fly', flap (radians), beak (0..1), lid, puff,
    tilt (head), wet, item, z, rot (body)."""
    c = np.array([G["x"], G["y"]], float)
    f = G.get("face", 1)
    z = G.get("z", 170)
    puff = G.get("puff", 0.0)
    wet = G.get("wet", 0.0)
    body = C["gull"] * (1 - 0.25 * wet)
    wing = C["gullw"] * (1 - 0.2 * wet)
    br = G.get("rot", 0.0) * f
    L = lambda dx, dy: c + rot(np.array([dx * f, dy]), np.zeros(2), br)
    sc = 1 + 0.25 * puff
    nc = dict(thick=-1)
    # legs
    if G.get("mode", "stand") == "stand":
        for (lx, z_) in ((-4, -8), (6, 6)):
            F.capsule(L(lx, 14), L(lx + 2, 36), 2.6, z + z_, C["leg"], seed=50, **nc)
            F.ellipsoid(L(lx + 6 * 1, 37), 8, 3, z + z_ + 2, 3, C["leg"], seed=51, **nc)
    # far wing (flying)
    mode = G.get("mode", "stand")
    if mode == "fly":
        fa = G.get("flap", 0.0)
        for side, dz, shade in ((-1, -12, 0.75), (1, 14, 1.0)):
            ang = (-np.pi / 2 + fa * side * 0 + fa) if side > 0 else (-np.pi / 2 + fa * 0.8)
            root = L(2, -6)
            dirv = np.array([np.cos(ang) * 0.35 * f, np.sin(ang)])
            dirv = dirv / np.linalg.norm(dirv)
            mid = root + dirv * 30
            tip = root + dirv * 62
            wa = np.arctan2(dirv[1], dirv[0])
            if side < 0:
                F.ellipsoid(mid, 34, 11, z + dz, 8, wing * shade, rot=wa, seed=52, **nc)
                F.ellipsoid(tip, 16, 8, z + dz + 1, 6, C["gullk"], rot=wa, seed=53, **nc)
    F.ellipsoid(L(-30, -2), 17 * sc, 7, z - 2, 6, wing, rot=br + 0.25 * f, seed=54, **nc)        # tail
    F.ellipsoid(L(-36, -3), 8, 5, z - 1, 4, C["gullk"], rot=br + 0.25 * f, seed=55, **nc)
    F.ellipsoid(c, 33 * sc, 19 * sc, z, 19 * sc, body, rot=br - 0.12 * f, seed=56, spec=0.4, **nc)
    tilt = G.get("tilt", 0.0)
    hc = L(25, -20 - 4 * puff)
    F.sphere(hc, 15 * (1 + 0.1 * puff), z + 10, body, seed=57, spec=0.4, **nc)
    ha = br + tilt * f
    H = lambda dx, dy: hc + rot(np.array([dx * f, dy]), np.zeros(2), ha)
    bo = G.get("beak", 0.0)
    F.capsule(H(11, -1), H(33, 3), 5, z + 16, C["beak"], r1=2.2, seed=58, spec=0.5, **nc)
    lo = rot(np.array([22.0 * f, 0.0]), np.zeros(2), 0.55 * bo * f)
    F.capsule(H(11, 3), H(11, 3) + rot(lo, np.zeros(2), ha), 3.5, z + 14, C["beak"] * 0.92, r1=1.8, seed=59, **nc)
    F.sphere(H(26, 5), 2.2, z + 20, hexc("#d8382c"), **nc)
    e = H(5, -5)
    F.sphere(e, 3.4, z + 22, C["gullk"], spec=1.0, bump=0.1, **nc)
    if G.get("lid", 0.0) > 0.1:
        F.ellipsoid(e + np.array([0, -6 * (1 - G["lid"])]), 4.5, 4, z + 24, 4, body, seed=60, **nc)
    # near wing
    if mode == "fly":
        fa = G.get("flap", 0.0)
        ang = -np.pi / 2 + fa
        root = L(2, -6)
        dirv = np.array([np.cos(ang) * 0.55 * f, np.sin(ang)])
        dirv = dirv / np.linalg.norm(dirv)
        mid = root + dirv * 32
        tip = root + dirv * 66
        wa = np.arctan2(dirv[1], dirv[0])
        F.ellipsoid(mid, 36, 12, z + 26, 9, wing, rot=wa, seed=61, **nc)
        F.ellipsoid(tip, 17, 8.5, z + 27, 6, C["gullk"], rot=wa, seed=62, **nc)
    else:
        F.ellipsoid(L(-6, -4), 30 * sc, 11 * sc, z + 20, 9, wing, rot=br + 0.1 * f, seed=63, spec=0.3, **nc)
        F.ellipsoid(L(-30, -4), 12, 6, z + 22, 5, C["gullk"], rot=br + 0.2 * f, seed=64, **nc)
    it = G.get("item")
    if it:
        tipp = H(30, 6)
        if it == "sandwich":
            draw_sandwich(F, tipp + np.array([6 * f, 4]), 0.3 * f, z + 30)
        elif it in ("tiny", "hero"):
            draw_fish(F, dict(c=tipp + np.array([0, 18 if it == "tiny" else 50]), ang=np.pi / 2 + 0.2 * np.sin(t * 9),
                              flap=0.3 * np.sin(t * 22)), kind=it, z=z + 30)


def draw_bobber(F, p, wl, z=50):
    p = np.asarray(p, float)
    sclip = lambda x: wl(x) + 4
    F.capsule(p + [0, -16], p + [0, -30], 2.6, z + 10, C["bob_w"], seed=31, clip=sclip)
    F.ellipsoid(p, 15, 17, z, 15, C["bob_r"], color2=C["bob_w"], split=0.05, spec=0.6, seed=32, clip=sclip)
    return p + np.array([0, -28])


def ripple(F, x, y, d, big=1.0, life=1.0, col=None):
    if 0 < d < life:
        rr = (20 + 90 * d) * big
        fade = 1 - d / life
        F.ring((x, y + 4), rr, rr * 0.2, 6 * fade + 2, 8 + 10 * fade, col if col is not None else C["splash"] * 0.6, spec=0.6)


def splash(F, x, wl, d, seed=5, scale=1.0, col=None):
    col = C["splash"] if col is None else col
    if d < 0 or d > 1.3:
        return
    srng = np.random.default_rng(seed)
    for i in range(int(22 * min(scale, 2))):
        ang = srng.uniform(-np.pi * 0.85, -np.pi * 0.15)
        sp = srng.uniform(250, 620) * scale ** 0.5
        vx, vy = np.cos(ang) * sp, np.sin(ang) * sp
        px = x + vx * d
        py = wl(x) + 5 + vy * d + 0.5 * 1500 * d * d
        r = srng.uniform(5, 12) * (1 - 0.3 * d) * scale ** 0.3
        if py < wl(px) + 8:
            F.ellipsoid((px, py), r, r * 1.25, 120, r, col, spec=0.9, seed=40 + i, bump=0.4, thick=-1,
                        rot=np.arctan2(vy + 1500 * d, vx) + np.pi / 2)
    h = np.sin(np.pi * np.clip(d / 0.75, 0, 1))
    crng = np.random.default_rng(seed + 4)
    for k in range(7):
        off = crng.uniform(-1, 1)
        px = x + off * 40 * scale * (1 + 1.5 * d)
        hh = h * crng.uniform(40, 110) * (1 - 0.5 * abs(off)) * scale
        ww = crng.uniform(10, 18) * scale ** 0.6
        if hh > 4:
            F.ellipsoid((px, wl(px) - hh / 2 + 6), ww, hh / 2 + 6, 40 + k * 3, ww, col, spec=0.8,
                        seed=60 + k, rot=off * 0.35 * (1 + d), clip=lambda xx: wl(xx) + 6, thick=-1)


# ---- clay letters ------------------------------------------------------------
_ARC = lambda cx, cy, rx, ry, a0, a1, n=8: [(cx + rx * np.cos(a), cy + ry * np.sin(a)) for a in np.linspace(a0, a1, n)]
STROKES = {
    "T": [[(0.05, 0), (0.95, 0)], [(0.5, 0), (0.5, 1)]],
    "H": [[(0.1, 0), (0.1, 1)], [(0.9, 0), (0.9, 1)], [(0.1, 0.5), (0.9, 0.5)]],
    "E": [[(0.85, 0), (0.12, 0), (0.12, 1), (0.85, 1)], [(0.12, 0.5), (0.7, 0.5)]],
    "F": [[(0.85, 0), (0.12, 0), (0.12, 1)], [(0.12, 0.5), (0.7, 0.5)]],
    "I": [[(0.5, 0), (0.5, 1)]],
    "S": [_ARC(0.5, 0.26, 0.38, 0.26, -0.15 * np.pi, -1.5 * np.pi, 10) + _ARC(0.5, 0.74, 0.38, 0.26, -0.5 * np.pi, 0.85 * np.pi, 10)],
    "R": [[(0.12, 1), (0.12, 0)] + _ARC(0.45, 0.27, 0.38, 0.27, -0.5 * np.pi, 0.5 * np.pi, 9) + [(0.12, 0.54)],
          [(0.45, 0.54), (0.9, 1)]],
    "M": [[(0.08, 1), (0.12, 0), (0.5, 0.6), (0.88, 0), (0.92, 1)]],
    "A": [[(0.06, 1), (0.5, 0), (0.94, 1)], [(0.25, 0.6), (0.75, 0.6)]],
    "N": [[(0.1, 1), (0.1, 0), (0.9, 1), (0.9, 0)]],
    "D": [[(0.12, 0), (0.12, 1)] + _ARC(0.4, 0.5, 0.5, 0.5, 0.5 * np.pi, -0.5 * np.pi, 12)[::-1][::-1] + [(0.12, 0)]],
    " ": [],
}
WIDTH = {"I": 0.35, "M": 1.1, " ": 0.5}
LETTER_COLS = ["coat", "boat", "fish", "fin", "lettuce"]


def draw_text(F, text, cx, cy, size, offsets=None, z=400):
    """offsets: per-letter (dx, dy, rot, scale) for animation."""
    widths = [WIDTH.get(ch, 0.9) * size + 0.30 * size for ch in text]
    x = cx - sum(widths) / 2
    r = 0.15 * size
    for i, ch in enumerate(text):
        w = WIDTH.get(ch, 0.9) * size
        dx, dy, ang, sc = offsets[i] if offsets is not None else (0, 0, 0, 1)
        if sc > 0.01 and ch != " ":
            col = C[LETTER_COLS[i % len(LETTER_COLS)]]
            o = np.array([x + w / 2 + dx, cy + dy])
            for st in STROKES[ch]:
                pts = [o + rot(np.array([(px - 0.5) * w, (py - 0.5) * size]) * sc, np.zeros(2), ang) for (px, py) in st]
                F.chain(pts, r * sc, r * sc, z, col, seed=100 + i, spec=0.45, bump=1.2, thick=60)
        x += widths[i]
