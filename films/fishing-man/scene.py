"""The fisherman: timeline, poses and set, drawn with clay.py.

Story: a dozing fisherman's bobber plunges, so he heaves on the rod with
everything he has -- and the fish flies out of the sea, over the boat, and
lands flopping on top of his hat. He rolls his eyes up to it and grins.
"""
import numpy as np
from clay import Frame, hexc, VW, VH

DUR = 10.0

FPS = 24

# ---- timeline (seconds); sound.py reads the same numbers -------------------
T_NOD = (0.6, 1.7)        # sleepy head nods
T_TWITCH = (2.35, 2.85)   # bobber twitches
T_PLUNGE = 3.30           # bobber pulled under
T_WAKE = 3.42             # eyes pop open
T_STRAIN0 = 3.75          # starts hauling
T_YANK = 5.45             # the big heave: fish leaves the water
T_LAND = 6.75             # fish lands on his hat
T_FLOPS = (7.25, 7.75, 8.25)
T_LOOKUP = 7.55           # eyes roll up to the fish
T_GRIN = 8.45             # grin
T_FLICK = 9.35            # last tail flick

C = {k: hexc(v) for k, v in dict(
    coat="#f0b92c", coatd="#d79a1c", skin="#eaa57e", nose="#e07f6a", white="#f4efe4",
    pupil="#1d1a1c", mouth="#5a1f1f", tache="#cfc7bb", boat="#c9442b", boatd="#8f2c1e",
    rod="#6b4a2e", reel="#8a8f96", line="#2a2626", bob_r="#e0332c", bob_w="#f3efe6",
    fish="#2f9c8c", belly="#dfe9a4", fin="#e7883a", splash="#a9d8f0",
    sea="#3a76a6", sead="#1f4a78", hill="#5d8a4a", hill2="#7aa35c", cloud="#fbefdc",
    sun="#ffe39a", boot="#3a3f46",
).items()}


# ---- small maths ------------------------------------------------------------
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
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def sea_y(x, t, base=745.0):
    return base + 5 * np.sin(x * 0.018 + t * 2.1) + 3 * np.sin(x * 0.041 - t * 1.3)


# ---- pose -----------------------------------------------------------------
BOB_X = 1460.0


def pose(t):
    P = {}
    P["bob"] = 6 * np.sin(2 * np.pi * t / 2.7) - 3 * ramp(t, T_YANK, T_YANK + 0.3) * np.exp(-max(t - T_YANK, 0) * 2) * 0
    P["roll"] = 0.022 * np.sin(2 * np.pi * t / 3.3 + 1.0)
    # the boat kicks when he heaves and when the fish lands
    P["roll"] += 0.045 * ramp(t, T_PLUNGE, T_STRAIN0 + 0.4) * (1 - ramp(t, T_YANK - 0.05, T_YANK + 0.1)) \
        * (1 + 0.15 * np.sin(t * 13))
    P["roll"] += -0.05 * np.exp(-max(t - T_YANK, 0) * 4) * (t > T_YANK)
    P["bob"] += 7 * np.exp(-max(t - T_LAND, 0) * 5) * (t > T_LAND)

    nod = 0.0
    if t < T_PLUNGE:
        nod = 0.10 + 0.10 * np.clip(np.sin(np.pi * (t - T_NOD[0]) / 0.9), 0, 1) * (t > T_NOD[0]) \
            + 0.10 * np.clip(np.sin(np.pi * (t - T_NOD[1]) / 0.8), 0, 1) * (t > T_NOD[1])
    wake = ramp(t, T_WAKE, T_WAKE + 0.12)
    strain = ramp(t, T_STRAIN0, T_STRAIN0 + 0.5) * (1 - ramp(t, T_YANK, T_YANK + 0.08))
    yank = ramp(t, T_YANK - 0.05, T_YANK + 0.18)
    settle = ramp(t, T_LAND + 0.1, T_LAND + 0.9)

    # body lean (radians, negative = back)
    tremble = 0.012 * np.sin(t * 61) * strain
    P["lean"] = 0.10 * (1 - wake) + (-0.24 - 0.10 * ramp(t, T_STRAIN0, T_YANK)) * strain + tremble \
        - 0.30 * yank * (1 - settle) - 0.06 * settle
    # head tilt (negative = looking up)
    look_fish = 0.0
    if T_YANK < t < T_LAND + 0.2:
        look_fish = -0.55 * np.sin(np.pi * np.clip((t - T_YANK) / (T_LAND - T_YANK + 0.2), 0, 1)) ** 0.7
    P["head"] = nod * (1 - wake) + 0.08 * strain + look_fish - 0.20 * ramp(t, T_LOOKUP, T_LOOKUP + 0.3)
    P["head"] += 0.10 * np.exp(-max(t - T_LAND, 0) * 7) * (t > T_LAND)   # hit on the head
    P["lid"] = 0.62 * (1 - wake) + 0.0 * wake
    P["lid"] += 0.65 * ramp(t, T_STRAIN0, T_STRAIN0 + 0.3) * (1 - ramp(t, T_YANK - 0.1, T_YANK))  # squeezed eyes
    P["lid"] += 0.25 * ramp(t, T_GRIN, T_GRIN + 0.35)   # happy squint
    # land: blink shut on impact
    P["lid"] += 0.9 * np.clip(1 - abs(t - (T_LAND + 0.06)) / 0.12, 0, 1)
    P["lid"] = min(P["lid"], 0.95)
    gx, gy = 0.55, 0.25
    if t > T_WAKE:
        gx, gy = 0.9, 0.25
    if T_YANK < t < T_LAND:
        k = (t - T_YANK) / (T_LAND - T_YANK)
        gx, gy = 0.8 - 1.3 * k, -0.8
    if t >= T_LAND:
        gx, gy = 0.2, -0.2
    lu = ramp(t, T_LOOKUP, T_LOOKUP + 0.25)
    gx, gy = gx * (1 - lu) + (-0.15) * lu, gy * (1 - lu) + (-1.0) * lu
    P["gaze"] = (gx, gy)
    # mouth: 0 neutral, O open (surprise), grit, grin
    P["mouth_o"] = ramp(t, T_WAKE, T_WAKE + 0.1) * (1 - ramp(t, T_STRAIN0 - 0.05, T_STRAIN0 + 0.1)) \
        + ramp(t, T_YANK + 0.25, T_YANK + 0.4) * (1 - ramp(t, T_LAND + 0.05, T_LAND + 0.2))
    P["grit"] = ramp(t, T_STRAIN0, T_STRAIN0 + 0.2) * (1 - ramp(t, T_YANK, T_YANK + 0.1))
    P["grin"] = ramp(t, T_GRIN, T_GRIN + 0.4)

    # rod: angle of the rod from +x (negative = raised), bend (+ = tip pulled down)
    rest_a = -0.62
    P["rod_a"] = rest_a + 0.05 * np.sin(t * 1.3) * (1 - wake) \
        + 0.22 * ramp(t, T_PLUNGE, T_PLUNGE + 0.12) * (1 - strain) * (t < T_STRAIN0 + 0.3) \
        + 0.12 * strain - 0.05 * strain * np.sin(t * 9) \
        - 1.05 * yank * (1 - settle) - 0.62 * settle
    P["rod_bend"] = 0.03 + 0.12 * ramp(t, T_PLUNGE, T_PLUNGE + 0.1) * (1 - strain) \
        + (0.40 + 0.05 * np.sin(t * 11)) * strain \
        - 0.10 * np.exp(-max(t - T_YANK, 0) * 5) * np.sin(max(t - T_YANK, 0) * 30) * (t > T_YANK) \
        + 0.10 * settle
    return P


def fish_state(t, land_pt):
    """None when hidden; else dict(c, ang, flap)."""
    if t < T_YANK - 0.02:
        return None
    start = np.array([BOB_X - 10, 770.0])
    if t < T_LAND:
        k = (t - T_YANK) / (T_LAND - T_YANK)
        k = np.clip(k, 0, 1)
        x = start[0] + (land_pt[0] - start[0]) * k
        apex = 175.0
        # parabola through start (k=0), apex, land (k=1)
        y0, y1 = start[1], land_pt[1]
        # y = A k^2 + B k + y0 with vertex at apex
        # choose vertex position kv so that it reaches apex
        kv = 0.45
        A = (y1 - y0 - (apex - y0) / kv * 1) / (1 - 2 * kv) if False else None
        y = (1 - k) ** 2 * y0 + 2 * (1 - k) * k * (2 * apex - (y0 + y1) / 2) + k ** 2 * y1
        ang = -np.pi / 2 + k * 2 * np.pi * 1.0 + np.pi / 2 * k   # spins a turn and a quarter
        flap = 0.5 * np.sin(t * 40)
        return dict(c=np.array([x, y]), ang=ang, flap=flap, s=1.0)
    # on the hat
    dt = t - T_LAND
    c = land_pt.copy()
    ang = np.pi + 0.15                       # head towards the left, lying on its side
    hop = 0.0
    flap = 0.25 * np.sin(dt * 8)
    for tf in T_FLOPS + (T_FLICK,):
        d = t - tf
        if 0 < d < 0.4:
            hop += 22 * np.sin(np.pi * d / 0.4) * (0.5 if tf == T_FLICK else 1)
            ang += 0.35 * np.sin(np.pi * d / 0.4) * (1 if tf in (T_FLOPS[0], T_FLOPS[2]) else -1)
            flap += 0.9 * np.sin(d * 45)
    squash = np.exp(-dt * 9) * 0.25
    c = c - np.array([0, hop])
    return dict(c=c, ang=ang, flap=flap, s=1.0, squash=squash)


# ---- the man and his boat --------------------------------------------------
HIP = np.array([800.0, 690.0])
PIVOT = np.array([790.0, 745.0])


class Rig:
    def __init__(self, P, t):
        self.P, self.t = P, t

    def boat(self, p):
        p = rot(np.asarray(p, float), PIVOT, self.P["roll"])
        return p + np.array([0, self.P["bob"]])

    def body(self, p):
        return self.boat(rot(np.asarray(p, float), HIP, self.P["lean"]))

    def head_c(self):
        return np.array([815.0, 468.0])

    def headf(self, p):
        return self.body(rot(np.asarray(p, float), np.array([805.0, 525.0]), self.P["head"]))

    def hat_top(self):
        return self.headf([812.0, 372.0])

    def rod(self):
        P = self.P
        butt = self.body([872.0, 655.0])
        a = P["rod_a"] + P["roll"]
        d = np.array([np.cos(a), np.sin(a)])
        perp = np.array([-d[1], d[0]])
        Lr = 470.0
        n = 12
        s = np.linspace(0, 1, n)[:, None]
        sign = 1 if np.cos(a) >= 0 else -1
        pts = butt + s * Lr * d + (s ** 2) * P["rod_bend"] * Lr * perp * sign
        return pts


def draw(F: Frame, t, rng):
    P = pose(t)
    R = Rig(P, t)
    j = lambda: rng.normal(0, 0.6, 2)     # stop-motion placement wobble

    # ---- backdrop -----------------------------------------------------------
    top, bot = hexc("#86b4d8"), hexc("#f7cf9a")

    def sky(x, y):
        k = np.clip(y / 620.0, 0, 1)[..., None] ** 1.3
        return top * (1 - k) + bot * k
    F.backdrop(sky)
    F.sphere((1560, 470), 70, -4800, C["sun"], emit=1.0, recv=0, bump=0.3, spec=0)
    for (cx, cy, sc, sd) in ((380, 170, 1.0, 1), (1180, 120, 0.8, 2), (1700, 260, 0.65, 3)):
        for (ox, oy, a, b) in ((-70, 10, 70, 38), (0, -18, 80, 55), (75, 6, 66, 40), (10, 22, 110, 30)):
            F.ellipsoid((cx + ox * sc, cy + oy * sc), a * sc, b * sc, -3000, 30 * sc, C["cloud"],
                        recv=0.0, spec=0.05, seed=sd, bump=1.4)
    clip_h = lambda x: 600.0 + 0 * x
    for (cx, a, b, col, z) in ((150, 260, 70, "hill2", -2600), (420, 300, 95, "hill", -2500),
                               (1850, 280, 80, "hill", -2500), (1620, 200, 55, "hill2", -2550)):
        F.ellipsoid((cx, 600), a, b, z, 40, C[col], clip=clip_h, recv=0.0, spec=0.05, seed=cx)

    # ---- sea ------------------------------------------------------------
    def sea_z(x, y):
        k = (y - 600) / 480.0
        per = 30 + 60 * k
        ph = 2 * np.pi * (y - 600) / per + 1.5 * np.sin(x * 0.007 + t * 1.4 + y * 0.031) \
            + 0.5 * np.sin(x * 0.019 - t * 0.9)
        ridge = (0.5 + 0.5 * np.cos(ph)) ** 0.7
        return (y - 745) * 0.45 + (5 + 12 * k) * ridge

    def sea_c(x, y):
        k = np.clip((y - 600) / 480.0, 0, 1)[..., None]
        return C["sea"] * (1 - k) + C["sead"] * k
    F.field(600, VH, sea_z, sea_c, spec=0.35)

    wl = lambda x: sea_y(x, t)

    # ---- boat ----------------------------------------------------------
    hull_c = R.boat([790, 728]) + j()
    gun_y = lambda x: R.boat([x, 703])[1] + (x - 790) * 0  # approx
    roll = P["roll"]
    def hull_clip(x):
        # hidden above the gunwale line and below the sea
        return wl(x) + 34
    # draw hull as an ellipsoid clipped above by the gunwale (use the mirrored trick: clip only bottom)
    gl = R.boat([545, 688]), R.boat([1035, 688])

    def gun_line(x):
        k = (x - gl[0][0]) / (gl[1][0] - gl[0][0])
        return gl[0][1] + k * (gl[1][1] - gl[0][1])
    # ---- the man (drawn first where behind hull) ---------------------------
    draw_man(F, R, P, t, j)

    # hull body: only below gunwale and above sea
    F.ellipsoid(hull_c, 262, 112, 15, 80, C["boat"], rot=roll, spec=0.3, seed=11,
                clip=lambda x: hull_clip(x), recv=1.0, clip_top=gun_line)
    # mask out the part above the gunwale by redrawing nothing: emulate with a gunwale rim
    F.chain([R.boat([560, 688]), R.boat([700, 694]), R.boat([880, 694]), R.boat([1020, 688])],
            12, 12, 72, C["boatd"], seed=12)
    # planks
    for yy in (722, 752):
        F.chain([R.boat([575, yy - 8]), R.boat([790, yy + 3]), R.boat([1005, yy - 8])], 3.5, 3.5, 90,
                C["boatd"], clip=hull_clip, seed=13)

    # ---- rod, reel, line ---------------------------------------------------
    rp = R.rod() + j() * 0.5
    F.chain(list(rp), 7.5, 2.6, 150, C["rod"], spec=0.5, seed=21, thick=14)
    reel = rp[0] + (rp[1] - rp[0]) * 0.6 + np.array([0, 14])
    F.sphere(reel, 13, 150, C["reel"], spec=0.7, seed=22)
    tip = rp[-1]

    land_pt = land_point()
    fs = fish_state(t, land_pt)
    bob_y = None
    if t < T_YANK:
        tw = 0.0
        for tt in T_TWITCH:
            d = t - tt
            if 0 < d < 0.22:
                tw += 9 * np.sin(np.pi * d / 0.22)
        under = ramp(t, T_PLUNGE, T_PLUNGE + 0.12) * 46
        bob_y = wl(BOB_X) - 6 + tw + under
        bob = np.array([BOB_X, bob_y])
        sclip = lambda x: wl(x) + 4
        F.capsule(bob + [0, -16], bob + [0, -30], 2.6, 60, C["bob_w"], seed=31, clip=sclip)
        F.ellipsoid(bob, 15, 17, 50, 15, C["bob_r"], color2=C["bob_w"], split=0.05, spec=0.6,
                    seed=32, clip=sclip)
        if t < T_PLUNGE + 0.02:
            pts = bezier(tip, (tip + bob) / 2 + np.array([20, 60]), bob + [0, -28])
        else:
            entry = np.array([BOB_X - 25 * strain_amt(t), wl(BOB_X)])
            pts = bezier(tip, (tip + entry) / 2, entry, 6)
        F.chain(list(pts), 1.6, 1.6, 160, C["line"], bump=0, spec=0, flat=True, thick=4,
                clip=(lambda x: wl(x) + 2) if t >= T_PLUNGE else None)
    # ripples
    for (t0, x0, big) in ((T_TWITCH[0], BOB_X, 0.5), (T_TWITCH[1], BOB_X, 0.5), (T_PLUNGE, BOB_X, 1.0),
                          (T_YANK, BOB_X - 10, 1.6)):
        d = t - t0
        life = 1.0 if big < 1.5 else 0.8
        if 0 < d < life:
            rr = (20 + 90 * d) * big
            fade = 1 - d / life
            F.ring((x0, wl(x0) + 4), rr, rr * 0.2, 6 * fade + 2, 8 + 10 * fade, C["sea"] * 0.6 + C["splash"] * 0.4, spec=0.6)
    # splash
    if T_YANK <= t < T_YANK + 1.3:
        srng = np.random.default_rng(5)
        d = t - T_YANK
        for i in range(22):
            ang = srng.uniform(-np.pi * 0.85, -np.pi * 0.15)
            sp = srng.uniform(250, 620)
            vx, vy = np.cos(ang) * sp, np.sin(ang) * sp
            x = BOB_X - 10 + vx * d
            y = 750 + vy * d + 0.5 * 1500 * d * d
            r = srng.uniform(5, 12) * (1 - 0.3 * d)
            if y < wl(x) + 8:
                F.ellipsoid((x, y), r, r * 1.25, 120, r, C["splash"], spec=0.9, seed=40 + i, bump=0.4, thick=2 * r,
                            rot=np.arctan2(vy + 1500 * d, vx) + np.pi / 2)
        # the crown: irregular lumps of clay water thrown up round the hole
        h = np.sin(np.pi * np.clip(d / 0.75, 0, 1))
        crng = np.random.default_rng(9)
        for k in range(7):
            off = crng.uniform(-1, 1)
            x = BOB_X - 10 + off * 40 * (1 + 1.5 * d)
            hh = h * crng.uniform(40, 110) * (1 - 0.5 * abs(off))
            ww = crng.uniform(10, 18)
            if hh > 4:
                F.ellipsoid((x, wl(x) - hh / 2 + 6), ww, hh / 2 + 6, 40 + k * 3, ww, C["splash"], spec=0.8,
                            seed=60 + k, rot=off * 0.35 * (1 + d), clip=lambda xx: wl(xx) + 6)
    if fs is not None:
        draw_fish(F, fs, t)
        mouth = fs["c"] + 57 * np.array([np.cos(fs["ang"]), np.sin(fs["ang"])])
        if t < T_LAND:
            mid = (tip + mouth) / 2 + np.array([0, 40])
            pts = bezier(tip, mid, mouth, 10)
        else:
            mid = (tip + mouth) / 2 + np.array([10, 90])
            pts = bezier(tip, mid, mouth, 8)
        F.chain(list(pts), 1.6, 1.6, 200, C["line"], bump=0, spec=0, flat=True)
    return P


def strain_amt(t):
    return ramp(t, T_STRAIN0, T_STRAIN0 + 0.5) * (1 - ramp(t, T_YANK, T_YANK + 0.08))


_LAND = None


def land_point():
    global _LAND
    if _LAND is None:
        R = Rig(pose(T_LAND), T_LAND)
        _LAND = R.hat_top() + np.array([0, -6])
    return _LAND


def draw_man(F, R, P, t, j):
    hb = R.body
    hf = R.headf
    # torso (inside the boat, behind the hull front)
    F.ellipsoid(hb([800, 618]) + j(), 74, 96, 0, 58, C["coat"], rot=P["lean"] + P["roll"], seed=1, spec=0.35)
    # buttons
    for yy in (585, 625):
        F.sphere(hb([858, yy]), 5, 50, C["coatd"], seed=2)
    rp = R.rod()
    a = P["rod_a"] + P["roll"]
    d = np.array([np.cos(a), np.sin(a)])
    near_hand = rp[0] + d * 40
    far_hand = rp[0] + d * 105
    # far arm (behind)
    sh_f = hb([785, 560])
    el_f = ik(sh_f, far_hand, 62, 66, bend=1)
    F.chain([sh_f, el_f, far_hand], 17, 15, -40, C["coatd"], seed=3)
    F.sphere(far_hand, 16, 130, C["skin"], seed=4)

    # head
    hc = hf([815, 468]) + j() * 0.5
    ha = P["lean"] + P["roll"] + P["head"]
    F.ellipsoid(hc, 62, 64, 30, 62, C["skin"], rot=ha, seed=5, spec=0.3)
    F.ellipsoid(hf([772, 476]), 13, 19, 60, 12, C["skin"], rot=ha, seed=6)       # ear
    # eyes
    gx, gy = P["gaze"]
    for (ex, ey, er, zz) in ((833, 454, 16, 72), (866, 452, 13.5, 64)):
        ec = hf([ex, ey])
        F.sphere(ec, er, zz, C["white"], spec=0.8, seed=7, bump=0.2)
        pc = ec + np.array([gx, gy]) * er * 0.45
        F.sphere(pc, er * 0.45, zz + er * 0.75, C["pupil"], spec=1.0, bump=0.1)
        lid = P["lid"]
        if lid > 0.02:
            # upper lid: a skin cap that slides down over the eye
            lc = ec + np.array([0, -er * 2 * (1 - lid)]) @ np.array([[np.cos(ha), np.sin(ha)], [-np.sin(ha), np.cos(ha)]])
            F.ellipsoid(lc, er * 1.15, er * 1.05, zz + 2, er * 1.1, C["skin"], rot=ha, seed=8,
                        clip=None)
    # brows
    brow_up = 6 * P["mouth_o"] - 5 * P["grit"]
    for (bx, by) in ((834, 432), (866, 431)):
        bc = hf([bx, by - brow_up])
        F.ellipsoid(bc, 13, 4.5, 96, 6, C["tache"], rot=ha - 0.15 + 0.3 * P["grit"], seed=9)
    # nose
    F.sphere(hf([878, 478]), 25, 78, C["nose"], seed=10, spec=0.45)
    # mouth
    mo, gr, gn = P["mouth_o"], P["grit"], P["grin"]
    mc = hf([862, 516])
    if mo > 0.05:
        F.ellipsoid(mc + [0, 4], 9 * mo + 3, 12 * mo + 2, 72, 5, C["mouth"], rot=ha, seed=14, spec=0.1,
                    bump=0.2)
    elif gr > 0.05:
        F.ellipsoid(mc, 21, 3.5 * gr + 1, 74, 4, C["white"], rot=ha, seed=15, spec=0.4, bump=0.2)
        F.ellipsoid(mc, 23, 6 * gr + 1.5, 70, 4, C["mouth"], rot=ha, seed=15)
        F.capsule(hf([846, 516]), hf([878, 516]), 0.9, 79, C["mouth"], bump=0, flat=True)
    else:
        w = 12 + 12 * gn
        curve = 2 + 11 * gn
        us = np.linspace(-1, 1, 9)
        arc = lambda dy, ww: [hf([862 + ww * u, 518 + dy - curve * u * u]) for u in us]
        if gn > 0.05:
            # a grin: corners up, a dark crescent with a row of teeth
            F.chain(arc(2 + 3 * gn, w), 3 + 3 * gn, 3 + 3 * gn, 72, C["mouth"], seed=16, bump=0.2)
            F.chain(arc(-1, w * 0.78), 1 + 3.2 * gn, 1 + 3.2 * gn, 75, C["white"], seed=26, bump=0.2, spec=0.5)
            for (cx_, cy_, cr) in ((832, 494, 15), (884, 500, 11)):
                F.sphere(hf([cx_, cy_ - 4 * gn]), cr * gn, 76, C["nose"] * 0.5 + C["skin"] * 0.5, seed=27)
        else:
            F.chain(arc(0, w), 3.5, 3.5, 74, C["mouth"], seed=16, bump=0.2)
    # moustache
    F.ellipsoid(hf([856, 500]), 22, 8, 86, 9, C["tache"], rot=ha + 0.15, seed=17)
    F.ellipsoid(hf([882, 500]), 16, 7, 84, 8, C["tache"], rot=ha - 0.25, seed=18)

    # hat (sou'wester) -- squashes when the fish lands
    sq = 0.0
    if t > T_LAND:
        sq = 0.35 * np.exp(-(t - T_LAND) * 6) * np.cos((t - T_LAND) * 18)
    F.ellipsoid(hf([810, 410 + 14 * sq]), 60 * (1 + 0.3 * sq), 42 * (1 - sq), 40, 52, C["coat"], rot=ha, seed=19, spec=0.45)
    F.ellipsoid(hf([815, 428]), 96, 13, 70, 30, C["coat"], rot=ha - 0.12, seed=20, spec=0.45)
    F.ellipsoid(hf([808, 428]), 92, 9, 72, 26, C["coatd"], rot=ha - 0.12, seed=20, spec=0.2)

    # near arm (in front)
    sh_n = hb([828, 565])
    el_n = ik(sh_n, near_hand, 62, 66, bend=1)
    F.chain([sh_n, el_n, near_hand], 19, 16, 105, C["coat"], seed=24, spec=0.35)
    F.sphere(near_hand, 17, 150, C["skin"], seed=25)


def draw_fish(F, fs, t, S=1.3):
    c, a = fs["c"], fs["ang"]
    nc = dict(thick=-1)
    d = np.array([np.cos(a), np.sin(a)])
    pp = np.array([-d[1], d[0]])
    sq = fs.get("squash", 0.0)
    z = 230
    back = c - d * 40 * S
    fl = fs["flap"]
    for side in (-1, 1):
        ta = a + np.pi + side * 0.55 + fl
        tc = back + 16 * S * np.array([np.cos(ta), np.sin(ta)])
        F.ellipsoid(tc, 20 * S, 9 * S, z - 10, 8 * S, C["fin"], rot=ta, seed=70 + side, spec=0.4, **nc)
    F.ellipsoid(c + pp * -14 * S, 14 * S, 7 * S, z - 5, 6 * S, C["fin"], rot=a + 0.4, seed=73, **nc)        # dorsal
    F.ellipsoid(c, 46 * S * (1 + sq), 21 * S * (1 - sq), z, 22 * S, C["fish"], rot=a, color2=C["belly"], split=0.25,
                seed=74, spec=0.8, **nc)
    e = c + d * 24 * S - pp * 6 * S
    F.sphere(e, 7 * S, z + 16, C["white"], spec=0.9, bump=0.1, **nc)
    F.sphere(e + d * 2.5, 3.8 * S, z + 23, C["pupil"], spec=1.0, bump=0.1, **nc)
    F.ellipsoid(c + d * 2 * S + pp * 6 * S, 10 * S, 5 * S, z + 10, 6 * S, C["fin"], rot=a + 0.6, seed=75, **nc)   # pectoral fin


def cam(t):
    """Locked-off wide, then a motion-control push-in on his face for the payoff."""
    k = ramp(t, 7.35, 8.65)
    zoom = 1.25 + (2.15 - 1.25) * k
    c0, c1 = np.array([1080.0, 515.0]), np.array([835.0, 468.0])
    return zoom, tuple(c0 * (1 - k) + c1 * k)
