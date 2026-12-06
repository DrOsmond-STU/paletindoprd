"""The Fisherman: a whole day, 39 shots, 600 seconds.

An old fisherman spends a whole day failing to catch anything: a seagull steals
what little he lands, and a monster fish drags him out into a storm. Soaked and
beaten, he shelters the gull under his hat -- and at sunset he finally lands his
fish, shares it with his new friend, and rows home under the moon.

Each shot is a function of (local time, film time) returning (state, camera).
Shots also list sound cues (local time, name) and stretches animated on ones.
"""
import numpy as np
import world as Wd
import actors as A
from actors import ramp, sm, rot, bezier
from film import base_pose, kf, pk, gull_on_boat

BOB = 1460.0          # where the bobber floats (world x, boat at rest)
BOB_FAR = 1750.0      # the long cast
SHOTS = []


def shot(name, dur, cues=(), ones=()):
    def deco(fn):
        SHOTS.append(dict(name=name, dur=dur, fn=fn, cues=list(cues), ones=list(ones)))
        return fn
    return deco


# ---- helpers -------------------------------------------------------------------
def global_scroll(t):
    """How far the fish has dragged the boat from home (sea and shore slide by this much)."""
    if t < 280:
        return 0.0
    if t < 325:
        return 650.0 * (t - 280)
    return 650.0 * 45 + 650.0 * (1 - np.exp(-2.5 * (t - 325))) / 2.5


def new(t):
    P = base_pose(t)
    return P, dict(P=P, ripples=[], splashes=[], fish=[], gulls=[], scroll=global_scroll(t))


def wl_of(t, scroll=None):
    scroll = global_scroll(t) if scroll is None else scroll
    st = Wd.tod(t)["storm"]
    return lambda x: Wd.sea_y(x, t, scroll=scroll, storm=st)


def cam_med(bx=0.0):
    return (1.25, (1080.0 + bx, 515.0))


def cam_wide():
    return (1.0, (960.0, 540.0))


def cam_face(bx=0.0, z=2.4):
    return (z, (845.0 + bx, 470.0))


def cam_two(bx=0.0):
    return (1.75, (930.0 + bx, 520.0))


def cam_bob(x=BOB):
    return (2.6, (x, 700.0))


def mix_cam(a, b, k):
    k = sm(k)
    return (a[0] + (b[0] - a[0]) * k, (a[1][0] + (b[1][0] - a[1][0]) * k, a[1][1] + (b[1][1] - a[1][1]) * k))


def bobber(S, t, T0, x, twitches=(), plunge=None, scroll=0.0, wl=None):
    """Bobber riding the waves at x; twitches and a plunge at local times. Returns line end."""
    wl = wl or wl_of(t, scroll)
    lt = t - T0
    tw = 0.0
    for tt in twitches:
        d = lt - tt
        if 0 < d < 0.22:
            tw += 9 * np.sin(np.pi * d / 0.22)
        S["ripples"].append((x, T0 + tt, 0.5))
    under = 0.0
    if plunge is not None:
        under = ramp(lt, plunge, plunge + 0.12) * 46
        S["ripples"].append((x, T0 + plunge, 1.0))
    y = wl(x) - 6 + tw + under
    S["bobber"] = (x, y)
    if plunge is not None and lt >= plunge:
        S["line"] = dict(to=(x - 10, wl(x)), sag=0.0, under=True)
    else:
        S["line"] = dict(to=(x, y - 28), sag=50.0)
    return (x, y)


def hop(p0, p1, k, h=30.0):
    k = np.clip(k, 0, 1)
    ks = sm(k)
    return (p0[0] + (p1[0] - p0[0]) * ks, p0[1] + (p1[1] - p0[1]) * ks - h * np.sin(np.pi * k))


def flap(lt, rate=15.0, amp=0.9):
    return amp * np.sin(lt * rate)


def doze_head(lt, depth=0.10):
    return 0.08 + depth * np.clip(np.sin(lt * 0.9), 0, 1) ** 2


def cast_motion(lt, t_back, t_fwd, t_land, start=(-0.62), end=-0.62):
    """Rod angle for a cast and the bobber's flight progress (None before release)."""
    a = kf(lt, [(t_back - 0.9, start), (t_back, -2.35), (t_fwd, -2.35), (t_fwd + 0.25, -0.40), (t_fwd + 0.9, end)])
    k = None
    if t_fwd + 0.1 <= lt < t_land:
        k = (lt - t_fwd - 0.1) / (t_land - t_fwd - 0.1)
    return a, k


def flying_bobber(S, R, k, target, wl):
    tip = R.rod()[-1]
    p0 = tip + np.array([0, 20])
    x = p0[0] + (target[0] - p0[0]) * k
    y = (1 - k) ** 2 * p0[1] + 2 * (1 - k) * k * (min(p0[1], target[1]) - 220) + k * k * target[1]
    S["bobber"] = (x, y)
    S["line"] = dict(to=(x, y - 28), sag=10.0)


def hat_fish(t, lt, land, R, flops=()):
    """The hero fish sitting on his hat, flopping."""
    c = R.hat_top() + np.array([0, -6])
    dt = lt - land
    ang = np.pi + 0.15
    hop_ = 0.0
    fl = 0.25 * np.sin(dt * 8)
    for i, tf in enumerate(flops):
        d = lt - tf
        if 0 < d < 0.4:
            hop_ += 22 * np.sin(np.pi * d / 0.4)
            ang += 0.35 * np.sin(np.pi * d / 0.4) * (1 if i % 2 == 0 else -1)
            fl += 0.9 * np.sin(d * 45)
    return dict(kind="hero", c=c - np.array([0, hop_]), ang=ang, flap=fl, squash=np.exp(-max(dt, 0) * 9) * 0.25)


# =============================== ACT 1: DAWN ======================================
TITLE = "THE FISHERMAN"


@shot("title", 12, cues=[(1.0 + 0.22 * i, "plop_letter") for i in range(13) if TITLE[i] != " "] + [(9.6, "whoosh")])
def s_title(lt, t):
    P, S = new(t)
    S["noboat"] = True
    offs = []
    for i, ch in enumerate(TITLE):
        ti = 1.0 + 0.22 * i
        if lt < ti:
            offs.append((0, 0, 0, 0))
            continue
        k = (lt - ti) / 0.45
        if k < 1:
            dy = -520 * (1 - k) ** 2
            sc = 1.0
        else:
            d = lt - ti - 0.45
            dy = -16 * abs(np.sin(np.pi * d / 0.25)) * np.exp(-d * 6)
            sc = 1.0
        out = ramp(lt, 9.4 + 0.06 * i, 10.6 + 0.06 * i)
        dy -= 760 * out ** 2
        offs.append((0, dy, 0.08 * np.sin(i * 1.7) * (1 - min(k, 1)), sc))
    S["text"] = (TITLE, 960, 300, 105, offs)
    return S, cam_wide()


@shot("row_in", 18, cues=[(lt, "oar") for lt in np.arange(0.3, 14.5, 1.6)])
def s_row_in(lt, t):
    P, S = new(t)
    k = np.clip(lt / 15.5, 0, 1)
    P["bx"] = 1150 * (1 - (1 - (1 - k) ** 2)) if k < 1 else 0.0
    P["bx"] = 1150 * (1 - k) ** 1.6
    rate = 1 / 1.6 * (1 - ramp(lt, 13.5, 16.0))
    P.update(arms="oars", rod="stowed", row=lt / 1.6 if lt < 14.4 else 14.4 / 1.6 + 0.15 * ramp(lt, 14.4, 15.5),
             lid=0.35, head=0.04)
    P["lean"] = -0.07 * np.cos(P["row"] * 2 * np.pi) - 0.04
    S["lantern"] = 1 - ramp(lt, 2, 8)
    return S, cam_wide()


@shot("ship_oars", 10, cues=[(3.2, "clunk"), (4.6, "yawn"), (8.6, "grab")])
def s_ship(lt, t):
    P, S = new(t)
    P.update(rod="stowed", arms="free", hnx=905, hny=620, hfx=935, hfy=610, lid=0.35)
    pk(lt, [(0.0, dict(hny=640, hnx=900)), (3.0, dict(hny=650)),
            (4.2, dict(hnx=880, hny=400, hfx=770, hfy=380, mouth_o=0.0, lid=0.35, head=0.0, lean=0.0)),
            (5.0, dict(mouth_o=1.0, lid=0.9, head=-0.18, lean=-0.10)),
            (6.6, dict(mouth_o=1.0, lid=0.9, head=-0.18, lean=-0.10, hnx=880, hny=400, hfx=770, hfy=380)),
            (7.4, dict(mouth_o=0.0, lid=0.2, head=0.0, lean=0.0, hnx=930, hny=600, hfx=960, hfy=590)),
            (8.6, dict(hnx=960, hny=600))], P)
    if lt > 8.7:
        P.update(rod="held", arms="rod", rod_a=kf(lt, [(8.7, -0.95), (9.6, -0.62)]))
    return S, cam_med()


@shot("cast", 8, cues=[(2.75, "whoosh_small"), (3.9, "plop"), (5.0, "uke_tag")], ones=[(1.4, 4.0)])
def s_cast(lt, t):
    P, S = new(t)
    a, k = cast_motion(lt, 2.0, 2.6, 3.9)
    P.update(rod_a=a, lean=kf(lt, [(1.0, 0.0), (2.0, -0.12), (2.7, 0.06), (3.4, 0.0)]),
             head=kf(lt, [(1.2, 0.0), (2.0, -0.08), (3.0, 0.02)]), gx=1.0, gy=kf(lt, [(2.6, -0.4), (3.9, 0.3)]),
             grin=kf(lt, [(4.2, 0.0), (5.0, 0.55)]), lid=kf(lt, [(4.2, 0.1), (5.0, 0.35)]))
    R = A.Rig(P)
    wl = wl_of(t)
    if k is not None:
        flying_bobber(S, R, k, (BOB, wl(BOB) - 6), wl)
    elif lt >= 3.9:
        bobber(S, t, t - lt, BOB)
        S["ripples"].append((BOB, t - lt + 3.9, 0.9))
    else:
        S["line"] = dict(to=R.rod()[-1] + np.array([4, 40]), sag=0)
        S["bobber"] = tuple(R.rod()[-1] + np.array([4, 68]))
    return S, cam_med()


@shot("gull_arrives", 12, cues=[(1.0, "flaps"), (4.9, "land_gull"), (8.4, "squawk"), (10.4, "hmph")])
def s_gull_arrives(lt, t):
    P, S = new(t)
    pk(lt, [(5.6, dict(gx=0.9, gy=0.25, frown=0.0, lid=0.1)), (6.4, dict(gx=1.0, gy=0.7, frown=0.5, lid=0.3)),
            (9.8, dict(gx=1.0, gy=0.7, frown=0.5, lid=0.3)), (10.6, dict(gx=0.9, gy=0.25, frown=0.3, lid=0.2))], P)
    bobber(S, t, t - lt, BOB)
    R = A.Rig(P)
    land = gull_on_boat(R, 990)
    if lt < 5.0:
        k = lt / 5.0
        x = 2000 + (land[0] - 2000) * sm(k)
        y = 200 + (land[1] - 200) * sm(k) ** 1.4 - 80 * np.sin(np.pi * k)
        S["gulls"].append(dict(x=x, y=y, face=-1, mode="fly", flap=flap(lt, 15 if k < 0.6 else 22), z=180,
                               rot=0.15 if k > 0.8 else 0.0))
    else:
        G = dict(x=land[0], y=land[1], face=-1, z=120)
        G["tilt"] = kf(lt, [(7.4, 0.0), (8.0, 0.35), (9.4, 0.35), (9.9, 0.0)])
        G["beak"] = max(0, np.sin((lt - 8.4) * 18)) * (8.4 < lt < 9.0)
        G["puff"] = 0.4 * np.exp(-(lt - 5) * 3)
        S["gulls"].append(G)
    return S, (1.15, (1040.0, 490.0))


@shot("doze", 15, cues=[(0.2, "uke_doze")])
def s_doze(lt, t):
    P, S = new(t)
    P.update(lid=kf(lt, [(0, 0.3), (4, 0.65)]), head=doze_head(lt) * ramp(lt, 2, 5), gx=0.5)
    bobber(S, t, t - lt, BOB)
    R = A.Rig(P)
    g = gull_on_boat(R, 990)
    S["gulls"].append(dict(x=g[0], y=g[1], face=-1, z=120, lid=kf(lt, [(5, 0.0), (8, 0.85)]),
                           tilt=kf(lt, [(5, 0.0), (8, 0.3)]), puff=kf(lt, [(6, 0.0), (9, 0.3)])))
    return S, mix_cam(cam_med(), (1.45, (1000.0, 520.0)), lt / 15)


# ============================ ACT 2: FAILED CATCHES ====================================
@shot("bob_cu1", 10, cues=[(3.0, "plip"), (5.0, "plip"), (7.0, "bloop")])
def s_bob1(lt, t):
    P, S = new(t)
    bobber(S, t, t - lt, BOB, twitches=(3.0, 5.0), plunge=7.0)
    return S, cam_bob()


@shot("boot_reel", 14, cues=[(0.3, "knock2"), (0.9, "reel_strain:3.6"), (4.6, "splash_small"),
                             (5.2, "squelch"), (7.5, "drip_loop:6")], ones=[(4.4, 5.8)])
def s_boot_reel(lt, t):
    P, S = new(t)
    pk(lt, [(0.0, dict(lid=0.6, head=0.1, mouth_o=0.0, rod_a=-0.62, rod_bend=0.03, lean=0.0, grit=0.0)),
            (0.3, dict(lid=0.0, head=0.0, mouth_o=1.0, rod_a=-0.5, rod_bend=0.15)),
            (0.9, dict(mouth_o=0.0, grit=1.0, rod_a=-0.48, rod_bend=0.38, lean=-0.22)),
            (4.4, dict(grit=1.0, rod_a=-0.45, rod_bend=0.42, lean=-0.30)),
            (4.7, dict(grit=0.0, rod_a=-1.25, rod_bend=0.05, lean=-0.35, mouth_o=0.6)),
            (6.0, dict(rod_a=-0.95, lean=-0.05, mouth_o=0.0, lid=0.0)),
            (9.0, dict(lid=0.55, frown=0.0)), (11.0, dict(lid=0.55, frown=0.7))], P)
    wl = wl_of(t)
    R = A.Rig(P)
    tip = R.rod()[-1]
    if lt < 4.6:
        S["line"] = dict(to=(BOB - 10 - 30 * ramp(lt, 1, 4.5), wl(BOB)), sag=0.0, under=True)
        S["ripples"].append((BOB, t - lt + 0.0, 1.0))
    else:
        S["splashes"].append((BOB - 30, t - lt + 4.6, 0.7, 11))
        hang = tip + np.array([0, 135])
        if lt < 5.6:
            k = (lt - 4.6) / 1.0
            p0 = np.array([BOB - 30, wl(BOB - 30)])
            top = p0 + (hang - p0) * sm(k) + np.array([0, -120 * np.sin(np.pi * k)])
            swing = 0.9 * (1 - k)
        else:
            d = lt - 5.6
            swing = 0.5 * np.exp(-0.45 * d) * np.cos(3.0 * d)
            top = tip + 135 * np.array([np.sin(swing), np.cos(swing)])
        S["boot"] = dict(top=top, swing=-swing, drip=lt)
        S["line"] = dict(to=top, sag=0.0)
    g = gull_on_boat(R, 990)
    S["gulls"].append(dict(x=g[0], y=g[1], face=-1 if lt < 5 else 1, z=120,
                           tilt=kf(lt, [(5, 0.0), (6, -0.4)]), lid=0.0))
    return S, (1.15, (1080.0, 480.0))


@shot("boot_face", 10, cues=[(5.0, "gull_laugh:3.0"), (8.6, "sigh")])
def s_boot_face(lt, t):
    P, S = new(t)
    P.update(rod_a=-0.95, lid=0.55, frown=0.7, gx=1.0, gy=0.1)
    pk(lt, [(4.6, dict(gx=1.0, gy=0.1)), (5.4, dict(gx=1.0, gy=0.75)), (8.0, dict(gx=1.0, gy=0.75, lid=0.55)),
            (8.6, dict(lid=0.8)), (9.6, dict(lid=0.55, gx=1.0, gy=0.1))], P)
    R = A.Rig(P)
    tip = R.rod()[-1]
    d = lt + 8.4
    swing = 0.5 * np.exp(-0.45 * d) * np.cos(3.0 * d) + 0.05 * np.sin(lt * 1.3)
    top = tip + 135 * np.array([np.sin(swing), np.cos(swing)])
    S["boot"] = dict(top=top, swing=-swing, drip=lt)
    S["line"] = dict(to=top, sag=0.0)
    g = gull_on_boat(R, 990)
    laugh = 5.0 < lt < 8.0
    G = dict(x=g[0], y=g[1] - (6 * abs(np.sin(lt * 14)) if laugh else 0), face=-1, z=120,
             beak=(0.5 + 0.5 * np.sin(lt * 28)) if laugh else 0.0, tilt=-0.35 if laugh else 0.0,
             lid=0.5 if laugh else 0.0, rot=-0.12 if laugh else 0.0)
    S["gulls"].append(G)
    return S, (1.6, (1000.0, 450.0))


@shot("boot_toss", 13, cues=[(1.6, "whoosh"), (3.2, "plop_big"), (4.4, "sigh"), (7.5, "whoosh_small"),
                             (8.6, "plop")], ones=[(1.0, 3.4), (6.6, 8.8)])
def s_boot_toss(lt, t):
    P, S = new(t)
    wl = wl_of(t)
    if lt < 5.5:
        P["rod_a"] = kf(lt, [(0.0, -0.95), (1.0, -0.95), (1.7, -2.4), (2.4, -1.3), (3.5, -0.9)])
    a, k = cast_motion(lt, 7.0, 7.6, 8.6, start=-0.9)
    if lt >= 5.5:
        P["rod_a"] = a
    pk(lt, [(0, dict(lid=0.55, frown=0.7, gx=1.0, gy=0.1)), (1.2, dict(lid=0.0, frown=0.3, grit=0.8)),
            (2.2, dict(grit=0.0, gx=-0.9, gy=-0.3)), (3.4, dict(gx=-0.9, gy=0.2)),
            (4.2, dict(lid=0.6, frown=0.6, gx=0.6, gy=0.2)), (5.6, dict(lid=0.2, frown=0.0, gx=1.0, gy=0.2))], P)
    R = A.Rig(P)
    tip = R.rod()[-1]
    if lt < 1.85:
        d = lt + 18.4
        sw = 0.05 * np.sin(lt * 1.3) + (lt > 1.0) * -0.6 * ramp(lt, 1.0, 1.85)
        top = tip + 135 * np.array([np.sin(sw), np.cos(sw)])
        S["boot"] = dict(top=top, swing=-sw, drip=lt)
        S["line"] = dict(to=top, sag=0.0)
    else:
        if lt < 3.2:
            k2 = (lt - 1.85) / 1.35
            p0 = np.array([700.0, 160.0])
            p1 = np.array([330.0, wl(330.0)])
            x = p0[0] + (p1[0] - p0[0]) * k2
            y = (1 - k2) ** 2 * p0[1] + 2 * (1 - k2) * k2 * 40 + k2 * k2 * p1[1]
            S["boot"] = dict(top=(x, y - 60), swing=lt * 7)
        S["splashes"].append((330.0, t - lt + 3.2, 0.9, 12))
        S["ripples"].append((330.0, t - lt + 3.2, 1.3))
        if k is not None:
            flying_bobber(S, R, k, (BOB, wl(BOB) - 6), wl)
        elif lt >= 8.6:
            bobber(S, t, t - lt, BOB)
            S["ripples"].append((BOB, t - lt + 8.6, 0.9))
        else:
            S["line"] = dict(to=tip + np.array([0, 50]), sag=0)
            S["bobber"] = tuple(tip + np.array([0, 78]))
    g = gull_on_boat(R, 990)
    S["gulls"].append(dict(x=g[0], y=g[1], face=-1, z=120, tilt=kf(lt, [(1.8, 0.0), (2.4, -0.5), (3.4, 0.1), (4, 0)]),
                           beak=0.6 if 3.2 < lt < 3.6 else 0.0))
    return S, (1.05, (980.0, 520.0))


@shot("sandwich", 20, cues=[(2.0, "rustle"), (4.6, "hop"), (6.2, "hop"), (9.0, "plip"), (10.2, "snatch"),
                            (10.4, "flaps"), (12.6, "gulp"), (15.5, "burp"), (16.5, "grumble")],
      ones=[(9.9, 11.8)])
def s_sandwich(lt, t):
    P, S = new(t)
    P.update(rod="stowed", arms="free", hnx=905, hny=625, hfx=930, hfy=615)
    pk(lt, [(0.0, dict(hnx=905, hny=625, grin=0.0)), (1.5, dict(hnx=860, hny=590)), (2.4, dict(hnx=860, hny=590)),
            (3.6, dict(hnx=905, hny=520, grin=0.6, gx=1.0, gy=0.6, lid=0.25)),
            (6.6, dict(hnx=905, hny=520, grin=0.6, gx=1.0, gy=0.6, frown=0.0)),
            (7.4, dict(hnx=835, hny=560, grin=0.0, frown=0.6, gx=1.0, gy=0.8, lid=0.3)),
            (8.8, dict(hnx=835, hny=560, gx=1.0, gy=0.8)),
            (9.3, dict(gx=1.0, gy=0.15, mouth_o=0.0, frown=0.2, lid=0.0)), (9.6, dict(mouth_o=0.5)),
            (10.0, dict(mouth_o=0.5)), (10.6, dict(mouth_o=0.0, hnx=850, hny=540)),
            (12.0, dict(gx=0.0, gy=1.0, hnx=870, hny=520, frown=0.3)),
            (13.4, dict(gx=0.0, gy=1.0, frown=0.3)), (14.2, dict(gx=1.0, gy=0.7, frown=0.8, red=0.0)),
            (16.0, dict(red=0.0, grit=0.0)), (18.5, dict(red=0.75, grit=1.0, hnx=870, hny=560))], P)
    P["item"] = "sandwich" if 2.2 < lt < 10.35 else None
    wl = wl_of(t)
    bobber(S, t, t - lt, BOB, twitches=(9.0,))
    R = A.Rig(P)
    hn, _ = R.hands()
    g0 = gull_on_boat(R, 990)
    g1 = gull_on_boat(R, 960)
    g2 = gull_on_boat(R, 935)
    G = dict(face=-1, z=120, x=g0[0], y=g0[1])
    if lt < 4.6:
        pass
    elif lt < 5.0:
        G["x"], G["y"] = hop(g0, g1, (lt - 4.6) / 0.4, 22)
    elif lt < 6.2:
        G["x"], G["y"] = g1
    elif lt < 6.6:
        G["x"], G["y"] = hop(g1, g2, (lt - 6.2) / 0.4, 22)
    elif lt < 10.0:
        G["x"], G["y"] = g2
    elif lt < 10.4:
        k = (lt - 10.0) / 0.4
        tgt = (hn[0] + 40, hn[1] - 10)
        G.update(mode="fly", flap=flap(lt, 24), z=240)
        G["x"], G["y"] = hop(g2, tgt, k, 40)
    elif lt < 11.8:
        k = (lt - 10.4) / 1.4
        G.update(mode="fly", flap=flap(lt, 22), z=200, item="sandwich")
        G["x"], G["y"] = hop((hn[0] + 40, hn[1] - 10), g0, k, 140)
    else:
        G["x"], G["y"] = g0
        if lt < 12.7:
            G["item"] = "sandwich"
        G["tilt"] = kf(lt, [(12.2, 0.0), (12.6, -0.7), (13.2, 0.0)])
        G["puff"] = kf(lt, [(12.6, 0.0), (12.9, 0.6), (14.5, 0.0)])
        G["beak"] = 0.9 if 15.4 < lt < 15.8 else 0.0
        G["lid"] = kf(lt, [(13.5, 0.0), (14.0, 0.6)])
    if lt < 10.0:
        G["tilt"] = 0.25 * (lt > 3.2)
        G["rot"] = -0.1 * (lt > 3.2)
    S["gulls"].append(G)
    return S, (1.35, (1000.0, 515.0))


@shot("angry_face", 10, cues=[(0.0, "grumble"), (5.0, "exhale")])
def s_angry(lt, t):
    P, S = new(t)
    P.update(rod="stowed", arms="free", hnx=870, hny=560, hfx=930, hfy=615)
    pk(lt, [(0, dict(red=0.8, grit=1.0, frown=0.0, lid=0.0, gx=1.0, gy=0.7)), (4.2, dict(red=0.85, grit=1.0)),
            (5.6, dict(red=0.0, grit=0.0, frown=0.6, lid=0.5, gx=0.8, gy=0.2, lean=0.04)),
            (8.0, dict(lid=0.35, frown=0.5))], P)
    if lt < 4.2:
        P["head"] = 0.012 * np.sin(lt * 50)
    bobber(S, t, t - lt, BOB)
    return S, cam_face()


@shot("tiny_catch", 18, cues=[(3.0, "plip"), (3.3, "whoosh_small"), (4.0, "squeak_fish"), (6.0, "uke_proud"),
                              (9.5, "nyah")], ones=[(3.0, 4.6)])
def s_tiny(lt, t):
    P, S = new(t)
    pk(lt, [(0, dict(rod_a=-0.62, lid=0.3, frown=0.3)), (3.0, dict(rod_a=-0.62, lid=0.3)),
            (3.25, dict(rod_a=-0.55, lid=0.0, mouth_o=0.6, frown=0.0)), (3.6, dict(rod_a=-1.15, lean=-0.1)),
            (5.0, dict(rod_a=-1.05, lean=0.0, mouth_o=0.0, gx=1.0, gy=-0.3)),
            (6.0, dict(grin=1.0, lid=0.2)), (8.0, dict(grin=1.0, gx=1.0, gy=0.8, head=0.0)),
            (9.0, dict(head=0.1, mouth_o=0.0, grin=1.0)), (9.5, dict(mouth_o=0.8, grin=0.0)),
            (10.5, dict(mouth_o=0.0, grin=0.9, lid=0.45, head=0.0)), (18, dict(grin=0.9, lid=0.45))], P)
    wl = wl_of(t)
    R = A.Rig(P)
    tip = R.rod()[-1]
    if lt < 3.3:
        bobber(S, t, t - lt, BOB, twitches=(), plunge=3.0)
    else:
        hang = tip + np.array([0, 110])
        if lt < 4.2:
            k = (lt - 3.3) / 0.9
            p0 = np.array([BOB - 10, wl(BOB)])
            c = p0 + (hang - p0) * sm(k) + np.array([0, -90 * np.sin(np.pi * k)])
            S["splashes"].append((BOB - 10, t - lt + 3.3, 0.35, 21))
        else:
            d = lt - 4.2
            sw = 0.3 * np.exp(-0.5 * d) * np.cos(3.5 * d)
            c = tip + 110 * np.array([np.sin(sw), np.cos(sw)])
        S["fish"].append(dict(kind="tiny", c=c + np.array([0, 14]), ang=np.pi / 2 + 0.2 * np.sin(lt * 7),
                              flap=0.5 * np.sin(lt * 30), z=230))
        S["line"] = dict(to=c, sag=0)
    g = gull_on_boat(R, 990)
    S["gulls"].append(dict(x=g[0], y=g[1], face=-1, z=120, tilt=kf(lt, [(4, 0.0), (5, -0.5)]),
                           lid=kf(lt, [(9.5, 0.0), (11, 0.5)]), puff=kf(lt, [(9.5, 0.0), (10.5, 0.35)])))
    return S, (1.2, (1040.0, 470.0))


@shot("gull_steals", 16, cues=[(3.0, "flaps"), (4.2, "snatch"), (7.5, "land_gull"), (8.6, "gulp"),
                               (10.5, "sad_trombone")], ones=[(3.0, 7.8)])
def s_steal(lt, t):
    P, S = new(t)
    pk(lt, [(0, dict(rod_a=-1.05, grin=0.9, lid=0.45, gx=1.0, gy=0.6)),
            (2.6, dict(rod_a=-1.30, grin=1.0, lid=0.4, gx=1.0, gy=-0.4)),
            (4.0, dict(grin=1.0, mouth_o=0.0, lid=0.4)), (4.5, dict(grin=0.0, mouth_o=0.9, lid=0.0, gx=1.0, gy=-0.8)),
            (6.0, dict(gx=1.0, gy=0.0)), (7.6, dict(gx=1.0, gy=0.7, mouth_o=0.9)),
            (11.0, dict(rod_a=-1.30, mouth_o=0.7, lid=0.0)), (13.0, dict(rod_a=-0.85, mouth_o=0.6, lid=0.5))], P)
    R = A.Rig(P)
    tip = R.rod()[-1]
    fish_c = tip + np.array([0, 124 + 4 * np.sin(lt * 3)])
    g0 = gull_on_boat(R, 990)
    if lt < 4.2:
        S["fish"].append(dict(kind="tiny", c=fish_c, ang=np.pi / 2 + 0.2 * np.sin(lt * 7), flap=0.5 * np.sin(lt * 30)))
        S["line"] = dict(to=fish_c - np.array([0, 14]), sag=0)
    else:
        S["line"] = dict(kind="dangle", len=110 * (1 - ramp(lt, 11, 13)) + 40, t=lt)
    if lt < 3.0:
        G = dict(x=g0[0], y=g0[1], face=-1, z=120, tilt=-0.3, lid=0.45 * (1 - ramp(lt, 2.2, 2.6)))
    elif lt < 4.2:
        k = (lt - 3.0) / 1.2
        G = dict(face=-1, mode="fly", flap=flap(lt, 24), z=250)
        G["x"], G["y"] = hop(g0, (fish_c[0] + 28, fish_c[1] - 10), k, 120)
    elif lt < 7.5:
        k = (lt - 4.2) / 3.3
        ang = np.pi * 2 * k
        G = dict(mode="fly", flap=flap(lt, 18), z=220, item="tiny", face=1 if k < 0.5 else -1)
        cx, cy = fish_c[0] + 260, fish_c[1] - 40
        G["x"] = cx - 260 * np.cos(ang) * (1 - 0.6 * sm(k)) + (g0[0] - cx + 260) * sm(np.clip((k - 0.7) / 0.3, 0, 1))
        G["y"] = cy - 160 * np.sin(ang) * (1 - sm(k)) + (g0[1] - cy) * sm(np.clip((k - 0.7) / 0.3, 0, 1))
    else:
        G = dict(x=g0[0], y=g0[1], face=-1, z=120)
        G["item"] = "tiny" if lt < 9.0 else None
        G["tilt"] = kf(lt, [(8.0, 0.0), (8.6, -0.9), (9.3, -0.9), (9.8, 0.0)])
        G["puff"] = kf(lt, [(9.0, 0.0), (9.4, 0.5), (11, 0.0)])
        G["lid"] = kf(lt, [(10, 0.0), (10.6, 0.6)])
    S["gulls"].append(G)
    return S, (1.1, (1060.0, 470.0))


@shot("quiver_face", 10, cues=[(0.5, "sniff"), (6.2, "determined")])
def s_quiver(lt, t):
    P, S = new(t)
    P.update(rod_a=-0.85)
    pk(lt, [(0, dict(frown=1.0, brow=1.0, lid=0.2, gx=1.0, gy=0.2)), (4.0, dict(frown=1.0, brow=1.0, lid=0.2)),
            (4.8, dict(lid=1.0, frown=0.6, lean=-0.05, brow=0.0)), (6.0, dict(lid=1.0, lean=-0.06)),
            (6.4, dict(lid=0.0, grit=1.0, frown=0.0, brow=-1.0, lean=0.0, gx=1.0, gy=0.1)),
            (8.0, dict(head=0.0, grit=1.0)), (8.4, dict(head=0.12)), (8.9, dict(head=0.0))], P)
    if lt < 4.0:
        P["head"] = 0.006 * np.sin(lt * 70)
    S["line"] = dict(kind="dangle", len=40, t=lt)
    return S, cam_face()


@shot("big_cast", 22, cues=[(2.6, "grunt"), (2.7, "whoosh"), (4.3, "plop"), (10.0, "fish_jump"),
                            (14.0, "fish_jump"), (15.2, "huh")], ones=[(1.0, 4.4)])
def s_big_cast(lt, t):
    P, S = new(t)
    a, k = cast_motion(lt, 2.0, 2.6, 4.3)
    P.update(rod_a=a, grit=kf(lt, [(1.0, 0.0), (1.6, 1.0), (2.8, 1.0), (3.2, 0.0)]),
             lean=kf(lt, [(1.0, 0.0), (2.0, -0.2), (2.8, 0.1), (3.6, 0.0)]),
             lid=kf(lt, [(5, 0.1), (8, 0.4)]), gx=0.9, gy=0.3)
    pk(lt, [(14.4, dict(gx=0.9, gy=0.3)), (15.0, dict(gx=-1.0, gy=0.2, lid=0.0, brow=0.6)),
            (17.5, dict(gx=-1.0, gy=0.2, brow=0.6)), (18.5, dict(gx=0.9, gy=0.3, brow=0.0, lid=0.4))], P)
    wl = wl_of(t)
    R = A.Rig(P)
    if k is not None:
        flying_bobber(S, R, k, (BOB_FAR, wl(BOB_FAR) - 6), wl)
    elif lt >= 4.3:
        bobber(S, t, t - lt, BOB_FAR)
        S["ripples"].append((BOB_FAR, t - lt + 4.3, 1.0))
    else:
        S["line"] = dict(to=R.rod()[-1] + np.array([4, 40]), sag=0)
        S["bobber"] = tuple(R.rod()[-1] + np.array([4, 68]))
    # the fish he never sees: it jumps behind him, twice
    for (tj, xj) in ((10.0, 330.0), (14.0, 420.0)):
        d = lt - tj
        if 0 <= d < 0.9:
            kk = d / 0.9
            S["fish"].append(dict(kind="hero", c=(xj + 120 * kk, wl(xj) - 150 * np.sin(np.pi * kk) + 10),
                                  ang=-0.9 + 1.8 * kk, flap=0.4 * np.sin(lt * 30), z=-80,
                                  clip=lambda x: wl(x) + 4))
        S["splashes"].append((xj, t - lt + tj, 0.35, 30))
        S["splashes"].append((xj + 120, t - lt + tj + 0.9, 0.35, 31))
    g = gull_on_boat(R, 990)
    S["gulls"].append(dict(x=g[0], y=g[1], face=1 if lt < 9.6 else -1, z=120,
                           tilt=0.3 * np.sin(lt * 0.7) if lt < 9.6 else -0.2))
    return S, cam_wide()


@shot("noon_heat", 30, cues=[(1.0, "wipe"), (7.0, "fan:12"), (22.5, "sigh"), (25, "uke_doze")])
def s_noon(lt, t):
    P, S = new(t)
    P.update(rod="stowed", arms="free", hnx=905, hny=625, hfx=930, hfy=615, sweat=1.0, lid=0.4, gx=0.8, gy=0.2)
    pk(lt, [(0.5, dict(hnx=905, hny=625)), (1.5, dict(hnx=870, hny=440)), (2.4, dict(hnx=820, hny=440)),
            (3.2, dict(hnx=870, hny=440)), (4.0, dict(hnx=905, hny=625)),
            (6.0, dict(hnx=905, hny=625)), (6.8, dict(hnx=820, hny=410)), (7.4, dict(hnx=900, hny=520)),
            (20.5, dict(hnx=900, hny=520, lid=0.4)), (21.4, dict(hnx=820, hny=410)), (22.2, dict(hnx=905, hny=625)),
            (23, dict(lid=0.4)), (24.5, dict(lid=0.75)), (30, dict(lid=0.75))], P)
    P["hat"] = "hand" if 7.0 <= lt < 21.4 else "head"
    if 7.4 <= lt < 20.5:
        f = np.sin((lt - 7.4) * (9.0 - 4.0 * ramp(lt, 12, 16)))
        P["hny"] += 25 * f
        P["hat_rot"] = 0.45 * f - 0.2
        P["lid"] = 0.55
    if lt >= 24.5:
        P["head"] = doze_head(lt - 24.5)
    bobber(S, t, t - lt, BOB_FAR)
    R = A.Rig(P)
    g = gull_on_boat(R, 990)
    S["gulls"].append(dict(x=g[0], y=g[1], face=1, z=120, lid=kf(lt, [(8, 0.2), (12, 1.0)]),
                           tilt=kf(lt, [(8, 0.0), (12, 0.35)]), puff=0.2))
    return S, mix_cam(cam_med(), (1.4, (1000.0, 500.0)), lt / 30)


# ============================ ACT 3: THE BIG ONE =======================================
@shot("shadow", 14, cues=[(0.5, "deep_drone:13"), (6.0, "gull_wake"), (9.0, "squawk")])
def s_shadow(lt, t):
    P, S = new(t)
    P.update(rod="stowed", arms="free", hnx=905, hny=625, hfx=930, hfy=615, lid=0.75, head=doze_head(lt + 6))
    k = np.clip(lt / 11.0, 0, 1)
    sx = 2300 + (BOB_FAR - 40 - 2300) * sm(k)
    S["shadow"] = (sx, 830 - 40 * k, 340, 72)
    bobber(S, t, t - lt, BOB_FAR)
    R = A.Rig(P)
    g = gull_on_boat(R, 990)
    S["gulls"].append(dict(x=g[0], y=g[1] - 10 * ramp(lt, 8, 8.3), face=1, z=120,
                           lid=kf(lt, [(5.6, 1.0), (6.0, 0.0)]), puff=kf(lt, [(7.6, 0.2), (8.2, 1.0)]),
                           beak=0.9 if 9.0 < lt < 9.6 else 0.0, tilt=kf(lt, [(6, 0.35), (6.5, 0.2)])))
    return S, cam_wide()


@shot("bob_cu2", 6, cues=[(2.0, "plip"), (3.0, "bloop_big")])
def s_bob2(lt, t):
    P, S = new(t)
    S["shadow"] = (BOB_FAR - 40, 790, 340, 72)
    bobber(S, t, t - lt, BOB_FAR, twitches=(2.0,), plunge=3.0)
    if lt > 3.0:
        S["splashes"].append((BOB_FAR, t - lt + 3.0, 0.5, 41))
    S["ripples"].append((BOB_FAR, t - lt + 3.0, 1.6))
    return S, cam_bob(BOB_FAR)


@shot("hooked", 12, cues=[(0.0, "creak_big"), (0.5, "knock2"), (1.5, "grab"), (2.0, "reel_scream:10"),
                          (2.2, "flaps")], ones=[(0, 3)])
def s_hooked(lt, t):
    P, S = new(t)
    held = lt >= 1.5
    P.update(rod="held" if held else "stowed", arms="rod" if held else "free",
             hnx=905, hny=625, hfx=930, hfy=615)
    pk(lt, [(0, dict(lid=0.75, mouth_o=0.0, hat_dy=0.0, rod_bend=0.55)), (0.5, dict(lid=0.0, mouth_o=1.0, hat_dy=-40)),
            (0.9, dict(hat_dy=0.0)), (1.5, dict(rod_a=-0.35, rod_bend=0.6, mouth_o=1.0, lean=0.1)),
            (2.2, dict(grit=1.0, mouth_o=0.0, lean=-0.3, rod_a=-0.45, rod_bend=0.55)), (12, dict(lean=-0.32))], P)
    if not held:
        P["rod_bend"] = 0.55 + 0.1 * np.sin(lt * 30)
    P["bx"] = 160 * ramp(lt, 2.0, 12.0) ** 1.5
    P["roll"] += -0.06 * ramp(lt, 2, 2.5) + 0.02 * np.sin(lt * 7)
    P["lean"] += 0.02 * np.sin(lt * 23)
    wl = wl_of(t)
    S["line"] = dict(to=(2050.0, wl(2050.0) + 10), sag=0.0)
    S["shadow"] = (BOB_FAR - 40 + P["bx"] * 1.6, 790, 340, 72)
    R = A.Rig(P)
    g = gull_on_boat(R, 990)
    if lt < 2.2:
        G = dict(x=g[0], y=g[1], face=1, z=120, puff=1.0, beak=0.8)
    elif lt < 8.0:
        k = (lt - 2.2) / 5.8
        G = dict(x=g[0] + 40 * np.sin(lt * 2), y=g[1] - 150 * np.sin(np.pi * k), face=1, mode="fly",
                 flap=flap(lt, 26), z=200, beak=0.5)
    else:
        G = dict(x=g[0], y=g[1], face=1, z=120, rot=-0.2, puff=0.5)
    S["gulls"].append(G)
    return S, (1.15, (1100.0 + P["bx"] * 0.8, 500.0))


def tow_state(lt, t, T0, base_scroll):
    """Shared by the tow shots: the boat is dragged right; the world slides past."""
    P, S = new(t)
    P.update(rod="held", arms="rod", rod_a=-0.42 + 0.04 * np.sin(t * 5), rod_bend=0.6 + 0.05 * np.sin(t * 13),
             lean=-0.34 + 0.02 * np.sin(t * 23), grit=1.0, lid=0.35, hat_tilt=0.06 * np.sin(t * 17),
             cheeks=0.3 + 0.2 * np.sin(t * 31))
    P["bx"] = 160.0
    P["roll"] = -0.05 + 0.03 * np.sin(t * 4.1)
    P["bob"] = 8 * np.sin(t * 5.3)
    scroll = base_scroll + 650.0 * (t - 280.0)
    S["scroll"] = scroll
    wl = wl_of(t, scroll)
    S["line"] = dict(to=(2050.0, wl(2050.0) + 10), sag=0.0)
    # spray at the bow, a wake at the stern
    period = 0.55
    n0 = int((t - 280) / period)
    for i in range(n0 - 2, n0 + 1):
        t0 = 280 + i * period
        S["splashes"].append((1130.0 + P["bx"], t0, 0.45, 100 + i % 7))
    return P, S, scroll, wl


@shot("tow_wide", 14, cues=[(0.0, "tow_music:44"), (0.0, "rush:44")])
def s_tow_wide(lt, t):
    P, S, scroll, wl = tow_state(lt, t, t - lt, 0)
    R = A.Rig(P)
    S["gulls"].append(dict(x=1050 + 60 * np.sin(lt * 0.9), y=330 + 30 * np.sin(lt * 1.7), face=1, mode="fly",
                           flap=flap(lt, 28), z=200, rot=-0.15, beak=0.4 * (np.sin(lt * 2) > 0.7)))
    return S, cam_wide()


@shot("tow_face", 7)
def s_tow_face(lt, t):
    P, S, scroll, wl = tow_state(lt, t, t - lt, 0)
    return S, cam_face(160.0, 2.2)


@shot("tow_leap", 11, cues=[(3.0, "splash_big"), (4.1, "gasp"), (5.6, "splash_big")], ones=[(2.8, 6.0)])
def s_tow_leap(lt, t):
    P, S, scroll, wl = tow_state(lt, t, t - lt, 0)
    pk(lt, [(3.6, dict(lid=0.35, mouth_o=0.0, grit=1.0)), (4.0, dict(lid=0.0, mouth_o=1.0, grit=0.0)),
            (6.5, dict(lid=0.0, mouth_o=1.0)), (7.3, dict(lid=0.35, mouth_o=0.0, grit=1.0))], P)
    if 3.0 <= lt < 5.6:
        k = (lt - 3.0) / 2.6
        x = 1480 + 420 * k
        y = (1 - k) ** 2 * 820 + 2 * (1 - k) * k * 120 + k * k * 820
        ang = np.arctan2(2 * (1 - k) * (120 - 820) + 2 * k * (820 - 120), 420) + 0.1
        S["bigfish"] = [dict(c=(x, y), ang=ang, flap=0.3 * np.sin(lt * 9))]
    S["splashes"].append((1480.0, t - lt + 3.0, 2.2, 51))
    S["splashes"].append((1900.0, t - lt + 5.6, 2.4, 52))
    S["ripples"].append((1900.0, t - lt + 5.7, 2.2))
    S["gulls"].append(dict(x=1000 + 40 * np.sin(lt * 0.9), y=320, face=1, mode="fly", flap=flap(lt, 28), z=200,
                           puff=1.0 if 4 < lt < 7 else 0.0, beak=0.8 if 4 < lt < 6 else 0.0))
    return S, cam_wide()


@shot("tow_dark", 10, cues=[(4.0, "worried")])
def s_tow_dark(lt, t):
    P, S, scroll, wl = tow_state(lt, t, t - lt, 0)
    pk(lt, [(3.0, dict(gx=0.9, gy=0.25, head=0.0, brow=0.0, frown=0.0, grit=1.0)),
            (4.0, dict(gx=0.2, gy=-1.0, head=-0.2, brow=1.0, frown=0.6, grit=0.0)),
            (7.0, dict(gx=0.2, gy=-1.0, head=-0.2, brow=1.0)), (8.0, dict(gx=0.9, gy=0.25, head=0.0, grit=1.0, brow=0.0))], P)
    S["gulls"].append(dict(x=1100 + 40 * np.sin(lt), y=360, face=1, mode="fly", flap=flap(lt, 28), z=200, rot=-0.2))
    return S, cam_med(160.0)


@shot("snap", 14, cues=[(3.0, "snap"), (3.1, "boing"), (3.4, "crash"), (6.5, "groan"), (9.0, "thunder_far")],
      ones=[(2.8, 6.0)])
def s_snap(lt, t):
    if lt < 3.0:
        P, S, scroll, wl = tow_state(lt, t, t - lt, 0)
        S["gulls"].append(dict(x=1100, y=360, face=1, mode="fly", flap=flap(lt, 28), z=200))
        return S, cam_wide()
    P, S = new(t)
    # the world coasts to a stop
    d = lt - 3.0
    v = 650.0
    scroll = 650.0 * (t - d - 280.0) + v * (1 - np.exp(-2.5 * d)) / 2.5
    S["scroll"] = scroll
    wl = wl_of(t, scroll)
    P["bx"] = 160.0 - 160 * ramp(lt, 6, 13)
    P.update(rod="held", arms="rod", rod_bend=-0.25 * np.exp(-d * 3) * np.cos(d * 25) + 0.03)
    pk(lt, [(3.0, dict(lean=-0.34, rod_a=-0.42, sink=0.0, lid=0.0, mouth_o=1.0, hat_dy=0.0, hat_tilt=0.0)),
            (3.4, dict(lean=-0.9, rod_a=-1.8, sink=40.0, hat_dy=-120.0)),
            (3.8, dict(sink=150.0, lean=-0.9)), (4.6, dict(hat_dy=-40.0)), (5.2, dict(hat_dy=0.0, hat_tilt=0.5)),
            (6.4, dict(sink=150.0, lean=-0.6, lid=0.5, mouth_o=0.0)),
            (8.0, dict(sink=0.0, lean=0.0, rod_a=-1.0, lid=0.5, gx=0.4, gy=-0.6, hat_tilt=0.45)),
            (10.5, dict(lid=0.3, gx=0.6, gy=-1.0, frown=0.6, hat_tilt=0.45))], P)
    P["roll"] += 0.10 * np.exp(-d * 1.5) * np.cos(d * 4)
    S["line"] = dict(kind="dangle", len=70, t=lt)
    R = A.Rig(P)
    g = gull_on_boat(R, 990)
    if lt < 7.5:
        k = (lt - 3.0) / 4.5
        G = dict(x=1100 + 700 * np.sin(np.pi * k) * (1 - k) + (g[0] - 1100) * sm(k),
                 y=360 - 120 * np.sin(np.pi * k) + (g[1] - 360) * sm(k), face=1 if k < 0.45 else -1,
                 mode="fly", flap=flap(lt, 22), z=200)
    else:
        G = dict(x=g[0], y=g[1], face=-1, z=120, tilt=-0.3)
    S["gulls"].append(G)
    return S, cam_wide()


@shot("raindrop_face", 9, cues=[(3.0, "drip"), (3.1, "blink")])
def s_raindrop(lt, t):
    P, S = new(t)
    P.update(rod="held", arms="rod", rod_a=-1.0, hat_tilt=0.45, lid=0.3, frown=0.6, gx=0.6, gy=-1.0)
    pk(lt, [(2.9, dict(lid=0.3, gx=0.6, gy=-1.0, head=0.0, mouth_o=0.0)), (3.1, dict(lid=1.0)),
            (3.5, dict(lid=0.0, gx=0.3, gy=-1.0, head=-0.25, mouth_o=0.5, brow=1.0)),
            (6.5, dict(mouth_o=0.0, frown=0.9, brow=1.0)), (9, dict(frown=0.9))], P)
    S["line"] = dict(kind="dangle", len=70, t=lt)
    R = A.Rig(P)
    nose = R.headf([880, 455])
    if lt < 3.0:
        k = lt / 3.0
        S["fish"] = []
        S["drop"] = (nose[0], nose[1] - 500 * (1 - k))
    return S, cam_face(0.0, 2.6)


# ============================== ACT 4: THE STORM ======================================
@shot("storm_wide", 30, cues=[(0.0, "storm:62")])
def s_storm(lt, t):
    P, S = new(t)
    P.update(rod="stowed", arms="free", hnx=930, hny=690, hfx=960, hfy=680, wet=1.0, grit=1.0, lid=0.5,
             hat_tilt=0.08 * np.sin(t * 3))
    P["lean"] = 0.05 * np.sin(t * 1.9)
    x = 1250 + 350 * np.sin(lt * 0.5) - 900 * ramp(lt, 24, 30)
    y = 280 + 120 * np.sin(lt * 0.8)
    S["gulls"].append(dict(x=x, y=y, face=-1 if np.cos(lt * 0.5) > 0 else 1, mode="fly", flap=flap(lt, 30),
                           z=200, rot=0.6 * np.sin(lt * 1.3), wet=1.0))
    return S, cam_wide()


@shot("gull_blown_in", 15, cues=[(1.2, "thud_soft"), (7.0, "squeak")], ones=[(0, 1.6)])
def s_blown_in(lt, t):
    P, S = new(t)
    P.update(rod="stowed", arms="free", hnx=930, hny=690, hfx=960, hfy=680, wet=1.0, lid=0.5, grit=1.0)
    pk(lt, [(1.2, dict(grit=1.0, gx=0.9, gy=0.25, brow=0.0)), (2.0, dict(grit=0.0, gx=0.4, gy=1.0, brow=1.0, lid=0.0)),
            (9.0, dict(brow=1.0, frown=0.5)), (12.0, dict(brow=0.7, frown=0.0, lid=0.3))], P)
    R = A.Rig(P)
    floor = gull_on_boat(R, 960)
    if lt < 1.2:
        k = lt / 1.2
        S["gulls"].append(dict(x=1700 + (floor[0] - 1700) * k, y=150 + (floor[1] - 150) * k ** 2, face=-1,
                               mode="fly", flap=flap(lt, 30), z=200, rot=lt * 9, wet=1.0))
    else:
        sh = np.sin(lt * 60) * 1.5
        S["gulls"].append(dict(x=floor[0] + sh, y=floor[1], face=-1, z=120, wet=1.0, puff=-0.2,
                               tilt=kf(lt, [(6, 0.0), (7, -0.45)]), beak=0.35 if 7.0 < lt < 7.5 else 0.0,
                               lid=0.3))
    return S, (1.5, (950.0, 520.0))


@shot("shelter", 17, cues=[(2.0, "rustle"), (8.0, "uke_friend")])
def s_shelter(lt, t):
    P, S = new(t)
    P.update(rod="stowed", arms="free", hnx=930, hny=690, hfx=960, hfy=680, wet=1.0, lid=0.3, brow=0.7,
             gx=0.4, gy=1.0)
    pk(lt, [(0.5, dict(hnx=930, hny=690)), (1.6, dict(hnx=830, hny=400)), (2.2, dict(hnx=830, hny=400)),
            (3.6, dict(hnx=975, hny=592)), (10.0, dict(grin=0.0, brow=0.7)), (11.0, dict(grin=0.45, brow=0.3)),
            (17.0, dict(grin=0.6))], P)
    P["hat"] = "hand" if lt >= 2.0 else "head"
    R = A.Rig(P)
    floor0 = gull_on_boat(R, 960)
    floor1 = gull_on_boat(R, 940)
    k = ramp(lt, 11, 13)
    S["gulls"].append(dict(x=floor0[0] + (floor1[0] - floor0[0]) * k, y=floor0[1], face=-1, z=120, wet=1.0,
                           tilt=kf(lt, [(6, 0.0), (7, -0.6), (9, -0.6), (9.6, -0.3)]),
                           lid=kf(lt, [(12, 0.3), (14, 0.75)]), puff=kf(lt, [(12, -0.2), (14, 0.3)])))
    return S, (1.8, (930.0, 540.0))


@shot("storm_eases", 33, cues=[(20.0, "birds_return")])
def s_eases(lt, t):
    P, S = new(t)
    P.update(rod="stowed", arms="free", hnx=975, hny=592, hfx=960, hfy=680, wet=1.0 - 0.5 * ramp(lt, 15, 33),
             lid=0.45, grin=0.4, gx=0.4, gy=1.0, hat="hand")
    R = A.Rig(P)
    fl = gull_on_boat(R, 940)
    S["gulls"].append(dict(x=fl[0], y=fl[1], face=-1, z=120, wet=1.0 - 0.5 * ramp(lt, 15, 33), lid=0.75, puff=0.3))
    return S, mix_cam(cam_wide(), (1.15, (980.0, 520.0)), lt / 33)


@shot("sun_breaks", 15, cues=[(8.0, "shake"), (10.0, "hop"), (11.5, "uke_sunset")], ones=[(7.8, 9.8)])
def s_sun_breaks(lt, t):
    P, S = new(t)
    P.update(rod="stowed", arms="free", hnx=975, hny=592, hfx=960, hfy=680, hat="hand", wet=0.5 * (1 - ramp(lt, 0, 15)))
    pk(lt, [(0, dict(hnx=975, hny=592, gx=0.4, gy=1.0, lid=0.45, grin=0.4)), (1.5, dict(hnx=940, hny=600)),
            (3.0, dict(gx=0.9, gy=-0.6, lid=0.45, head=-0.12)), (4.5, dict(hnx=830, hny=400)),
            (6.0, dict(hnx=830, hny=400)), (7.0, dict(hnx=930, hny=690, head=0.0)),
            (11.0, dict(gx=1.0, gy=-0.1, grin=0.6, lid=0.35))], P)
    P["hat"] = "hand" if lt < 6.0 else "head"
    R = A.Rig(P)
    fl = gull_on_boat(R, 940)
    rail = gull_on_boat(R, 945)
    G = dict(face=-1 if lt < 11 else 1, z=120)
    if lt < 10.0:
        G["x"], G["y"] = fl
        if 8.0 < lt < 9.6:
            G["x"] += 5 * np.sin(lt * 70)
            G["puff"] = 1.0
            G["rot"] = 0.2 * np.sin(lt * 50)
            for i in range(10):
                a = i / 10 * 2 * np.pi
                rr = 30 + 90 * ((lt - 8.0) % 0.5) / 0.5
                S.setdefault("drops", []).append((fl[0] + rr * np.cos(a), fl[1] - 10 + rr * 0.7 * np.sin(a)))
        G["wet"] = 1 - ramp(lt, 8, 9.6)
        G["lid"] = kf(lt, [(4, 0.75), (5, 0.0)])
    else:
        G["x"], G["y"] = hop(fl, rail, (lt - 10.0) / 0.6, 20)
    S["gulls"].append(G)
    return S, (1.35, (1000.0, 500.0))


# ============================== ACT 5: SUNSET =========================================
@shot("new_bobber", 15, cues=[(4.0, "peck"), (5.0, "peck"), (6.2, "peck"), (9.0, "laugh")])
def s_new_bobber(lt, t):
    P, S = new(t)
    pk(lt, [(0, dict(rod_a=-0.62, grin=0.3, gx=1.0, gy=0.3)), (2.5, dict(rod_a=-1.25, gx=1.0, gy=-0.2)),
            (8.5, dict(grin=0.4, cheeks=0.0)), (9.2, dict(grin=1.0, cheeks=0.6, lid=0.4)), (15, dict(grin=1.0))], P)
    if 9.2 < lt < 13:
        P["head"] = 0.04 * np.sin(lt * 16)
    R = A.Rig(P)
    tip = R.rod()[-1]
    peck = 0.0
    for tp in (4.0, 5.0, 6.2):
        if 0 < lt - tp < 0.5:
            peck = np.sin(np.pi * (lt - tp) / 0.5)
    sw = 0.25 * np.sin(lt * 2.2) * np.exp(-lt * 0.2) + 0.5 * peck * 0.4
    hang = tip + 120 * np.array([np.sin(sw), np.cos(sw)])
    S["bobber"] = (hang[0], hang[1] + 28)
    S["line"] = dict(to=hang, sag=0)
    rail = gull_on_boat(R, 945)
    S["gulls"].append(dict(x=rail[0] + 18 * peck, y=rail[1], face=1, z=120,
                           tilt=kf(lt, [(2.5, 0.0), (3.2, -0.5)]) + 0.3 * peck, beak=0.6 * peck))
    return S, (1.45, (1000.0, 470.0))


@shot("cast_sunset", 10, cues=[(2.75, "whoosh_small"), (3.9, "plop")], ones=[(1.4, 4.0)])
def s_cast_sunset(lt, t):
    P, S = new(t)
    a, k = cast_motion(lt, 2.0, 2.6, 3.9, start=-1.25)
    P.update(rod_a=a, grin=0.5, lid=0.3)
    wl = wl_of(t)
    R = A.Rig(P)
    if k is not None:
        flying_bobber(S, R, k, (BOB, wl(BOB) - 6), wl)
    elif lt >= 3.9:
        bobber(S, t, t - lt, BOB)
        S["ripples"].append((BOB, t - lt + 3.9, 0.9))
    else:
        S["line"] = dict(to=R.rod()[-1] + np.array([4, 92]), sag=0)
        S["bobber"] = tuple(R.rod()[-1] + np.array([4, 120]))
    rail = gull_on_boat(R, 945)
    S["gulls"].append(dict(x=rail[0], y=rail[1], face=1, z=120, tilt=kf(lt, [(2.6, 0.0), (3.0, -0.4), (4.0, 0.1)])))
    return S, cam_med()


@shot("together", 20, cues=[(9.0, "yawn"), (9.4, "gull_yawn"), (12.0, "uke_doze")])
def s_together(lt, t):
    P, S = new(t)
    pk(lt, [(0, dict(lid=0.25, grin=0.4, gx=1.0, gy=0.1)), (8.6, dict(lid=0.25, mouth_o=0.0)),
            (9.2, dict(mouth_o=1.0, lid=0.9, head=-0.12)), (10.6, dict(mouth_o=1.0, lid=0.9)),
            (11.2, dict(mouth_o=0.0, lid=0.55, head=0.0, grin=0.3))], P)
    if lt > 12:
        P["head"] = doze_head(lt - 12)
        P["lid"] = 0.65
    bobber(S, t, t - lt, BOB)
    R = A.Rig(P)
    rail = gull_on_boat(R, 945)
    G = dict(x=rail[0], y=rail[1], face=1, z=120)
    G["beak"] = 1.0 if 9.4 < lt < 10.8 else 0.0
    G["tilt"] = -0.4 if 9.4 < lt < 10.8 else (0.3 * np.clip(np.sin((lt - 12) * 0.9), 0, 1) ** 2 if lt > 12 else 0.0)
    G["lid"] = 0.9 if 9.4 < lt < 10.8 else (0.7 if lt > 12 else 0.0)
    S["gulls"].append(G)
    return S, (1.5, (1050.0, 520.0))


R_TW, R_PL, R_WAKE, R_ST, R_YANK, R_LAND = 2.0, 3.4, 3.52, 3.85, 5.55, 6.85
R_FLOPS = (7.35, 7.85, 8.35)


@shot("reprise", 20, cues=[(2.0, "plip"), (2.6, "plip"), (3.4, "bloop"), (3.52, "knock2"), (3.85, "reel_strain:1.7"),
                           (5.45, "whoosh"), (5.55, "splash_small"), (5.65, "slide_whistle:1.2"),
                           (6.85, "thwop"), (7.53, "slap"), (8.03, "slap"), (8.53, "slap"), (9.0, "uke_grin")],
      ones=[(5.45, 7.3)])
def s_reprise(lt, t):
    P, S = new(t)
    wake = ramp(lt, R_WAKE, R_WAKE + 0.12)
    strain = ramp(lt, R_ST, R_ST + 0.5) * (1 - ramp(lt, R_YANK, R_YANK + 0.08))
    yank = ramp(lt, R_YANK - 0.05, R_YANK + 0.18)
    settle = ramp(lt, R_LAND + 0.1, R_LAND + 0.9)
    P["head"] = doze_head(lt + 8) * (1 - wake) + 0.08 * strain - 0.2 * ramp(lt, 8.0, 8.3)
    if R_YANK < lt < R_LAND + 0.2:
        P["head"] += -0.55 * np.sin(np.pi * np.clip((lt - R_YANK) / (R_LAND - R_YANK + 0.2), 0, 1)) ** 0.7
    P["head"] += 0.10 * np.exp(-max(lt - R_LAND, 0) * 7) * (lt > R_LAND)
    P["lean"] = (-0.24 - 0.1 * ramp(lt, R_ST, R_YANK)) * strain - 0.3 * yank * (1 - settle) - 0.06 * settle \
        + 0.012 * np.sin(lt * 61) * strain
    P["lid"] = min(0.65 * (1 - wake) + 0.65 * ramp(lt, R_ST, R_ST + 0.3) * (1 - ramp(lt, R_YANK - 0.1, R_YANK))
                   + 0.25 * ramp(lt, 9.0, 9.35) + 0.9 * np.clip(1 - abs(lt - (R_LAND + 0.06)) / 0.12, 0, 1), 0.95)
    gx, gy = (0.55, 0.25) if lt < R_WAKE else (0.9, 0.25)
    if R_YANK < lt < R_LAND:
        k = (lt - R_YANK) / (R_LAND - R_YANK)
        gx, gy = 0.8 - 1.3 * k, -0.8
    if lt >= R_LAND:
        gx, gy = 0.2, -0.2
    lu = ramp(lt, 8.0, 8.25)
    P["gx"], P["gy"] = gx * (1 - lu) - 0.15 * lu, gy * (1 - lu) - 1.0 * lu
    P["mouth_o"] = ramp(lt, R_WAKE, R_WAKE + 0.1) * (1 - ramp(lt, R_ST - 0.05, R_ST + 0.1)) \
        + ramp(lt, R_YANK + 0.25, R_YANK + 0.4) * (1 - ramp(lt, R_LAND + 0.05, R_LAND + 0.2))
    P["grit"] = strain
    P["grin"] = ramp(lt, 9.0, 9.4)
    P["rod_a"] = -0.62 + 0.22 * ramp(lt, R_PL, R_PL + 0.12) * (1 - strain) * (lt < R_ST + 0.3) + 0.12 * strain \
        - 1.05 * yank * (1 - settle) - 0.62 * settle
    P["rod_bend"] = 0.03 + 0.12 * ramp(lt, R_PL, R_PL + 0.1) * (1 - strain) + 0.42 * strain + 0.10 * settle
    P["roll"] += 0.045 * ramp(lt, R_PL, R_ST + 0.4) * (1 - ramp(lt, R_YANK - 0.05, R_YANK + 0.1)) \
        - 0.05 * np.exp(-max(lt - R_YANK, 0) * 4) * (lt > R_YANK)
    P["bob"] += 7 * np.exp(-max(lt - R_LAND, 0) * 5) * (lt > R_LAND)
    if lt > R_LAND:
        P["hat_sq"] = 0.35 * np.exp(-(lt - R_LAND) * 6) * np.cos((lt - R_LAND) * 18)
    wl = wl_of(t)
    R = A.Rig(P)
    tip = R.rod()[-1]
    if lt < R_YANK:
        bobber(S, t, t - lt, BOB, twitches=(R_TW, R_TW + 0.6), plunge=R_PL)
    else:
        S["splashes"].append((BOB - 10, t - lt + R_YANK, 1.0, 5))
        S["ripples"].append((BOB - 10, t - lt + R_YANK, 1.6))
        top = R.hat_top() + np.array([0, -6])
        if lt < R_LAND:
            k = (lt - R_YANK) / (R_LAND - R_YANK)
            p0 = np.array([BOB - 10, 770.0])
            x = p0[0] + (top[0] - p0[0]) * k
            y = (1 - k) ** 2 * p0[1] + 2 * (1 - k) * k * (2 * 175 - (p0[1] + top[1]) / 2) + k ** 2 * top[1]
            fs = dict(kind="hero", c=(x, y), ang=-np.pi / 2 + k * 2.5 * np.pi, flap=0.5 * np.sin(lt * 40))
        else:
            fs = hat_fish(t, lt, R_LAND, R, flops=R_FLOPS)
        S["fish"].append(fs)
        mouth = np.asarray(fs["c"]) + 57 * np.array([np.cos(fs["ang"]), np.sin(fs["ang"])])
        S["line"] = dict(to=mouth, sag=40 if lt < R_LAND else 90, sx=0 if lt < R_LAND else 10)
    rail = gull_on_boat(R, 945)
    G = dict(x=rail[0], y=rail[1], face=1, z=120)
    G["lid"] = 0.7 * (1 - ramp(lt, R_WAKE, R_WAKE + 0.1))
    G["puff"] = 0.8 * ramp(lt, R_WAKE, R_WAKE + 0.1) * (1 - ramp(lt, 5, 6))
    if lt > R_YANK:
        G["face"] = 1 if lt < 6.3 else -1
        G["tilt"] = kf(lt, [(5.6, 0.0), (6.2, -0.8), (7.0, -0.6), (9.0, -0.5)])
    if lt > 10:
        G["beak"] = 0.3 * (np.sin(lt * 3) > 0.8)
    S["gulls"].append(G)
    c0 = cam_med()
    c1 = (2.0, (880.0, 470.0))
    return S, mix_cam(c0, c1, (lt - 8.0) / 2.6)


@shot("share", 20, cues=[(3.0, "squelch"), (12.0, "uke_friend"), (13.4, "gulp"), (16.0, "coo"), (17.0, "laugh")])
def s_share(lt, t):
    P, S = new(t)
    P.update(rod="stowed", arms="free", hnx=905, hny=625, hfx=930, hfy=615)
    pk(lt, [(0, dict(hnx=905, hny=625, grin=1.0, lid=0.35, gx=-0.15, gy=-1.0)), (1.6, dict(hnx=815, hny=360)),
            (3.0, dict(hnx=815, hny=360)), (4.6, dict(hnx=905, hny=500, gx=1.0, gy=0.5)),
            (7.0, dict(grin=1.0, gx=1.0, gy=0.5)), (8.0, dict(gx=1.0, gy=0.9, grin=0.5, brow=0.6)),
            (10.0, dict(hnx=905, hny=500)), (11.6, dict(hnx=960, hny=560, grin=0.6)),
            (13.4, dict(hnx=960, hny=560)), (14.4, dict(hnx=905, hny=625)),
            (16.5, dict(grin=0.6, cheeks=0.0)), (17.2, dict(grin=1.0, cheeks=0.7, lid=0.45, brow=0.0))], P)
    P["item"] = "hero" if 3.0 <= lt < 13.0 else None
    R = A.Rig(P)
    if lt < 3.0:
        S["fish"].append(hat_fish(t, lt + 12, 0, R))
    rail = gull_on_boat(R, 945)
    G = dict(x=rail[0], y=rail[1], face=-1, z=120)
    G["tilt"] = kf(lt, [(4, -0.5), (6, -0.2), (8, 0.3), (9, -0.3), (12, -0.3), (12.6, 0.2)])
    if 12.6 <= lt < 13.0:
        G["x"] -= 25
    if 13.0 <= lt < 14.0:
        G["item"] = "hero"
        G["tilt"] = -0.7
    G["puff"] = kf(lt, [(13.6, 0.0), (14.0, 0.7), (15.5, 0.1)])
    if lt > 15.5:
        k = ramp(lt, 15.5, 16.5)
        G["x"] -= 30 * k
        G["rot"] = -0.25 * k
        G["lid"] = 0.6 * k
    S["gulls"].append(G)
    return S, (1.9, (900.0, 500.0))


@shot("content_face", 15, cues=[(0.0, "uke_sunset")])
def s_content(lt, t):
    P, S = new(t)
    P.update(rod="stowed", arms="free", hnx=905, hny=625, hfx=930, hfy=615, grin=0.7, cheeks=0.5, gx=1.0, gy=-0.05)
    pk(lt, [(0, dict(lid=0.3)), (5, dict(lid=0.3)), (5.3, dict(lid=1.0)), (5.6, dict(lid=0.3)), (12, dict(lid=0.55))], P)
    return S, mix_cam(cam_face(0.0, 2.3), cam_face(0.0, 2.6), lt / 15)


# ============================== ACT 6: HOME ============================================
@shot("row_home", 32, cues=[(1.0, "hop"), (3.0, "lantern")] + [(lt, "oar") for lt in np.arange(6.3, 31, 1.7)])
def s_row_home(lt, t):
    P, S = new(t)
    rowing = lt >= 5.5
    P.update(rod="stowed", arms="oars" if rowing else "free", hnx=905, hny=625, hfx=930, hfy=615,
             row=max(lt - 5.5, 0) / 1.7, grin=0.6, lid=0.3)
    if rowing:
        P["lean"] = -0.07 * np.cos(P["row"] * 2 * np.pi) - 0.04
    P["bx"] = -1500 * ramp(lt, 6.0, 31.0) ** 1.15
    S["lantern"] = ramp(lt, 3.0, 4.0)
    S["home"] = True
    R = A.Rig(P)
    rail = gull_on_boat(R, 945)
    top = R.hat_top() + np.array([0, -28])
    if lt < 1.0:
        gp = rail
    elif lt < 1.7:
        gp = hop(rail, top, (lt - 1.0) / 0.7, 60)
    else:
        gp = tuple(top)
    S["gulls"].append(dict(x=gp[0], y=gp[1], face=1, z=260, lid=0.4 * ramp(lt, 3, 6)))
    return S, cam_wide()


@shot("the_end", 13, cues=[(1.0 + 0.25 * i, "plop_letter") for i in range(7) if "THE END"[i] != " "] + [(3.2, "uke_end")])
def s_end(lt, t):
    P, S = new(t)
    S["noboat"] = True
    S["home"] = True
    txt = "THE END"
    offs = []
    for i, ch in enumerate(txt):
        ti = 1.0 + 0.25 * i
        if lt < ti:
            offs.append((0, 0, 0, 0))
            continue
        k = (lt - ti) / 0.45
        dy = -520 * (1 - k) ** 2 if k < 1 else -16 * abs(np.sin(np.pi * (lt - ti - 0.45) / 0.25)) * np.exp(-(lt - ti - 0.45) * 6)
        offs.append((0, dy, 0, 1))
    S["text"] = (txt, 960, 330, 120, offs)
    S["fade"] = 1 - ramp(lt, 11.0, 12.9)
    return S, cam_wide()


# ---- timeline -------------------------------------------------------------------
t0 = 0.0
for s in SHOTS:
    s["start"] = t0
    t0 += s["dur"]
DUR = t0
assert abs(DUR - 600) < 1e-6, DUR


def find(t):
    for s in SHOTS:
        if s["start"] <= t < s["start"] + s["dur"]:
            return s
    return SHOTS[-1]


def on_ones(t):
    s = find(t)
    lt = t - s["start"]
    return any(a <= lt < b for a, b in s["ones"])


def state(t):
    s = find(t)
    lt = t - s["start"]
    S, cam = s["fn"](lt, t)
    return S, cam
