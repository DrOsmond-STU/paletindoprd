"""Frame assembly: a shot gives a state; this draws world + cast + props for it."""
import numpy as np
from clay import Frame, finish
import world as Wd
import actors as A


def base_pose(t):
    P = dict(A.DEFAULT_POSE)
    storm = Wd.tod(t)["storm"]
    P["bob"] = 6 * (1 + 2.5 * storm) * np.sin(2 * np.pi * t / 2.7)
    P["roll"] = 0.022 * (1 + 4 * storm) * np.sin(2 * np.pi * t / 3.3 + 1.0)
    return P


def kf(lt, keys):
    """Ease between (time, value) keys; hold outside."""
    if lt <= keys[0][0]:
        return keys[0][1]
    for (t0, v0), (t1, v1) in zip(keys[:-1], keys[1:]):
        if lt <= t1:
            if isinstance(v0, str) or v0 is None or isinstance(v1, str) or v1 is None:
                return v0
            k = A.sm((lt - t0) / max(t1 - t0, 1e-6))
            if isinstance(v0, tuple):
                return tuple(a + (b - a) * k for a, b in zip(v0, v1))
            return v0 + (v1 - v0) * k
    return keys[-1][1]


def pk(lt, keys, P):
    """Pose keys: [(t, {param: value})]; each param eases between the keys that set it."""
    names = set()
    for _, d in keys:
        names |= set(d)
    for nm in names:
        ks = [(t, d[nm]) for t, d in keys if nm in d]
        P[nm] = kf(lt, ks)
    return P


def gull_on_boat(R, lx, dy=0.0):
    p = R.boat([lx, 652 + dy])
    return float(p[0]), float(p[1])


def draw_state(F, t, S, pose_idx):
    o = Wd.tod(t)
    scroll = S.get("scroll", 0.0)
    P = S["P"]
    wl = lambda x: Wd.sea_y(x, t, scroll=scroll, storm=o["storm"])
    rng = np.random.default_rng(pose_idx * 7 + 3)
    j = lambda: rng.normal(0, 0.6, 2)
    Wd.draw_sky(F, t, o, scroll=scroll, home=S.get("home", False))
    Wd.draw_bolt(F, t)
    Wd.draw_sea(F, t, o, scroll=scroll, shadow=S.get("shadow"))
    for fs in S.get("bigfish", []):
        fs = dict(fs)
        fs["clip"] = lambda x: wl(x) + 4
        A.draw_fish(F, fs, kind="big", z=-60)
    R = A.Rig(P)
    tip = None
    if not S.get("noboat"):
        A.draw_boat_back(F, R, P, wl, lantern=S.get("lantern", 0.0))
        if P["visible"] > 0.5:
            A.draw_man(F, R, P, t, j)
        A.draw_boat(F, R, P, wl)
        if P["arms"] == "oars":
            A.draw_oar(F, R, P, wl)
        else:   # the oar lies along the boat
            F.capsule(R.boat([640, 684]), R.boat([900, 680]), 5, 96, A.C["oar"], seed=94)
            F.ellipsoid(R.boat([612, 685]), 34, 10, 97, 7, A.C["oar"], rot=P["roll"], seed=95)
        if P["rod"] != "none":
            tip = A.draw_rod(F, R, P, S.get("line"), wl)
    for G in S.get("gulls", []):
        A.draw_gull(F, G, t)
    if S.get("drop") is not None:
        F.ellipsoid(S["drop"], 6, 8, 400, 6, A.C["splash"], spec=1.0, thick=-1)
    for d in S.get("drops", []):
        F.sphere(d, 4, 300, A.C["splash"], spec=1.0, thick=-1)
    if S.get("bobber") is not None:
        A.draw_bobber(F, S["bobber"], wl)
    for fs in S.get("fish", []):
        A.draw_fish(F, fs, kind=fs.get("kind", "hero"), z=fs.get("z", 230))
    if S.get("boot") is not None:
        b = S["boot"]
        A.draw_boot(F, b["top"], b.get("swing", 0.0), drip_t=b.get("drip"))
    if S.get("sandwich") is not None:
        sw = S["sandwich"]
        A.draw_sandwich(F, sw["p"], sw.get("ang", 0.0), sw.get("z", 230))
    for (x, t0, big) in S.get("ripples", []):
        A.ripple(F, x, wl(x), t - t0, big, life=1.0 if big < 1.5 else 0.8)
    for (x, t0, sc, seed) in S.get("splashes", []):
        A.splash(F, x, wl, t - t0, seed=seed, scale=sc)
    if S.get("text") is not None:
        A.draw_text(F, *S["text"])
    Wd.draw_rain(F, t, o, pose_idx)
    return Wd.lighting(o), R, tip


def render_state(t, S, cam, W, H, pose_idx):
    zoom, center = cam
    rng = np.random.default_rng(1000 + pose_idx)
    F = Frame(W, H, boil=tuple(rng.uniform(0, 3, 2)), zoom=zoom, center=center)
    lt, _, _ = draw_state(F, t, S, pose_idx)
    col = F.shade(lt)
    flick = 1 + rng.normal(0, 0.012)
    img = finish(col, grain_seed=pose_idx, flicker=flick)
    fade = S.get("fade", 1.0)
    if fade < 1:
        img = (img.astype(np.float32) * fade).astype(np.uint8)
    return img
