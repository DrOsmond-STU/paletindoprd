"""The world: time of day, sky, sun and moon, clouds, hills, sea, rain, lightning.

Everything here is keyed by film time t (seconds), so the day moves on under
every shot whatever the camera is doing.
"""
import numpy as np
from clay import hexc, VW, VH

# ---- time of day: keyframes over film time ---------------------------------
# (t, sky_top, sky_bottom, sea_far, sea_near, key_rgb, key_gain, L, sky_amb, cloud, storm, night)
TOD = [
    (0,   "#1d2a52", "#e79a78", "#2c4a78", "#1a3156", "#ffb27a", 1.1, (-0.85, -0.20, 0.50), "#5a5f8a", "#e9b9a8", 0.0, 0.35),
    (25,  "#3f6aa0", "#f2b98a", "#356a9c", "#1f4572", "#ffc690", 1.7, (-0.75, -0.40, 0.55), "#6f7fae", "#f7d9c6", 0.0, 0.0),
    (70,  "#7cb0da", "#f6d4a6", "#3a76a6", "#1f4a78", "#ffe0b0", 2.15, (-0.60, -0.62, 0.68), "#6b84b4", "#fbefdc", 0.0, 0.0),
    (230, "#5d9edc", "#d5e8f2", "#3a7cb0", "#225486", "#fff4e4", 2.45, (-0.25, -0.90, 0.60), "#7090c0", "#fdf8ef", 0.0, 0.0),
    (285, "#6b93bd", "#c9d6de", "#3a6f9c", "#21507e", "#fff0dc", 2.2, (-0.20, -0.90, 0.62), "#7088aa", "#e9ecee", 0.15, 0.0),
    (318, "#3e4b5e", "#7c8792", "#3b5f78", "#203d52", "#cfd8e8", 1.25, (-0.30, -0.85, 0.62), "#5a6578", "#8e98a4", 0.6, 0.0),
    (345, "#232b38", "#4d5864", "#34505c", "#1b2f3a", "#e4e2dc", 1.2, (-0.30, -0.85, 0.62), "#4a5666", "#59636e", 1.0, 0.0),
    (405, "#28323f", "#56616c", "#34505c", "#1b2f3a", "#e4e2dc", 1.2, (-0.30, -0.85, 0.62), "#4a5666", "#5d6772", 1.0, 0.0),
    (440, "#4b5f88", "#e5a77a", "#3a5f8e", "#203f66", "#ffc489", 1.8, (0.70, -0.40, 0.62), "#6a6f96", "#e7c0b0", 0.25, 0.0),
    (460, "#4a63a0", "#ffb46a", "#3c6294", "#21426c", "#ffbe7a", 2.3, (0.72, -0.35, 0.60), "#70709a", "#ffd2b0", 0.0, 0.0),
    (545, "#3d4f8e", "#ff9a5c", "#38598a", "#1e3c64", "#ffa868", 2.0, (0.80, -0.22, 0.55), "#6a6694", "#f9b89a", 0.0, 0.0),
    (568, "#202a5a", "#c56f6a", "#22385e", "#132443", "#c79aa8", 1.1, (0.60, -0.50, 0.62), "#4a4f7e", "#8a7c96", 0.0, 0.5),
    (585, "#0a1230", "#243566", "#162a4e", "#0c1a34", "#9fb6ff", 0.95, (0.45, -0.70, 0.62), "#2f3a68", "#3a4468", 0.0, 1.0),
    (600, "#0a1230", "#243566", "#162a4e", "#0c1a34", "#9fb6ff", 0.95, (0.45, -0.70, 0.62), "#2f3a68", "#3a4468", 0.0, 1.0),
]

LIGHTNING = [331.0, 352.5, 361.0, 371.8, 384.0, 396.5, 412.0, 426.0]


def _lerp(a, b, k):
    return a + (b - a) * k


def tod(t):
    t = float(np.clip(t, 0, 600))
    for i in range(len(TOD) - 1):
        if TOD[i][0] <= t <= TOD[i + 1][0]:
            A, B = TOD[i], TOD[i + 1]
            break
    k = (t - A[0]) / max(B[0] - A[0], 1e-6)
    k = k * k * (3 - 2 * k)
    o = {}
    names = ["top", "bot", "sea_far", "sea_near"]
    for j, nm in enumerate(names):
        o[nm] = _lerp(hexc(A[1 + j]), hexc(B[1 + j]), k)
    o["key"] = _lerp(hexc(A[5]), hexc(B[5]), k) * _lerp(A[6], B[6], k)
    o["L"] = _lerp(np.array(A[7]), np.array(B[7]), k)
    o["amb"] = _lerp(hexc(A[8]), hexc(B[8]), k)
    o["cloud"] = _lerp(hexc(A[9]), hexc(B[9]), k)
    o["storm"] = _lerp(A[10], B[10], k)
    o["night"] = _lerp(A[11], B[11], k)
    # lightning flashes
    fl = 0.0
    for lt in LIGHTNING:
        d = t - lt
        if 0 <= d < 0.35:
            fl = max(fl, (1.0 if d < 0.09 else 0.0) + 0.45 * np.exp(-(d - 0.09) * 14) * (d >= 0.09) +
                     (0.8 if 0.17 < d < 0.22 else 0))
    o["flash"] = fl
    # sun path: rises left, high at noon, sets right
    if t < 230:
        k = np.clip(t / 230, 0, 1)
        sx = 430 + 530 * k
        sy = 640 - 520 * np.sin(np.pi / 2 * k) ** 0.9
    else:
        k = np.clip((t - 230) / (566 - 230), 0, 1)
        sx = 960 + 560 * k
        sy = 120 + 520 * k ** 1.6
    o["sun"] = (sx, sy)
    o["sun_vis"] = float(np.clip(1 - o["storm"] * 1.4, 0, 1))
    return o


def lighting(o):
    """Dictionary for Frame.shade()."""
    flash = o["flash"]
    return dict(
        L=o["L"],
        key=o["key"] * (1 + 1.5 * flash),
        sky=o["amb"] * (0.75 + 0.5 * o["night"] * 0) + flash * 0.6,
        fill=o["amb"] * 0.55,
        spec=o["key"] / max(o["key"].max(), 1e-3) * 0.9,
        shadow=0.78 * (1 - 0.6 * o["storm"]) * (1 - 0.4 * o["night"]),
        exposure=1.0 + 0.6 * flash,
    )


def sea_y(x, t, base=745.0, scroll=0.0, storm=0.0):
    a = 1 + 2.6 * storm
    xs = x + scroll
    return base + a * (5 * np.sin(xs * 0.018 + t * 2.1) + 3 * np.sin(xs * 0.041 - t * 1.3)) \
        + storm * 9 * np.sin(xs * 0.0075 - t * 1.7)


def draw_sky(F, t, o, scroll=0.0, home=False):
    top, bot = o["top"] * (1 + 1.2 * o["flash"]), o["bot"] * (1 + 1.2 * o["flash"])

    def sky(x, y):
        k = np.clip(y / 620.0, 0, 1)[..., None] ** 1.3
        return top * (1 - k) + bot * k
    F.backdrop(sky)

    night = o["night"]
    # stars
    if night > 0.05:
        rng = np.random.default_rng(77)
        for i in range(90):
            x, y = rng.uniform(-300, 2200), rng.uniform(0, 560)
            tw = 0.6 + 0.4 * np.sin(t * rng.uniform(2, 5) + i)
            F.sphere((x, y), rng.uniform(1.6, 3.2), -4900, np.array([1.0, 0.95, 0.8]) * night * tw,
                     emit=1.0, recv=0, bump=0, spec=0, thick=-1)
    # moon
    if night > 0.2:
        mx, my = 1430.0, 560 - 400 * np.clip((t - 565) / 25, 0, 1)
        F.sphere((mx, my), 46, -4800, hexc("#f5efd6") * min(night * 1.3, 1), emit=1.0, recv=0, bump=0.8, spec=0,
                 thick=-1)
        for (cx, cy, r) in ((-12, -8, 9), (14, 10, 6), (6, -18, 5)):
            F.sphere((mx + cx, my + cy), r, -4790, hexc("#d9d0b4") * min(night * 1.3, 1), emit=1.0, recv=0,
                     bump=0.5, spec=0, thick=-1)
        F.glows.append((mx, my, 140, np.array([0.10, 0.12, 0.18]) * night))
    # sun
    sx, sy = o["sun"]
    if o["sun_vis"] > 0.02 and sy < 628:
        warm = np.clip((sy - 300) / 340, 0, 1)
        sc = hexc("#ffe8a8") * (1 - warm) + hexc("#ff9a4a") * warm
        r = 70 + 30 * warm
        F.sphere((sx, sy), r, -4800, sc, emit=1.0, recv=0, bump=0.3, spec=0, thick=-1,
                 clip=lambda x: 600.0 + 0 * x)
        F.glows.append((sx, sy, 260 + 100 * warm, sc * 0.10 * o["sun_vis"]))

    # clouds: drift, gather and darken for the storm
    storm = o["storm"]
    cc = o["cloud"]
    base = [(380, 170, 1.0, 1), (1180, 120, 0.8, 2), (1700, 260, 0.65, 3), (760, 300, 0.55, 4)]
    extra = [(150, 120, 1.6, 5), (700, 90, 1.9, 6), (1250, 170, 1.7, 7), (1800, 110, 1.8, 8),
             (450, 300, 1.4, 9), (1000, 330, 1.5, 10), (1550, 360, 1.3, 11), (2100, 260, 1.6, 12)]
    clouds = base + [e for i, e in enumerate(extra) if storm > i * 0.1]
    for (cx, cy, sc, sd) in clouds:
        if sd > 4:
            i = sd - 5
            grow = np.clip((storm - i * 0.1) / 0.3, 0, 1)
            sc = sc * grow
            if sc < 0.05:
                continue
        x = ((cx + t * (6 + 20 * storm) - scroll * 0.08 + 400) % 2800) - 400
        col = cc * (1 - 0.15 * (sd % 3) * storm)
        for (ox, oy, a, b) in ((-70, 10, 70, 38), (0, -18, 80, 55), (75, 6, 66, 40), (10, 22, 110, 30)):
            F.ellipsoid((x + ox * sc, cy + oy * sc), a * sc, b * sc, -3000 + sd, 30 * sc, col,
                        recv=0.0, spec=0.05, seed=sd, bump=1.4, thick=-1)

    # hills on the near shore: scroll away when the boat is dragged out to sea
    clip_h = lambda x: 600.0 + 0 * x
    hill = hexc("#5d8a4a") * (1 - 0.55 * storm) * (1 - 0.6 * night)
    hill2 = hexc("#7aa35c") * (1 - 0.55 * storm) * (1 - 0.6 * night)
    hs = scroll * 0.35
    for (cx, a, b, col, z) in ((150, 260, 70, hill2, -2600), (420, 300, 95, hill, -2500),
                               (1850, 280, 80, hill, -2500), (1620, 200, 55, hill2, -2550)):
        x = cx - hs
        if -400 < x < 2400:
            F.ellipsoid((x, 600), a, b, z, 40, col, clip=clip_h, recv=0.0, spec=0.05, seed=cx, thick=-1)
    if home:
        # far off, the home shore with a lit window
        for (cx, a, b) in ((-80, 300, 46), (250, 220, 34)):
            F.ellipsoid((cx, 600), a, b, -2500, 30, hill * 0.8, clip=clip_h, recv=0.0, spec=0.05, seed=cx, thick=-1)
        F.sphere((210, 583), 4, -2400, hexc("#ffd36b"), emit=1.0, recv=0, bump=0, spec=0, thick=-1)
        F.glows.append((210, 583, 22, np.array([0.25, 0.17, 0.05]) * o["night"]))


def draw_sea(F, t, o, scroll=0.0, shadow=None):
    storm = o["storm"]
    amp = 1 + 2.2 * storm

    def sea_z(x, y):
        k = (y - 600) / 480.0
        per = 30 + 60 * k
        xs = x + scroll
        ph = 2 * np.pi * (y - 600) / per + 1.5 * np.sin(xs * 0.007 + t * (1.4 + storm) + y * 0.031) \
            + 0.5 * np.sin(xs * 0.019 - t * 0.9)
        ridge = (0.5 + 0.5 * np.cos(ph)) ** 0.7
        swell = storm * 30 * np.sin(xs * 0.0075 - t * 1.7 + y * 0.01)
        return (y - 745) * 0.45 + (5 + 12 * k) * ridge * amp + swell

    far, near = o["sea_far"], o["sea_near"]

    def shade_mask(x, y):
        # the great fish gliding under the surface: a dark shape seen through the water
        if shadow is None:
            return np.zeros_like(x)
        sx, sy, sa, sb = shadow
        d = ((x - sx) / sa) ** 2 + ((y - sy) / sb) ** 2
        tail = ((x - (sx + sa * 1.05)) / (sa * 0.35)) ** 2 + ((y - sy) / (sb * 0.9)) ** 2
        return np.clip((1.0 - np.minimum(d, tail)) * 3.0, 0, 1) * 0.93

    deep = np.array([0.02, 0.05, 0.10])

    def sea_c(x, y):
        k = np.clip((y - 600) / 480.0, 0, 1)[..., None]
        c = far * (1 - k) + near * k
        if shadow is not None:
            m = shade_mask(x, y)[..., None]
            c = c * (1 - m) + deep * m
        return c * (1 + 0.8 * o["flash"])

    spec0 = 0.35 - 0.12 * storm
    F.field(600, VH + 200, sea_z, sea_c,
            spec=(lambda x, y: spec0 * (1 - 0.8 * shade_mask(x, y))) if shadow is not None else spec0)


def draw_rain(F, t, o, pose_idx):
    amt = np.clip((o["storm"] - 0.55) / 0.45, 0, 1)
    if amt < 0.02:
        return
    rng = np.random.default_rng(5000 + pose_idx)
    n = int(260 * amt)
    x0 = F.ox
    x1 = F.ox + F.W / F.s
    y1 = F.oy + F.H / F.s
    col = hexc("#c8d6e4") * (0.8 + 0.8 * o["flash"])
    for i in range(n):
        x = rng.uniform(x0 - 60, x1 + 60)
        y = rng.uniform(F.oy - 40, min(y1, 1080))
        ln = rng.uniform(28, 46)
        F.capsule((x, y), (x - 0.35 * ln, y + ln), 1.6, 600, col, flat=True, bump=0, spec=0,
                  thick=-1, opacity=0.55, recv=0)


def draw_bolt(F, t):
    for lt in LIGHTNING:
        d = t - lt
        if 0 <= d < 0.13 or 0.17 < d < 0.22:
            rng = np.random.default_rng(int(lt * 10))
            x = rng.uniform(300, 1700)
            pts = [(x, -20)]
            y = -20
            while y < 600:
                y += rng.uniform(40, 80)
                x += rng.uniform(-50, 50)
                pts.append((x, min(y, 600)))
            for a, b in zip(pts[:-1], pts[1:]):
                F.capsule(a, b, 4, -2000, hexc("#f4f6ff"), flat=True, bump=0, spec=0, thick=-1, emit=1.0, recv=0)
            F.glows.append((pts[-1][0], 300, 500, np.array([0.12, 0.13, 0.18])))
