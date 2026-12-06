"""A tiny deferred 'clay' renderer.

Every primitive writes depth, a surface normal, an albedo and a material into
screen buffers (z-buffered, with analytic edge coverage for antialiasing).
One lighting pass then shades the whole frame: key + fill + sky ambient,
screen-space cast shadows marched through the depth buffer, and contact
darkening from blurred depth. Clay surfaces get a bump texture anchored to
each piece, re-jittered a little every pose so it boils like hand-touched clay.

Coordinates are in a virtual 1920x1080 frame (x right, y down, z toward camera).
"""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

VW, VH = 1920, 1080


def _make_bump(seed=7, n=512):
    rng = np.random.default_rng(seed)
    h = np.zeros((n, n))
    for sigma, amp in ((18, 1.0), (7, 0.45), (2.5, 0.18)):
        r = rng.standard_normal((n, n))
        h += amp * gaussian_filter(r, sigma, mode="wrap") * sigma
    # faint thumb-press ridges
    yy, xx = np.mgrid[0:n, 0:n]
    for _ in range(40):
        cx, cy = rng.uniform(0, n, 2)
        rad = np.hypot(((xx - cx + n / 2) % n) - n / 2, ((yy - cy + n / 2) % n) - n / 2)
        h += 0.35 * np.sin(rad * 0.9) * np.exp(-(rad / 14.0) ** 2)
    h -= h.mean()
    h /= h.std()
    gy, gx = np.gradient(gaussian_filter(h, 1.0, mode="wrap"))
    mott = gaussian_filter(rng.standard_normal((n, n)), 10, mode="wrap")
    mott /= mott.std()
    return gx.astype(np.float32), gy.astype(np.float32), mott.astype(np.float32)


BUMP_GX, BUMP_GY, MOTTLE = _make_bump()
BN = BUMP_GX.shape[0]

LIGHT = np.array([-0.55, -0.72, 0.72])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def hexc(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]) ** 2.2


class Frame:
    def __init__(self, W, H, boil=(0.0, 0.0), zoom=1.0, center=(VW / 2, VH / 2)):
        self.W, self.H = W, H
        self.s = W / VW * zoom
        self.ox = center[0] - W / self.s / 2
        self.oy = center[1] - H / self.s / 2
        self.z = np.full((H, W), -1e9, np.float32)
        self.n = np.zeros((H, W, 3), np.float32)
        self.n[..., 2] = 1
        self.alb = np.zeros((H, W, 3), np.float32)
        self.spec = np.zeros((H, W), np.float32)
        self.recv = np.zeros((H, W), np.float32)    # receives shadow / AO
        self.emit = np.zeros((H, W), np.float32)    # unlit (backdrop paint, sun)
        self.thick = np.full((H, W), 1e9, np.float32)  # how far behind its surface a piece is solid
        self.boil = boil
        self.glows = []   # (x, y, radius, rgb): additive light halos (lantern, moon, lightning)

    # ---- helpers -------------------------------------------------------
    def _box(self, x0, y0, x1, y1):
        s = self.s
        x0, x1, y0, y1 = x0 - self.ox, x1 - self.ox, y0 - self.oy, y1 - self.oy
        i0 = max(int(np.floor(y0 * s)) - 1, 0)
        i1 = min(int(np.ceil(y1 * s)) + 2, self.H)
        j0 = max(int(np.floor(x0 * s)) - 1, 0)
        j1 = min(int(np.ceil(x1 * s)) + 2, self.W)
        if i0 >= i1 or j0 >= j1:
            return None
        yy, xx = np.mgrid[i0:i1, j0:j1].astype(np.float32)
        return (slice(i0, i1), slice(j0, j1)), (xx + 0.5) / s + self.ox, (yy + 0.5) / s + self.oy

    def _bump(self, u, v, seed, strength):
        """Bump normal offset sampled in the piece's own coordinates."""
        bx, by = self.boil
        uu = (u * 1.0 + seed * 97.0 + bx) % BN
        vv = (v * 1.0 + seed * 61.0 + by) % BN
        coords = np.stack([vv.ravel(), uu.ravel()])
        gx = map_coordinates(BUMP_GX, coords, order=1, mode="wrap").reshape(u.shape)
        gy = map_coordinates(BUMP_GY, coords, order=1, mode="wrap").reshape(u.shape)
        m = map_coordinates(MOTTLE, coords, order=1, mode="wrap").reshape(u.shape)
        return gx * strength, gy * strength, m

    def _write(self, sl, cov, z, nx, ny, nz, col, spec, recv, emit, clip=None, yy=None, xx=None, clip_top=None, thick=1e9):
        if clip is not None:
            cov = cov * np.clip((clip(xx) - yy) * self.s + 0.5, 0, 1)
        if clip_top is not None:
            cov = cov * np.clip((yy - clip_top(xx)) * self.s + 0.5, 0, 1)
        zb = self.z[sl]
        front = (cov > 0.002) & (z > zb)
        if not front.any():
            return
        a = np.where(front, cov, 0.0)[..., None]
        nn = np.stack([nx, ny, nz], -1)
        self.n[sl] = self.n[sl] * (1 - a) + nn * a
        self.alb[sl] = self.alb[sl] * (1 - a) + col * a
        self.spec[sl] = self.spec[sl] * (1 - a[..., 0]) + spec * a[..., 0]
        self.recv[sl] = self.recv[sl] * (1 - a[..., 0]) + recv * a[..., 0]
        self.emit[sl] = self.emit[sl] * (1 - a[..., 0]) + emit * a[..., 0]
        self.thick[sl] = np.where(front & (cov > 0.5), thick, self.thick[sl])
        self.z[sl] = np.where(front & (cov > 0.5), z, zb)

    # ---- primitives ----------------------------------------------------
    def ellipsoid(self, c, a, b, z0, depth, color, rot=0.0, spec=0.25, bump=1.0,
                  seed=0, clip=None, color2=None, split=0.0, emit=0.0, recv=1.0, flat=False, clip_top=None, thick=None,
                  opacity=1.0):
        cx, cy = c
        r = max(a, b)
        box = self._box(cx - r, cy - r, cx + r, cy + r)
        if box is None:
            return
        sl, x, y = box
        cr, sr = np.cos(rot), np.sin(rot)
        dx, dy = x - cx, y - cy
        u = dx * cr + dy * sr
        v = -dx * sr + dy * cr
        s2 = (u / a) ** 2 + (v / b) ** 2
        rr = np.sqrt(s2)
        cov = np.clip((1 - rr) * min(a, b) * self.s + 0.5, 0, 1) * opacity
        w = np.sqrt(np.clip(1 - s2, 0, 1))
        # soften the silhouette normal a little so edges look rounded, not knife-sharp
        w = np.maximum(w, 0.12)
        nu, nv, nw = u / a ** 2, v / b ** 2, w / depth
        if flat:
            nu, nv, nw = nu * 0.15, nv * 0.15, nw + 0 * nw
        nxl = nu * cr - nv * sr
        nyl = nu * sr + nv * cr
        L = np.sqrt(nxl ** 2 + nyl ** 2 + nw ** 2) + 1e-9
        nx, ny, nz = nxl / L, nyl / L, nw / L
        z = z0 + depth * w
        bx, by, m = self._bump(u, v, seed, 0.06 * bump)
        nx, ny = nx + bx, ny + by
        L = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
        nx, ny, nz = nx / L, ny / L, nz / L
        col = np.broadcast_to(color, x.shape + (3,)).astype(np.float32)
        if color2 is not None:
            t = np.clip((v / b - split) * b * self.s * 0.5 + 0.5, 0, 1)[..., None]
            col = col * (1 - t) + color2 * t
        col = col * (1 + 0.035 * bump * m[..., None])
        self._write(sl, cov, z, nx, ny, nz, col, spec, recv, emit, clip, y, x, clip_top,
                    2 * depth + 60 if thick is None else thick)

    def sphere(self, c, r, z0, color, **kw):
        kw.setdefault("thick", None)
        self.ellipsoid(c, r, r, z0, r, color, **kw)

    def capsule(self, p0, p1, r0, z0, color, r1=None, spec=0.2, bump=1.0, seed=0,
                clip=None, recv=1.0, depth_scale=1.0, flat=False, thick=None, opacity=1.0, emit=0.0):
        r1 = r0 if r1 is None else r1
        (x0, y0), (x1, y1) = p0, p1
        R = max(r0, r1)
        box = self._box(min(x0, x1) - R, min(y0, y1) - R, max(x0, x1) + R, max(y0, y1) + R)
        if box is None:
            return
        sl, x, y = box
        ex, ey = x1 - x0, y1 - y0
        ll = ex * ex + ey * ey + 1e-9
        t = np.clip(((x - x0) * ex + (y - y0) * ey) / ll, 0, 1)
        px, py = x - (x0 + t * ex), y - (y0 + t * ey)
        d = np.sqrt(px * px + py * py)
        r = r0 + (r1 - r0) * t
        cov = np.clip((r - d) * self.s + 0.5, 0, 1) * opacity
        w = np.sqrt(np.clip(r * r - d * d, 0, None))
        w = np.maximum(w, 0.12 * r)
        if flat:
            nx, ny, nz = px * 0.1, py * 0.1, w
        else:
            nx, ny, nz = px, py, w / depth_scale
        L = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9
        nx, ny, nz = nx / L, ny / L, nz / L
        z = z0 + w * depth_scale
        ln = np.sqrt(ll)
        uu = t * ln
        vv = (px * -ey + py * ex) / ln
        bx, by, m = self._bump(uu, vv, seed, 0.05 * bump)
        nx, ny = nx + bx, ny + by
        L = np.sqrt(nx * nx + ny * ny + nz * nz)
        col = np.broadcast_to(color, x.shape + (3,)).astype(np.float32) * (1 + 0.035 * bump * m[..., None])
        self._write(sl, cov, z, nx / L, ny / L, nz / L, col, spec, recv, emit, clip, y, x, None,
                    4 * R + 30 if thick is None else thick)

    def chain(self, pts, r0, r1, z0, color, **kw):
        n = len(pts) - 1
        for i in range(n):
            ra = r0 + (r1 - r0) * i / n
            rb = r0 + (r1 - r0) * (i + 1) / n
            self.capsule(pts[i], pts[i + 1], ra, z0, color, r1=rb, **kw)

    def ring(self, c, a, b, r, z0, color, spec=0.3, clip=None):
        cx, cy = c
        box = self._box(cx - a - r, cy - b - r, cx + a + r, cy + b + r)
        if box is None:
            return
        sl, x, y = box
        u, v = x - cx, y - cy
        rr = np.sqrt((u / a) ** 2 + (v / b) ** 2) + 1e-9
        # approximate distance to the ellipse curve
        k = np.sqrt((u / rr) ** 2 + (v / rr) ** 2)
        d = (rr - 1) * k
        g = np.sqrt((u / a ** 2) ** 2 + (v / b ** 2) ** 2) + 1e-9
        gx, gy = u / a ** 2 / g, v / b ** 2 / g
        cov = np.clip((r - np.abs(d)) * self.s + 0.5, 0, 1)
        w = np.sqrt(np.clip(r * r - d * d, 0, None))
        nx, ny, nz = gx * d, gy * d, np.maximum(w, 0.1 * r)
        L = np.sqrt(nx * nx + ny * ny + nz * nz)
        col = np.broadcast_to(color, x.shape + (3,)).astype(np.float32)
        self._write(sl, cov, z0 + w, nx / L, ny / L, nz / L, col, spec, 1.0, 0.0, clip, y, x, None, 4 * r)

    def field(self, y0, y1, zfun, colfun, spec=0.3, recv=1.0):
        """A full-width heightfield band (the sea)."""
        box = self._box(self.ox - 10, y0, self.ox + self.W / self.s + 10, y1)
        sl, x, y = box
        z = zfun(x, y)
        gy, gx = np.gradient(z, 1 / self.s)
        bx, by, m = self._bump(x * 0.6, y * 0.6, 99, 0.05)
        nx, ny, nz = -gx + bx, -gy + by, np.ones_like(z)
        L = np.sqrt(nx * nx + ny * ny + nz * nz)
        cov = np.clip((y - y0) * self.s + 0.5, 0, 1)
        col = colfun(x, y) * (1 + 0.04 * m[..., None])
        if callable(spec):
            spec = spec(x, y)
        self._write(sl, cov, z, nx / L, ny / L, nz / L, col, spec, recv, 0.0)

    def backdrop(self, colfun):
        sl = (slice(0, self.H), slice(0, self.W))
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        x, y = (xx + 0.5) / self.s + self.ox, (yy + 0.5) / self.s + self.oy
        self.alb[:] = colfun(x, y)
        self.z[:] = -5000
        self.emit[:] = 1.0
        self.recv[:] = 0.0

    # ---- shading -------------------------------------------------------
    def shade(self, lt=None):
        lt = lt or {}
        s = self.s
        z = self.z
        n = self.n
        L = np.asarray(lt.get("L", LIGHT), float)
        L = L / np.linalg.norm(L)
        exposure = lt.get("exposure", 1.0)
        # screen-space cast shadows through the depth buffer
        dirxy = np.array([L[0], L[1]])
        dl = np.linalg.norm(dirxy)
        dxy = dirxy / dl
        rise = L[2] / dl                      # z gained per unit of screen travel
        H, W = z.shape
        occl = np.zeros_like(z)
        for k in list(range(3, 60, 3)) + list(range(62, 170, 5)):
            ox, oy = int(round(dxy[0] * k * s)), int(round(dxy[1] * k * s))
            sh = np.full_like(z, -1e9)
            th = np.zeros_like(z)
            ys = slice(max(oy, 0), H + min(oy, 0))
            yd = slice(max(-oy, 0), H + min(-oy, 0))
            xs = slice(max(ox, 0), W + min(ox, 0))
            xd = slice(max(-ox, 0), W + min(-ox, 0))
            sh[yd, xd] = z[ys, xs]
            th[yd, xd] = self.thick[ys, xs]
            ray = z + k * rise + 6
            inside = np.clip((sh - ray) / 10, 0, 1) * np.clip((ray - (sh - th)) / 10, 0, 1)
            occl = np.maximum(occl, inside)
        occl = gaussian_filter(occl, 4.0 * s)
        lit = 1 - lt.get("shadow", 0.78) * occl * self.recv

        zc = np.maximum(z, -400)
        zb = gaussian_filter(zc, 14 * s)
        ao = np.clip(1 - np.clip(zb - zc, 0, None) / 55.0, 0.35, 1)
        ao = 1 - (1 - ao) * self.recv

        ndl = np.clip((np.einsum("ijk,k->ij", n, L) + 0.15) / 1.15, 0, 1)
        key = np.asarray(lt.get("key", np.array([1.0, 0.86, 0.66]) * 2.25))
        sky = np.asarray(lt.get("sky", np.array([0.42, 0.52, 0.72])))
        fill_dir = np.array([0.7, -0.2, 0.68])
        fill = np.clip(np.einsum("ijk,k->ij", n, fill_dir / np.linalg.norm(fill_dir)), 0, 1)
        amb = (0.55 + 0.45 * (-n[..., 1] * 0.5 + 0.5))[..., None] * sky * 0.55
        light = ndl[..., None] * key * lit[..., None] + amb * ao[..., None] \
            + fill[..., None] * np.asarray(lt.get("fill", np.array([0.30, 0.34, 0.42]))) * ao[..., None]
        h = L + np.array([0, 0, 1.0])
        h /= np.linalg.norm(h)
        spec = np.clip(np.einsum("ijk,k->ij", n, h), 0, 1) ** 28 * self.spec * lit * 1.4
        rim = (1 - np.clip(n[..., 2], 0, 1)) ** 3 * 0.25 * self.recv
        col = self.alb * light * ao[..., None] + (spec + rim)[..., None] * np.asarray(lt.get("spec", np.array([1.0, 0.92, 0.8])))
        e = self.emit[..., None]
        col = col * (1 - e) + self.alb * e * lt.get("emit_gain", 1.0)
        if self.glows:
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            xx = (xx + 0.5) / s + self.ox
            yy = (yy + 0.5) / s + self.oy
            for (gx, gy, gr, gc) in self.glows:
                col = col + np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (gr * gr))[..., None] * np.asarray(gc)
        return col * exposure


def finish(col, grain_seed, flicker=1.0):
    """Tone map, warm grade, vignette, grain -> uint8."""
    H, W, _ = col.shape
    col = col * flicker
    col = col / (1 + col * 0.18)
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2))
    vig = 1 - 0.28 * np.clip(r - 0.45, 0, None) ** 1.6
    col = col * vig[..., None]
    col = np.clip(col, 0, 1) ** (1 / 2.2)
    rng = np.random.default_rng(grain_seed)
    g = rng.standard_normal((H, W)).astype(np.float32)
    col = col + g[..., None] * 0.012
    return (np.clip(col, 0, 1) * 255 + 0.5).astype(np.uint8)
