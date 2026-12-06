"""Render frames: python3 render.py WIDTH t1 t2 ... -> stills/, or used by make.py."""
import sys, time
import numpy as np
from PIL import Image
from clay import Frame, finish
import scene


def pose_time(t):
    """Stop-motion: poses on twos (12/s), on ones during the fast action."""
    if scene.T_YANK - 0.1 <= t < scene.T_LAND + 0.4:
        return np.floor(t * 24 + 1e-6) / 24
    return np.floor(t * 12 + 1e-6) / 12


def render(t, W, H):
    tp = pose_time(t)
    pi = int(round(tp * 24))
    rng = np.random.default_rng(1000 + pi)
    F = Frame(W, H, boil=tuple(rng.uniform(0, 3, 2)), zoom=scene.cam(tp)[0], center=scene.cam(tp)[1])
    scene.draw(F, tp, rng)
    col = F.shade()
    flick = 1 + rng.normal(0, 0.012)
    return finish(col, grain_seed=pi, flicker=flick)


if __name__ == "__main__":
    W = int(sys.argv[1]); H = W * 9 // 16
    import os; os.makedirs("stills", exist_ok=True)
    for a in sys.argv[2:]:
        t = float(a); t0 = time.time()
        img = render(t, W, H)
        Image.fromarray(img).save(f"stills/t{t:05.2f}.png")
        print(a, f"{time.time()-t0:.2f}s")
