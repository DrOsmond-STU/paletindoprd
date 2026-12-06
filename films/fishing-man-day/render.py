"""Render stills: python3 render.py WIDTH t1 t2 ...  (also used by make.py)"""
import sys, os, time
import numpy as np
from PIL import Image
import story, film


def pose_time(t):
    """Stop-motion: poses on twos (12/s), on ones in the fast action."""
    if story.on_ones(t):
        return np.floor(t * 24 + 1e-6) / 24
    return np.floor(t * 12 + 1e-6) / 12


def render(t, W, H):
    tp = pose_time(t)
    S, cam = story.state(tp)
    return film.render_state(tp, S, cam, W, H, int(round(tp * 24)))


if __name__ == "__main__":
    W = int(sys.argv[1]); H = W * 9 // 16
    os.makedirs("stills", exist_ok=True)
    for a in sys.argv[2:]:
        t = float(a); t0 = time.time()
        Image.fromarray(render(t, W, H)).save(f"stills/t{t:06.2f}.png")
        print(a, f"{time.time()-t0:.2f}s", flush=True)
