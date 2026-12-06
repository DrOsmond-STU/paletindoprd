"""Build the picture: python3 make.py WIDTH OUT_SILENT.mp4 [t0 t1]
Renders every unique pose on 4 cores, streaming frames to ffmpeg in order."""
import sys, subprocess, time
import numpy as np
from multiprocessing import Pool
import story, render

FPS = 24
W = int(sys.argv[1]); H = W * 9 // 16
OUT = sys.argv[2]
T0 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
T1 = float(sys.argv[4]) if len(sys.argv) > 4 else story.DUR


def job(tp):
    return render.render(tp, W, H).tobytes()


if __name__ == "__main__":
    t0 = time.time()
    times = [i / FPS for i in range(int(round(T0 * FPS)), int(round(T1 * FPS)))]
    ptimes = [round(render.pose_time(t), 6) for t in times]
    poses = sorted(set(ptimes))
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
           "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", OUT]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    i = 0
    with Pool(4) as p:
        for n, (tp, buf) in enumerate(zip(poses, p.imap(job, poses, chunksize=4))):
            while i < len(ptimes) and ptimes[i] == tp:
                pr.stdin.write(buf)
                i += 1
            if n % 240 == 0:
                el = time.time() - t0
                print(f"pose {n}/{len(poses)}  film t={tp:.1f}s  {el:.0f}s elapsed  eta {el / max(n, 1) * (len(poses) - n):.0f}s", flush=True)
    pr.stdin.close(); pr.wait()
    print("wrote", OUT, f"{time.time() - t0:.0f}s", flush=True)
