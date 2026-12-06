"""Build the film: python3 make.py WIDTH OUT.mp4"""
import sys, subprocess, time
import numpy as np
from multiprocessing import Pool
import scene, render, sound

W = int(sys.argv[1]); H = W * 9 // 16
OUT = sys.argv[2]
NF = int(scene.DUR * scene.FPS)


def job(tp):
    return tp, render.render(tp, W, H).tobytes()


if __name__ == "__main__":
    t0 = time.time()
    times = [i / scene.FPS for i in range(NF)]
    poses = sorted({round(render.pose_time(t), 6) for t in times})
    with Pool(4) as p:
        cache = dict(p.map(job, poses, chunksize=2))
    print(f"{len(poses)} poses in {time.time()-t0:.0f}s")
    subprocess.run([sys.executable, "sound.py"], check=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(scene.FPS), "-i", "-", "-i", "score.wav",
           "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
           "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-c:a", "aac", "-b:a", "256k", "-t", str(scene.DUR), "-movflags", "+faststart", OUT]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for t in times:
        pr.stdin.write(cache[round(render.pose_time(t), 6)])
    pr.stdin.close(); pr.wait()
    print("wrote", OUT, f"{time.time()-t0:.0f}s")
