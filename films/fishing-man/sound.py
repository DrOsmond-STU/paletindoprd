"""Synthesised soundtrack on the same clock as the picture (scene.py timeline)."""
import numpy as np
from scipy.signal import butter, sosfilt
import scene as S

SR = 48000
N = int(S.DUR * SR)


def at(t):
    return int(t * SR)


def lp(x, f, o=2):
    return sosfilt(butter(o, f, "low", fs=SR, output="sos"), x)


def hp(x, f, o=2):
    return sosfilt(butter(o, f, "high", fs=SR, output="sos"), x)


def bp(x, f0, f1, o=2):
    return sosfilt(butter(o, [f0, f1], "band", fs=SR, output="sos"), x)


def env(n, a, d):
    t = np.arange(n) / SR
    return np.minimum(t / max(a, 1e-4), 1) * np.exp(-t / d)


def add(buf, sig, t, pan=0.0, g=1.0):
    i = at(t)
    if i >= N:
        return
    sig = sig[: N - i]
    l, r = np.sqrt(0.5 * (1 - pan)), np.sqrt(0.5 * (1 + pan))
    buf[0, i:i + len(sig)] += sig * l * g
    buf[1, i:i + len(sig)] += sig * r * g


def pluck(freq, dur=1.2, bright=0.5, seed=0):
    """Karplus-Strong: a nylon-string / ukulele pluck."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    p = int(SR / freq)
    buf = rng.uniform(-1, 1, p)
    buf = lp(buf, 1500 + 5000 * bright, 1)
    out = np.zeros(n)
    for i in range(n):
        out[i] = buf[i % p]
        buf[i % p] = 0.5 * (buf[i % p] + buf[(i + 1) % p]) * 0.996
    return out * env(n, 0.002, dur * 0.5)


def note(n):
    return 440 * 2 ** ((n - 69) / 12)


def sweep(f0, f1, dur, shape="exp"):
    n = int(dur * SR)
    k = np.linspace(0, 1, n)
    f = f0 * (f1 / f0) ** k if shape == "exp" else f0 + (f1 - f0) * k
    return np.sin(2 * np.pi * np.cumsum(f) / SR)


def build():
    rng = np.random.default_rng(3)
    mix = np.zeros((2, N))
    t = np.arange(N) / SR

    # sea: lapping, slow swells, wider in stereo
    for ch in range(2):
        nz = rng.standard_normal(N)
        sea = lp(np.cumsum(nz) * 0.02, 700) + lp(nz, 1800) * 0.4
        sea = hp(sea, 60)
        swell = 0.55 + 0.45 * np.sin(2 * np.pi * t / 2.7 + ch * 0.9) ** 2
        lap = 0.6 + 0.4 * np.clip(np.sin(2 * np.pi * t / 1.35 + ch), 0, 1) ** 4
        mix[ch] += sea / np.abs(sea).max() * swell * lap * 0.10

    # a lazy ukulele waltz while he dozes: stops dead when the bobber plunges
    mel = [(0.05, 67), (0.45, 72), (0.85, 76), (1.25, 74), (1.65, 72), (2.05, 69), (2.45, 67), (2.85, 64)]
    bass = [(0.05, 48), (0.85, 55), (1.65, 53), (2.45, 48)]
    for i, (tt, m) in enumerate(mel):
        s = pluck(note(m), 1.2, 0.5, seed=i)
        cut = max(S.T_PLUNGE - tt, 0.01)
        s = s[: int(cut * SR)]
        s[-200:] *= np.linspace(1, 0, min(200, len(s)))
        add(mix, s, tt, pan=0.25, g=0.32)
    for i, (tt, m) in enumerate(bass):
        s = pluck(note(m), 1.4, 0.2, seed=20 + i)
        s = s[: int(max(S.T_PLUNGE - tt, 0.01) * SR)]
        s[-200:] *= np.linspace(1, 0, min(200, len(s)))
        add(mix, s, tt, pan=-0.2, g=0.30)

    bob_pan = 0.55
    # twitches: little plips
    for tt in S.T_TWITCH:
        s = sweep(1100, 520, 0.09) * env(int(0.09 * SR), 0.002, 0.03)
        add(mix, s, tt + 0.02, pan=bob_pan, g=0.35)
    # plunge: bloop
    s = sweep(700, 140, 0.25) * env(int(0.25 * SR), 0.003, 0.09)
    add(mix, s, S.T_PLUNGE, pan=bob_pan, g=0.55)
    nz = bp(rng.standard_normal(int(0.3 * SR)), 300, 2500) * env(int(0.3 * SR), 0.005, 0.07)
    add(mix, nz, S.T_PLUNGE, pan=bob_pan, g=0.25)
    # eyes pop: two woodblock knocks
    for k, f in enumerate((1600, 2100)):
        s = np.sin(2 * np.pi * f * np.arange(int(0.05 * SR)) / SR) * env(int(0.05 * SR), 0.0005, 0.012)
        add(mix, s, S.T_WAKE + 0.07 * k, pan=-0.1, g=0.35)

    # the haul: reel ratchet speeding up, a creaking rod, a rising tremolo cello-ish note
    tt = S.T_STRAIN0
    rate = 9.0
    while tt < S.T_YANK - 0.03:
        n = int(0.012 * SR)
        click = hp(rng.standard_normal(n), 2500) * env(n, 0.0003, 0.003)
        add(mix, click, tt, pan=0.15, g=0.22)
        tt += 1 / rate
        rate = min(rate * 1.035, 26)
    d = S.T_YANK - S.T_STRAIN0
    n = int(d * SR)
    k = np.arange(n) / SR
    f = 110 * (1 + 0.5 * k / d)
    saw = 2 * ((np.cumsum(f) / SR) % 1) - 1
    trem = 0.6 + 0.4 * np.sin(2 * np.pi * (7 + 5 * k / d) * k)
    cello = lp(saw, 1400) * trem * (0.2 + 0.8 * (k / d) ** 1.5)
    cello[-int(0.02 * SR):] *= np.linspace(1, 0, int(0.02 * SR))
    add(mix, cello, S.T_STRAIN0, pan=-0.15, g=0.20)
    creak_n = int(d * SR)
    cf = 55 + 20 * np.sin(np.arange(creak_n) / SR * 3.1)
    creak = (2 * ((np.cumsum(cf) / SR) % 1) - 1)
    creak = bp(creak, 400, 1800) * (0.4 + 0.6 * np.abs(np.sin(np.arange(creak_n) / SR * 2.3)))
    add(mix, creak * np.linspace(0.3, 1, creak_n), S.T_STRAIN0, pan=0.1, g=0.12)

    # the heave: whoosh + splash
    n = int(0.45 * SR)
    wh = rng.standard_normal(n)
    k = np.linspace(0, 1, n)
    wh = bp(wh, 500, 3500) * np.sin(np.pi * k) ** 2
    add(mix, wh, S.T_YANK - 0.08, pan=0.0, g=0.45)
    n = int(0.9 * SR)
    sp = lp(rng.standard_normal(n), 3500) * env(n, 0.004, 0.18)
    sp += lp(rng.standard_normal(n), 600) * env(n, 0.002, 0.08) * 1.5
    add(mix, sp, S.T_YANK, pan=bob_pan, g=0.55)
    # slide whistle following the fish up and over
    d = S.T_LAND - S.T_YANK - 0.05
    n = int(d * SR)
    k = np.linspace(0, 1, n)
    f = 700 + 1300 * np.sin(np.pi * np.clip(k / 0.9, 0, 1)) ** 1.2
    ph = np.cumsum(f * (1 + 0.012 * np.sin(2 * np.pi * 6 * k * d))) / SR
    sw = (np.sin(2 * np.pi * ph) + 0.25 * np.sin(4 * np.pi * ph)) * np.minimum(k * 12, 1) * np.minimum((1 - k) * 25, 1)
    add(mix, sw, S.T_YANK + 0.05, pan=0.0, g=0.16)

    # the landing: a soft wet thwop on the hat
    n = int(0.35 * SR)
    th = sweep(150, 55, 0.35) * env(n, 0.002, 0.08)
    th += lp(rng.standard_normal(n), 900) * env(n, 0.001, 0.03) * 0.8
    add(mix, th, S.T_LAND, pan=-0.2, g=0.75)
    # flops: wet slaps
    for i, tf in enumerate(S.T_FLOPS + (S.T_FLICK,)):
        n = int(0.12 * SR)
        sl = bp(rng.standard_normal(n), 400, 3000) * env(n, 0.001, 0.02)
        sl += sweep(420, 200, 0.12) * env(n, 0.001, 0.03) * 0.5
        add(mix, sl, tf + 0.38, pan=-0.2, g=0.4 if tf != S.T_FLICK else 0.25)

    # the grin: ukulele strum and a last ringing note
    for k, m in enumerate((60, 64, 67, 72)):
        add(mix, pluck(note(m), 2.0, 0.6, seed=40 + k), S.T_GRIN + 0.025 * k, pan=0.2, g=0.28)
    for k, m in enumerate((48, 55)):
        add(mix, pluck(note(m), 2.0, 0.3, seed=50 + k), S.T_GRIN, pan=-0.2, g=0.26)
    add(mix, pluck(note(79), 1.6, 0.7, seed=60), S.T_GRIN + 0.55, pan=0.3, g=0.22)

    # fade the tail, normalise with headroom
    fade = int(0.35 * SR)
    mix[:, -fade:] *= np.linspace(1, 0, fade) ** 2
    mix = mix / np.abs(mix).max() * 10 ** (-4.5 / 20)
    return mix.T.astype(np.float32)


if __name__ == "__main__":
    import wave
    a = build()
    pcm = (np.clip(a, -1, 1) * 32767).astype(np.int16)
    with wave.open("score.wav", "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
    print("score.wav", a.shape, "peak", np.abs(a).max())
