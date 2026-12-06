"""The soundtrack for the whole day, built from story.py's shot cues and world.py's weather."""
import numpy as np
from scipy.signal import butter, sosfilt
import story
import world as Wd

SR = 48000
DUR = story.DUR
N = int(DUR * SR)
RNG = np.random.default_rng(11)


# ---- dsp helpers ----------------------------------------------------------------
def _f(x, kind, f, o=2):
    return sosfilt(butter(o, f, kind, fs=SR, output="sos"), x)


def lp(x, f, o=2):
    return _f(x, "low", f, o)


def hp(x, f, o=2):
    return _f(x, "high", f, o)


def bp(x, f0, f1, o=2):
    return _f(x, "band", [f0, f1], o)


def env(n, a, d):
    t = np.arange(n) / SR
    return np.minimum(t / max(a, 1e-4), 1) * np.exp(-t / d)


def secs(d):
    return int(d * SR)


def noise(n):
    return RNG.standard_normal(n)


def sweep(f0, f1, dur, wave="sin"):
    n = secs(dur)
    k = np.linspace(0, 1, n)
    f = f0 * (f1 / f0) ** k
    ph = np.cumsum(f) / SR
    if wave == "saw":
        return 2 * (ph % 1) - 1
    return np.sin(2 * np.pi * ph)


def lay(*parts):
    """Sum layers of different lengths."""
    n = max(len(p) for p in parts)
    out = np.zeros(n)
    for p in parts:
        out[:len(p)] += p
    return out


class Mix:
    def __init__(self):
        self.b = np.zeros((2, N + SR * 4))

    def add(self, sig, t, pan=0.0, g=1.0):
        i = int(t * SR)
        if i < 0:
            sig = sig[-i:]
            i = 0
        if sig.ndim == 1:
            l, r = np.sqrt(0.5 * (1 - pan)), np.sqrt(0.5 * (1 + pan))
            sig2 = np.stack([sig * l, sig * r])
        else:
            sig2 = sig
        n = min(sig2.shape[1], self.b.shape[1] - i)
        if n > 0:
            self.b[:, i:i + n] += sig2[:, :n] * g


# ---- instruments --------------------------------------------------------------------
_PL = {}


def pluck(midi, dur=1.2, bright=0.5, seed=0):
    key = (midi, round(dur, 2), round(bright, 2), seed % 4)
    if key in _PL:
        return _PL[key]
    freq = 440 * 2 ** ((midi - 69) / 12)
    rng = np.random.default_rng(seed % 4 + midi)
    n = secs(dur)
    p = max(int(SR / freq), 2)
    buf = lp(rng.uniform(-1, 1, p), 1500 + 5000 * bright, 1)
    reps = n // p + 1
    out = np.zeros(reps * p)
    cur = buf.copy()
    for r in range(reps):
        out[r * p:(r + 1) * p] = cur
        cur = 0.5 * (cur + np.roll(cur, -1)) * 0.996
    out = out[:n] * env(n, 0.002, dur * 0.5)
    _PL[key] = out
    return out


def mnote(name):
    names = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    s = name[0]
    acc = 0
    rest = name[1:]
    if rest and rest[0] in "#b":
        acc = 1 if rest[0] == "#" else -1
        rest = rest[1:]
    return 12 * (int(rest) + 1) + names[s] + acc


def play(M, t, notes, bpm, g=0.3, pan=0.2, bright=0.5, ring=1.4):
    """notes: list of (beat, 'C5' or midi or list for chord, len_beats)."""
    spb = 60.0 / bpm
    for i, (beat, nm, ln) in enumerate(notes):
        nms = nm if isinstance(nm, list) else [nm]
        for k, x in enumerate(nms):
            m = mnote(x) if isinstance(x, str) else x
            M.add(pluck(m, max(ln * spb * 1.2, ring * 0.6), bright, seed=i + k), t + beat * spb + 0.018 * k,
                  pan=pan + 0.1 * k, g=g * (0.8 if len(nms) > 1 else 1.0))


def waltz(start_beat, mel, chords, g=1.0):
    """3/4 waltz: melody notes plus bass on 1 and chord on 2 and 3."""
    out = []
    for (b, nm, ln) in mel:
        out.append((start_beat + b, nm, ln))
    for bar, (bass, ch) in enumerate(chords):
        b0 = start_beat + bar * 3
        out.append((b0, bass, 1))
        out.append((b0 + 1, ch, 1))
        out.append((b0 + 2, ch, 1))
    return out


THEME_MEL = [(0, "G4", 1), (1, "C5", 1), (2, "E5", 1), (3, "D5", 2), (5, "C5", 1), (6, "A4", 1), (7, "C5", 1),
             (8, "F5", 1), (9, "E5", 3), (12, "G4", 1), (13, "B4", 1), (14, "D5", 1), (15, "F5", 2), (17, "E5", 1),
             (18, "D5", 1), (19, "C5", 1), (20, "B4", 1), (21, "C5", 3)]
THEME_CH = [("C3", ["E4", "G4"]), ("F3", ["A4", "C5"]), ("F3", ["A4", "C5"]), ("C3", ["E4", "G4"]),
            ("G2", ["B3", "D4", "F4"]), ("G2", ["B3", "D4", "F4"]), ("G2", ["B3", "F4"]), ("C3", ["E4", "G4"])]


def music_theme(M, t, bpm=104, g=0.30, bars=8, bright=0.55):
    notes = waltz(0, [n for n in THEME_MEL if n[0] < bars * 3], THEME_CH[:bars])
    play(M, t, [(b, n, l) for (b, n, l) in notes if not isinstance(n, list) and mnote(n) >= 60], bpm, g, 0.25, bright)
    play(M, t, [(b, n, l) for (b, n, l) in notes if isinstance(n, list) or mnote(n) < 60], bpm, g * 0.55, -0.25, bright * 0.6)


def music_cue(M, t, name, d):
    if name == "uke_theme":
        music_theme(M, t, 104, 0.30)
        music_theme(M, t + 8 * 3 * 60 / 104, 104, 0.28, bright=0.65)
    elif name == "uke_doze":
        music_theme(M, t, 76, 0.18, bars=4, bright=0.35)
    elif name == "uke_tag":
        play(M, t, [(0, "C5", 0.5), (0.5, "E5", 0.5), (1, ["G4", "C5", "E5", "G5"], 2)], 120, 0.25)
    elif name == "uke_proud":
        play(M, t, [(0, "C4", 0.5), (0.5, "E4", 0.5), (1, "G4", 0.5), (1.5, "C5", 0.5), (2, ["C5", "E5", "G5"], 2)], 130, 0.28)
    elif name == "uke_friend":
        mel = [(0, "A4", 1), (1, "C5", 1), (2, "F5", 2), (4, "E5", 1), (5, "D5", 1), (6, "C5", 3), (9, "Bb4", 1),
               (10, "D5", 1), (11, "G5", 2), (13, "F5", 1), (14, "E5", 1), (15, "F5", 3)]
        ch = [("F3", ["A3", "C4"]), ("F3", ["A3", "C4"]), ("Bb2", ["D4", "F4"]), ("C3", ["E4", "G4"]),
              ("Bb2", ["D4", "G4"]), ("F3", ["A3", "C4"])]
        play(M, t, waltz(0, mel, ch), 84, 0.24, 0.1, 0.45, ring=2.0)
    elif name == "uke_sunset":
        music_theme(M, t, 80, 0.24, bars=8, bright=0.45)
    elif name == "uke_grin":
        play(M, t, [(0, ["C4", "E4", "G4", "C5"], 3), (1.2, "G5", 2)], 100, 0.3, ring=2.2)
    elif name == "uke_end":
        music_theme(M, t, 96, 0.30, bars=8, bright=0.6)
        sp = 24 * 60 / 96
        play(M, t + sp, [(0, ["C3", "G3", "C4", "E4", "G4", "C5"], 4)], 96, 0.35, ring=4.0)
    elif name == "tow_music":
        bpm = 152
        spb = 60 / bpm
        pat = [["A3", "E4", "A4", "E4"], ["G3", "D4", "G4", "D4"], ["F3", "C4", "F4", "C4"], ["E3", "B3", "E4", "G#4"]]
        nbeats = int(d / spb)
        notes = []
        for b in range(0, nbeats * 2):
            bar = (b // 8) % 4
            notes.append((b * 0.5, pat[bar][b % 4], 0.5))
        stabs = [(0, "A5"), (3, "C6"), (4, "B5"), (6, "G5"), (8, "A5"), (11, "E6"), (12, "D6"), (14, "B5")]
        for k in range(0, nbeats, 16):
            for (sb, nm) in stabs:
                notes.append((k + sb, nm, 1))
        play(M, t, notes, bpm, 0.16, 0.0, 0.7, ring=0.5)
    elif name == "storm":
        n = secs(d)
        tt = np.arange(n) / SR
        dr = np.zeros(n)
        for f, det in ((73.4, 0), (73.4, 0.6), (110.0, -0.4)):
            dr += 2 * (((f + det) * tt) % 1) - 1
        sw = 0.5 + 0.5 * np.sin(2 * np.pi * tt / 9.0) ** 2
        dr = lp(dr, 380) * sw * np.minimum(tt / 4, 1) * np.minimum((d - tt) / 6, 1)
        M.add(dr, t, 0.0, 0.10)
        notes = []
        for k in range(0, int(d / 2.4)):
            notes.append((k * 2.4 * 1.0, ["D4", "F4", "A4", "C5", "E4", "Bb3"][k % 6], 1))
        play(M, t, notes, 60, 0.10, -0.3, 0.3, ring=2.5)
    elif name == "deep_drone":
        n = secs(d)
        tt = np.arange(n) / SR
        dr = np.sin(2 * np.pi * 55 * tt) + 0.5 * np.sin(2 * np.pi * 82.4 * tt)
        dr *= np.minimum(tt / 3, 1) * np.minimum((d - tt) / 1.5, 1) * (0.6 + 0.4 * np.sin(2 * np.pi * tt / 3))
        M.add(dr, t, 0.0, 0.09)
        for k in np.arange(1.0, d - 1, 1.6):
            th = sweep(70, 40, 0.3) * env(secs(0.3), 0.005, 0.08)
            M.add(th, t + k, 0.0, 0.22 * min(k / d * 2, 1))
    elif name == "sad_trombone":
        for k, (f0, ln) in enumerate(((233, 0.45), (220, 0.45), (207.6, 0.45), (196, 1.3))):
            n = secs(ln)
            tt = np.arange(n) / SR
            vib = 1 + 0.012 * np.sin(2 * np.pi * 6 * tt) * (k == 3)
            ph = np.cumsum(f0 * vib * (1 - 0.03 * tt / ln * (k == 3))) / SR
            s = lp(2 * (ph % 1) - 1, 1400) * env(n, 0.03, ln * 0.7)
            M.add(s, t + k * 0.5, -0.1, 0.22)


# ---- voices: cartoon formant mumbles -------------------------------------------------
VOW = {"a": (730, 1100, 2450), "o": (480, 820, 2600), "u": (340, 720, 2400), "e": (480, 1800, 2500),
       "i": (300, 2200, 2900), "m": (250, 900, 2200)}


def voice(sylls, breath=0.15, base=1.0):
    """sylls: list of (dur, f0_start, f0_end, vowel, amp). Returns mono signal."""
    out = []
    for (dur, f0, f1, v, a) in sylls:
        n = secs(dur)
        if v == "-":
            out.append(np.zeros(n))
            continue
        k = np.linspace(0, 1, n)
        f = (f0 * (f1 / f0) ** k) * base * (1 + 0.01 * np.sin(2 * np.pi * 5.5 * k * dur))
        ph = np.cumsum(f) / SR
        src = (2 * (ph % 1) - 1) * (1 - breath) + noise(n) * breath * 0.6
        F1, F2, F3 = VOW[v]
        s = bp(src, F1 * 0.8, F1 * 1.25) * 1.0 + bp(src, F2 * 0.85, F2 * 1.15) * 0.5 + bp(src, F3 * 0.9, F3 * 1.1) * 0.2
        if v == "m":
            s = lp(src, 450) * 0.8
        out.append(s * env(n, 0.03, dur * 0.6) * np.minimum((1 - k) * 8, 1) * a)
    return np.concatenate(out) if out else np.zeros(1)


def man(name):
    if name == "yawn":
        return voice([(0.5, 140, 190, "a", 1.0), (0.9, 190, 110, "o", 0.9)], 0.35)
    if name == "sigh":
        return voice([(0.9, 150, 95, "a", 0.8)], 0.75)
    if name == "hmph":
        return voice([(0.25, 120, 100, "m", 1.0)], 0.2)
    if name == "grumble":
        rng = np.random.default_rng(3)
        return voice([(rng.uniform(0.09, 0.16), rng.uniform(95, 130), rng.uniform(85, 125), rng.choice(list("aoum")), 0.9)
                      for _ in range(12)], 0.25)
    if name == "exhale":
        return voice([(1.1, 120, 90, "o", 0.6)], 0.9)
    if name == "nyah":
        return voice([(0.16, 230, 260, "e", 1.0), (0.22, 260, 200, "a", 1.0), (0.06, 1, 1, "-", 0),
                      (0.16, 230, 260, "e", 1.0), (0.3, 260, 190, "a", 1.0)], 0.15)
    if name == "sniff":
        return bp(noise(secs(0.35)), 1500, 5000) * env(secs(0.35), 0.1, 0.12) * 0.5
    if name == "determined":
        return voice([(0.35, 110, 140, "m", 1.0)], 0.2)
    if name == "grunt":
        return voice([(0.3, 120, 95, "u", 1.0)], 0.35)
    if name == "huh":
        return voice([(0.25, 130, 190, "a", 0.9)], 0.5)
    if name == "gasp":
        return bp(noise(secs(0.5)), 600, 3000) * env(secs(0.5), 0.12, 0.2) * 0.7
    if name == "worried":
        return voice([(0.25, 150, 170, "u", 0.8), (0.35, 170, 130, "o", 0.8)], 0.3)
    if name == "groan":
        return voice([(1.1, 120, 80, "o", 0.9)], 0.35)
    if name == "laugh":
        s = []
        for k in range(5):
            s.append((0.13, 170 - 8 * k, 150 - 8 * k, "o", 1.0))
            s.append((0.07, 1, 1, "-", 0))
        return voice(s, 0.45)
    return None


def gull(name):
    if name in ("squawk", "gull_wake"):
        n = secs(0.35)
        k = np.linspace(0, 1, n)
        f = 1350 * (0.55 ** k)
        ph = np.cumsum(f) / SR
        s = (2 * (ph % 1) - 1) * (0.7 + 0.3 * np.sign(np.sin(2 * np.pi * 70 * k * 0.35)))
        s = bp(s, 700, 4000) * env(n, 0.01, 0.15)
        return s * (1.0 if name == "squawk" else 0.6)
    if name == "gull_laugh":
        out = []
        for i in range(9):
            n = secs(0.14)
            k = np.linspace(0, 1, n)
            ph = np.cumsum(1100 * (0.7 ** k)) / SR
            out.append(bp(2 * (ph % 1) - 1, 700, 4000) * env(n, 0.005, 0.05))
            out.append(np.zeros(secs(0.12)))
        return np.concatenate(out) * 0.8
    if name in ("squeak", "coo"):
        n = secs(0.3)
        k = np.linspace(0, 1, n)
        f = (900 if name == "squeak" else 500) * (1 + 0.3 * np.sin(np.pi * k))
        return np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.02, 0.12) * 0.5
    if name == "gull_yawn":
        n = secs(0.8)
        k = np.linspace(0, 1, n)
        ph = np.cumsum(700 * (1 + 0.4 * np.sin(np.pi * k))) / SR
        return bp(2 * (ph % 1) - 1, 500, 3000) * env(n, 0.1, 0.4) * 0.4
    return None


# ---- sound effects ----------------------------------------------------------------
def sfx(name, d):
    n = lambda s: secs(s)
    if name == "plop_letter":
        return sweep(320, 90, 0.18) * env(n(0.18), 0.002, 0.05) * 0.9 + lp(noise(n(0.18)), 900) * env(n(0.18), 0.001, 0.02) * 0.4
    if name in ("whoosh", "whoosh_small"):
        ln = 0.45 if name == "whoosh" else 0.3
        k = np.linspace(0, 1, n(ln))
        return bp(noise(n(ln)), 500, 3500) * np.sin(np.pi * k) ** 2 * (0.9 if name == "whoosh" else 0.6)
    if name == "oar":
        s = lp(noise(n(0.5)), 1200) * env(n(0.5), 0.05, 0.15) * 0.5
        s[:n(0.06)] += sweep(260, 180, 0.06) * 0.3
        return s
    if name == "clunk":
        return (sweep(220, 160, 0.2) + 0.5 * sweep(530, 400, 0.2)) * env(n(0.2), 0.001, 0.05)
    if name == "grab":
        return bp(noise(n(0.08)), 800, 4000) * env(n(0.08), 0.001, 0.02) * 0.6
    if name == "plop":
        return lay(sweep(700, 160, 0.22) * env(n(0.22), 0.003, 0.08) * 0.8, bp(noise(n(0.25)), 400, 3000) * env(n(0.25), 0.003, 0.05) * 0.3)
    if name == "plop_big":
        return lay(sweep(400, 70, 0.4) * env(n(0.4), 0.003, 0.12), lp(noise(n(0.7)), 2500) * env(n(0.7), 0.004, 0.15) * 0.6)
    if name == "plip":
        return sweep(1100, 520, 0.09) * env(n(0.09), 0.002, 0.03) * 0.6
    if name in ("bloop", "bloop_big"):
        big = name == "bloop_big"
        return sweep(700 if not big else 400, 140 if not big else 60, 0.3) * env(n(0.3), 0.003, 0.1) * (0.9 if not big else 1.2)
    if name == "knock2":
        out = np.zeros(n(0.2))
        for k, f in enumerate((1600, 2100)):
            s = np.sin(2 * np.pi * f * np.arange(n(0.05)) / SR) * env(n(0.05), 0.0005, 0.012)
            out[n(0.07 * k):n(0.07 * k) + len(s)] += s
        return out * 0.6
    if name in ("reel_strain", "reel_scream"):
        out = np.zeros(n(d))
        tt, rate = 0.0, 9.0 if name == "reel_strain" else 22.0
        while tt < d - 0.02:
            i = n(tt)
            c = hp(noise(n(0.012)), 2500) * env(n(0.012), 0.0003, 0.003)
            out[i:i + len(c)] += c
            tt += 1 / rate
            rate = min(rate * 1.03, 30)
        return out * 0.5
    if name in ("splash_small", "splash_big"):
        big = name == "splash_big"
        ln = 0.9 if not big else 1.6
        s = lp(noise(n(ln)), 3500) * env(n(ln), 0.004, 0.18 if not big else 0.35)
        s += lp(noise(n(ln)), 500) * env(n(ln), 0.002, 0.08 if not big else 0.2) * (1.5 if not big else 2.5)
        return s * (0.8 if not big else 1.0)
    if name == "squelch":
        return bp(noise(n(0.25)), 300, 1500) * env(n(0.25), 0.01, 0.06) + sweep(300, 120, 0.25) * env(n(0.25), 0.01, 0.06) * 0.5
    if name == "drip_loop":
        out = np.zeros(n(d))
        for k in np.arange(0.1, d - 0.2, 0.62):
            s = sweep(1800, 900, 0.05) * env(n(0.05), 0.001, 0.015)
            out[n(k):n(k) + len(s)] += s * 0.4
        return out
    if name == "drip":
        return sweep(1800, 900, 0.06) * env(n(0.06), 0.001, 0.02) * 0.6
    if name == "rustle":
        return bp(noise(n(0.6)), 1500, 6000) * (0.5 + 0.5 * np.sin(np.linspace(0, 20, n(0.6)))) * env(n(0.6), 0.05, 0.25) * 0.4
    if name == "hop":
        return sweep(500, 300, 0.06) * env(n(0.06), 0.001, 0.02) * 0.4
    if name == "snatch":
        return lay(bp(noise(n(0.15)), 1500, 6000) * env(n(0.15), 0.001, 0.04) * 0.8, sweep(900, 1400, 0.1) * env(n(0.1), 0.001, 0.03) * 0.3)
    if name == "flaps":
        out = np.zeros(n(1.2))
        for k in np.arange(0, 1.1, 0.11):
            s = lp(noise(n(0.06)), 1200) * env(n(0.06), 0.005, 0.02)
            out[n(k):n(k) + len(s)] += s * 0.6
        return out
    if name == "land_gull":
        return lp(noise(n(0.1)), 900) * env(n(0.1), 0.001, 0.03) * 0.5
    if name == "gulp":
        return sweep(250, 90, 0.25) * env(n(0.25), 0.01, 0.08) * 0.9
    if name == "burp":
        return voice([(0.3, 110, 90, "a", 1.0)], 0.4, base=2.2) * 0.7
    if name == "squeak_fish":
        return sweep(1500, 2200, 0.12) * env(n(0.12), 0.005, 0.05) * 0.3
    if name == "fish_jump":
        return lp(noise(n(0.5)), 2000) * env(n(0.5), 0.004, 0.08) * 0.4
    if name == "wipe":
        return bp(noise(n(0.4)), 800, 3000) * env(n(0.4), 0.1, 0.15) * 0.3
    if name == "fan":
        out = np.zeros(n(d))
        for k in np.arange(0, d - 0.3, 0.7):
            s = bp(noise(n(0.25)), 300, 1500) * np.sin(np.linspace(0, np.pi, n(0.25))) ** 2
            out[n(k):n(k) + len(s)] += s * 0.35
        return out
    if name == "creak_big":
        cf = 45 + 15 * np.sin(np.arange(n(1.2)) / SR * 9)
        c = 2 * ((np.cumsum(cf) / SR) % 1) - 1
        return bp(c, 300, 1600) * env(n(1.2), 0.02, 0.5) * 0.8
    if name == "rush":
        return None
    if name == "snap":
        return lay(hp(noise(n(0.05)), 2000) * env(n(0.05), 0.0005, 0.01) * 1.2, sweep(2500, 600, 0.08) * env(n(0.08), 0.001, 0.03) * 0.4)
    if name == "boing":
        nn = n(0.8)
        tt = np.arange(nn) / SR
        f = 180 * (1 + 0.25 * np.sin(2 * np.pi * 9 * tt) * np.exp(-tt * 4))
        return np.sin(2 * np.pi * np.cumsum(f) / SR) * env(nn, 0.003, 0.3) * 0.5
    if name == "crash":
        return lay(lp(noise(n(0.6)), 1500) * env(n(0.6), 0.002, 0.12), sweep(120, 50, 0.4) * env(n(0.4), 0.002, 0.15))
    if name == "thunder_far":
        return thunder(3.0, 0.5)
    if name == "blink":
        return sweep(2500, 2000, 0.04) * env(n(0.04), 0.001, 0.01) * 0.15
    if name == "thud_soft":
        return lay(lp(noise(n(0.3)), 600) * env(n(0.3), 0.002, 0.06), sweep(200, 80, 0.2) * env(n(0.2), 0.002, 0.05) * 0.6)
    if name == "birds_return":
        return None
    if name == "shake":
        out = np.zeros(n(1.6))
        for k in np.arange(0, 1.5, 0.05):
            s = bp(noise(n(0.04)), 1500, 5000) * env(n(0.04), 0.001, 0.01)
            out[n(k):n(k) + len(s)] += s * 0.4
        return out
    if name == "peck":
        return np.sin(2 * np.pi * 1900 * np.arange(n(0.04)) / SR) * env(n(0.04), 0.0005, 0.01) * 0.5
    if name == "slide_whistle":
        nn = n(d)
        k = np.linspace(0, 1, nn)
        f = 700 + 1300 * np.sin(np.pi * np.clip(k / 0.9, 0, 1)) ** 1.2
        ph = np.cumsum(f) / SR
        return (np.sin(2 * np.pi * ph) + 0.25 * np.sin(4 * np.pi * ph)) * np.minimum(k * 12, 1) * np.minimum((1 - k) * 25, 1) * 0.35
    if name == "thwop":
        return sweep(150, 55, 0.35) * env(n(0.35), 0.002, 0.08) + lp(noise(n(0.35)), 900) * env(n(0.35), 0.001, 0.03) * 0.8
    if name == "slap":
        return bp(noise(n(0.12)), 400, 3000) * env(n(0.12), 0.001, 0.02) + sweep(420, 200, 0.12) * env(n(0.12), 0.001, 0.03) * 0.5
    if name == "lantern":
        return lay(bp(noise(n(0.5)), 2000, 7000) * env(n(0.5), 0.01, 0.2) * 0.25, sweep(600, 900, 0.3) * env(n(0.3), 0.05, 0.1) * 0.1)
    return None


def thunder(ln, g):
    nn = secs(ln)
    tt = np.arange(nn) / SR
    s = lp(noise(nn), 160, 3) * 6 + lp(noise(nn), 700) * np.exp(-tt * 3)
    rumble = (0.6 + 0.4 * np.sin(2 * np.pi * tt * 1.7) ** 2)
    return s * np.minimum(tt / 0.08, 1) * np.exp(-tt / (ln * 0.35)) * rumble * g


# ---- the beds ------------------------------------------------------------------------
def beds(M):
    tt = np.arange(N) / SR
    ts = np.arange(0, DUR + 0.01, 0.05)
    storm = np.interp(tt, ts, [Wd.tod(x)["storm"] for x in ts])
    tow = np.interp(tt, ts, [1.0 if 280 <= x < 325 else (np.exp(-2.5 * (x - 325)) if x >= 325 else 0.0) for x in ts])
    night = np.interp(tt, ts, [Wd.tod(x)["night"] for x in ts])
    for ch in range(2):
        nz = noise(N)
        sea = lp(np.cumsum(nz) * 0.02, 700) + lp(nz, 1800) * 0.4
        sea = hp(sea, 60)
        sea /= np.abs(sea).max()
        swell = 0.55 + 0.45 * np.sin(2 * np.pi * tt / 2.7 + ch * 0.9) ** 2
        lap = 0.6 + 0.4 * np.clip(np.sin(2 * np.pi * tt / 1.35 + ch), 0, 1) ** 4
        M.b[ch, :N] += sea * swell * lap * (0.09 + 0.05 * storm - 0.03 * night)
        # the rush of being towed
        rush = bp(noise(N), 300, 2500)
        rush /= np.abs(rush).max()
        M.b[ch, :N] += rush * tow * 0.10
        # wind
        wn = bp(noise(N), 250, 1400)
        wn /= np.abs(wn).max()
        gust = 0.5 + 0.5 * np.sin(2 * np.pi * tt / 5.3 + ch * 1.3) * np.sin(2 * np.pi * tt / 2.1)
        M.b[ch, :N] += wn * np.clip(storm * 1.2 - 0.1, 0, 1) * (0.5 + 0.5 * gust) * 0.075
        # rain
        rn = hp(noise(N), 2500)
        rn /= np.abs(rn).max()
        M.b[ch, :N] += rn * np.clip((storm - 0.5) / 0.5, 0, 1) * 0.05
        # night: crickets? no, the sea -- a soft high shimmer
    # thunder after each flash, delayed by distance
    for k, lt in enumerate(Wd.LIGHTNING):
        M.add(thunder(4.0, 0.9 if 340 < lt < 405 else 0.5), lt + 0.4 + 0.3 * (k % 3), pan=0.3 * np.sin(k), g=0.55)


def build():
    M = Mix()
    beds(M)
    # main theme over the title and the row out
    music_cue(M, 0.4, "uke_theme", 30)
    for s in story.SHOTS:
        for (lt, cue) in s["cues"]:
            t = s["start"] + lt
            name, _, arg = cue.partition(":")
            d = float(arg) if arg else 1.0
            pan = 0.0
            if name.startswith("uke") or name in ("tow_music", "storm", "deep_drone", "sad_trombone"):
                music_cue(M, t, name, d)
                continue
            if name == "rush":
                continue
            sig = man(name)
            g = 0.55
            if sig is None:
                sig = gull(name)
                pan = 0.35
                g = 0.5
            if sig is None:
                sig = sfx(name, d)
                g = 0.6
            if sig is None:
                continue
            M.add(sig, t, pan, g)
    mix = M.b[:, :N]
    mix = mix / np.percentile(np.abs(mix), 99.9) * 0.5
    mix = np.tanh(mix * 1.5) / 1.5     # soft limiter on the transients
    fade = secs(1.8)
    mix[:, -fade:] *= np.linspace(1, 0, fade) ** 2
    mix = lp(mix, 15000, 4)
    from scipy.signal import resample_poly
    tp = max(np.abs(resample_poly(mix[ch], 4, 1)).max() for ch in range(2))   # true peak, 4x oversampled
    mix = mix / tp * 10 ** (-2.0 / 20)
    return mix.T.astype(np.float32)


if __name__ == "__main__":
    import wave, time
    t0 = time.time()
    a = build()
    pcm = (np.clip(a, -1, 1) * 32767).astype(np.int16)
    with wave.open("score.wav", "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
    print("score.wav", a.shape, f"{time.time() - t0:.0f}s")
