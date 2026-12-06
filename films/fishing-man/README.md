# The Fisherman: a 10-second claymation short

A dozing fisherman's bobber plunges, so he heaves on the rod with everything he has. The fish flies out of the sea, over the boat, and lands flopping on top of his hat. He rolls his eyes up at it and grins.

Everything is made in code: a small NumPy "clay" renderer and a synthesised soundtrack. There's no 3D package, no video model and no stock audio.

| File | What it is |
|---|---|
| `out/fishing-man_1080p.mp4` | The master: 1920×1080, 24 fps, H.264, stereo AAC, 10.0 s |
| `clay.py` | Renderer. Each clay piece writes depth, normal and colour. One lighting pass adds a key light, fill, sky ambient, cast shadows through the depth buffer and contact darkening. A thumbprint bump texture re-jitters every pose so the clay "boils". |
| `scene.py` | The story: timeline constants, poses, the set, the man, the boat, the fish and the splash |
| `render.py` | Stop-motion timing (poses on twos, on ones during the heave and flight) and still frames |
| `sound.py` | Soundtrack on the same timeline: sea, ukulele (Karplus-Strong), plips and bloop, reel ratchet, rod creak, splash, slide whistle, the landing thwop, flops and the final strum |
| `make.py` | Renders all poses on 4 cores, then encodes and muxes |

## Rebuild

Needs Python 3 with numpy, scipy and Pillow, plus ffmpeg.

```bash
python3 make.py 1920 out/fishing-man_1080p.mp4
```

A 960-wide workprint takes about 35 s on 4 CPU cores. The 1080p master takes a few minutes.

Change a moment by editing the `T_*` constants at the top of `scene.py`. The sound reads the same constants, so it moves with the picture.
