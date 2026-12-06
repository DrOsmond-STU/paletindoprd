# The Fisherman: a whole day (10-minute claymation)

An old fisherman spends a whole day failing to catch anything: a seagull steals what little he lands, and a monster fish drags him out into a storm. Soaked and beaten, he shelters the gull under his hat. At sunset he finally lands his fish, shares it with his new friend, and they row home under the moon.

It runs 600 seconds in 39 shots, all made in code: a NumPy clay renderer and a synthesised soundtrack. The 10-second short in `../fishing-man/` became the sunset payoff (shot 35).

## The acts

| Time | Act | What happens |
|---|---|---|
| 0:00–1:15 | Dawn | Clay title. He rows out at sunrise, yawns and casts. A gull lands on his bow. |
| 1:15–4:08 | Failed catches | An old boot. The gull steals his sandwich, then his one tiny fish. Two fish jump behind his back. Noon heat. |
| 4:08–5:45 | The big one | A huge shadow under the water. The fish tows the boat out to sea, leaps (bigger than the boat), and the line snaps. |
| 5:45–7:35 | The storm | Rain, lightning, big waves. The gull is blown into the boat and he shelters it under his hat. The storm clears. |
| 7:35–9:15 | Sunset | A new bobber, a gentle cast, the two of them dozing. The fish lands on his hat, and he gives it to the gull. |
| 9:15–10:00 | Home | He rows home by lantern and moonlight with the gull on his hat, ending on clay letters reading THE END. |

## Files

| File | What it is |
|---|---|
| `story.py` | The 39 shots: key poses, props and camera for each, plus sound cues and the stretches animated on ones |
| `world.py` | Time of day (dawn → noon → storm → sunset → night), sky, sun and moon, stars, clouds, hills, sea, rain, lightning |
| `actors.py` | The man (poseable arms, rod, oars, hat, expressions), the boat, the gull, the fish, the boot, the sandwich, splashes, and the clay letters |
| `film.py` | Assembles one frame from a shot's state |
| `clay.py` | The clay renderer, extended with time-of-day lighting, see-through pieces, glowing pieces and light halos |
| `render.py` | Stop-motion timing: poses on twos, on ones for fast action |
| `make.py` | Renders the picture on 4 cores, streaming to ffmpeg |
| `sound.py` | The whole soundtrack: ukulele theme and variations, chase and storm music, cartoon voices, effects, weather beds |

## Rebuild

Needs Python 3 with numpy, scipy and Pillow, plus ffmpeg.

```bash
python3 make.py 960 out/picture_960.mp4
```

```bash
python3 sound.py
```

```bash
./encode.sh out/picture_960.mp4 out/film.mp4
```

`encode.sh` muxes the score and makes a two-pass, 1 Mbps encode so the 10-minute film stays under 100 MB. `splice.sh` drops re-rendered stretches into an earlier picture, so one changed shot doesn't need the full render.

The 960×540 picture renders in about 25 minutes on 4 CPU cores. 1920×1080 takes roughly 4 times as long.
