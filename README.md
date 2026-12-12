# Dreamloop

A local web tool for making evolving, hypnotic 1-bit visuals, in the style of Deforum: each frame is the last
frame moved a little and painted over again by a diffusion model, while the prompt slowly changes. Made for the
Fever Dream visualizer (640×264, or 256×136 and 512×272 for the fever screen; dithered to two colours or to an old
machine's palette).

![A 64-second looping clip: a tunnel through twelve chained pictures, dithered to two colours](docs/preview.gif)

*One clip, 512×272, twelve pictures in the chain, 91 seconds to render. Shown at its real size.*

![The twelve pictures that clip travels through, as they appear in it](docs/tunnel-chain-sheet.png)

## How it works

1. **Sketch.** Type tags (or press SURPRISE 6) and get six quick pictures in about a second.
   RANDOM STYLE makes up a style from a medium, an artist or two and a technique; styles you like can be
   saved under a name. Surprise prompts have a MOOD (dark, mixed, bright).
2. **Pick.** Click the ones you want. They go into the chain; drag to reorder.
3. **Dream.** The clip starts on the first picture and travels to each next one, with a chosen motion
   (tunnel, spiral, drift, orbit, look, breathe…), in time with a tempo or an audio track.
4. **Look.** Dither pattern, brightness, contrast, gamma and ink colour are applied live in the page, with no
   re-render. Custom dither patterns load from a small grey PNG tile.
5. **Palette.** Besides 1-bit, the same clip can be shown in the colours of an old machine: Commodore 64, NES,
   Game Boy, Atari 2600, SNES, Amiga or Sega Genesis. Each has several colour ramps, and a pixel size (1×–8×)
   makes the picture chunkier. This is live too, and MP4 export uses it.

![One clip in six palettes: C64, NES, Game Boy, Atari 2600, SNES, Genesis](docs/palettes-sheet.png)

Those are grey clips laid along one colour ramp. For several hues in one picture, set **PICTURES IN** to
COLOUR before sketching: the clip is then rendered and saved in colour (`rgb.bin`), and each palette's
**FULL COLOUR** swatch snaps every pixel to the machine's nearest colour (or, for SNES, Amiga and Genesis,
to its bits per channel), dithered with the chosen pattern.

![A colour frame as rendered, then in C64, Genesis and Game Boy colours](docs/colour-sheet.png)

Each clip is saved in `clips/<id>/` as `gray.bin` (8-bit grey frames, `frames × h × w` bytes; a colour clip is `rgb.bin`, three bytes a pixel), `meta.json`
(settings, seed, per-frame audio curves) and the chosen pictures. MP4 export writes `look.mp4` and `look.json`.

## Setup

Needs [uv](https://docs.astral.sh/uv/), ffmpeg, and a Mac with Apple silicon (it also runs on CPU, slowly).

```sh
./setup.sh     # once: Python environment and a 2 GB model download
./run.sh       # then open http://127.0.0.1:8377
```

On an M5 Max a 4-bar clip (96 frames) takes about 13 seconds at FAST quality and 35 at FINE.

## Models

Downloaded by `setup.sh` from Hugging Face into `models/`; none are part of this repository. Check each
licence before using the pictures commercially.

| Model | Used for | Licence |
| --- | --- | --- |
| [Lykon/dreamshaper-8](https://huggingface.co/Lykon/dreamshaper-8) | the pictures (an SD 1.5 fine-tune) | CreativeML OpenRAIL-M |
| [latent-consistency/lcm-lora-sdv1-5](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5) | few-step sampling | OpenRAIL++ |
| [madebyollin/taesd](https://huggingface.co/madebyollin/taesd) | fast encode and decode | MIT |

The safety checker is not loaded. The server listens on 127.0.0.1 only; do not expose it to a network.

## Files

- `engine.py` — the model, the feedback loop, audio analysis, MP4 writing
- `server.py` — the local FastAPI server
- `static/index.html` — the whole page
