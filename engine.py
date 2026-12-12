"""Dreamloop engine: a Deforum-style feedback loop for 1-bit Fever Dream visuals.

Each frame: take the last frame, move it a little (zoom / turn / slide), feed it
back through SD 1.5 + LCM at low strength with a new seed and a slowly morphing
prompt. The output is cut to 256x136 grey, which the page dithers with Bayer 4x4.
"""
import json
import math
import os
import subprocess
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
BASE_MODEL = "Lykon/dreamshaper-8"            # an SD 1.5 fine-tune: follows tags, draws dark pictures unaided
LCM_LORA = "latent-consistency/lcm-lora-sdv1-5"
TINY_VAE = "madebyollin/taesd"

OUT_W, OUT_H = 256, 136          # the visualizer's virtual pixels
FPS = 12
SIZES = {"fast": (512, 272), "fine": (768, 408)}     # the size the model paints at
# size on the page -> (the frames saved, the size the model paints at instead of SIZES)
# 640x264 is the Fever Dream visualizer's own screen; its fine size is 1% off that shape, the
# nearest the model's steps of 8 allow.
OUTPUTS = {256: ((256, 136), None), 512: ((512, 272), None),
           640: ((640, 264), {"fast": (640, 264), "fine": (960, 400)})}


def sizes(size, quality):
    out, paint = OUTPUTS.get(int(size or 256), OUTPUTS[256])
    table = paint or SIZES
    return out, table.get(quality, table["fast"])
TONE_MATCH = 0.3

DEFAULT_STYLE = ("monochrome, greyscale, dark, horror, surreal, chiaroscuro, dramatic lighting, "
                 "black background, intricate, detailed, masterpiece, best quality")

BAYER4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32)


def bayer_mask(h, w):
    return (np.tile(BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w] + 0.5) / 16.0


# name: (zoom per frame, turn in degrees per frame, slide x px, slide y px, breathe)
MOTIONS = {
    "tunnel":  (1.030, 0.0, 0, 0, 0.0),
    "retreat": (0.972, 0.0, 0, 0, 0.0),
    "spiral":  (1.024, 1.1, 0, 0, 0.0),
    "drift":   (1.000, 0.0, 7, 0, 0.0),
    "breathe": (1.000, 0.0, 0, 0, 0.035),
    "still":   (1.000, 0.0, 0, 0, 0.0),
    "orbit":   (1.000, 0.0, 0, 0, 0.0),    # plus yaw(): the picture turns like a turntable
    "look":    (1.004, 0.0, 0, 0, 0.0),    # plus a slow look around, back to the start every 2 bars
}
ORBIT = 0.022        # how far the middle slides each frame, in half-widths, at speed 1
LOOK = (9.0, 4.0, 0.25)   # look-around reach per frame: across px, up-down px, tilt degrees


class Cancelled(Exception):
    pass


# ---------------------------------------------------------------- audio

def read_audio(path, sr=22050, offset=0.0, seconds=None):
    cmd = ["ffmpeg", "-v", "error", "-ss", str(offset), "-i", path]
    if seconds:
        cmd += ["-t", str(seconds)]
    cmd += ["-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32), sr


def _stft_bands(y, sr, n_fft=1024, hop=256):
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    n = 1 + (len(y) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    mag = np.abs(np.fft.rfft(y[idx] * np.hanning(n_fft), axis=1))
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    bass = mag[:, (freqs > 30) & (freqs < 150)].mean(axis=1)
    high = mag[:, freqs > 4000].mean(axis=1)
    logm = np.log1p(mag * 10)
    flux = np.maximum(0, np.diff(logm, axis=0, prepend=logm[:1])).sum(axis=1)
    return bass, high, flux, sr / hop


def estimate_bpm(flux, rate):
    f = flux - flux.mean()
    if len(f) < rate * 4 or not f.any():
        return None
    best, best_bpm = -1e18, None
    for bpm in np.arange(70, 180.5, 0.5):
        lag = 60.0 / bpm * rate
        score = 0.0
        for mult, w in ((1, 1.0), (2, 0.5), (4, 0.25)):
            l = int(round(lag * mult))
            if l < len(f):
                score += w * float(np.dot(f[:-l], f[l:])) / (len(f) - l)
        if score > best:
            best, best_bpm = score, float(bpm)
    return best_bpm


def audio_info(path):
    """Tempo guess and length, for the page to show right after a track is dropped."""
    y, sr = read_audio(path, seconds=90)
    _, _, flux, rate = _stft_bands(y, sr)
    dur = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
        capture_output=True, text=True).stdout.strip() or 0)
    bpm = estimate_bpm(flux, rate)
    return {"bpm": round(bpm) if bpm else None, "duration": dur}


def _per_frame(x, rate, n_frames, fps):
    out = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        a, b = int(i / fps * rate), int((i + 1) / fps * rate)
        seg = x[a:max(b, a + 1)]
        out[i] = seg.max() if len(seg) else 0.0
    top = np.percentile(out, 95) if out.any() else 1.0
    return np.clip(out / (top + 1e-9), 0, 1)


def _decay(x, keep):
    out, v = np.zeros_like(x), 0.0
    for i, s in enumerate(x):
        v = max(float(s), v * keep)
        out[i] = v
    return out


def envelopes(n_frames, fps, bpm, audio_path=None, offset=0.0):
    """Per-frame 0..1 curves: bass (push), hit (change), high (shimmer)."""
    if audio_path:
        y, sr = read_audio(audio_path, offset=offset, seconds=n_frames / fps + 0.5)
        bass, high, flux, rate = _stft_bands(y, sr)
        return {
            "bass": _decay(_per_frame(bass, rate, n_frames, fps), 0.55),
            "hit": _decay(_per_frame(flux, rate, n_frames, fps) ** 2, 0.45),
            "high": _decay(_per_frame(high, rate, n_frames, fps), 0.6),
        }
    t = np.arange(n_frames) / fps
    beat = (t * bpm / 60.0) % 1.0
    pulse = np.exp(-beat * 5.0).astype(np.float32)
    return {"bass": pulse, "hit": pulse * 0.6, "high": np.zeros(n_frames, dtype=np.float32)}


# ---------------------------------------------------------------- picture helpers

def warp(img, zoom, turn_deg, tx_px, ty_px):
    """img: 1x1xHxW float (cpu). Zoom, turn and slide with mirrored edges."""
    _, _, h, w = img.shape
    a = math.radians(turn_deg)
    c, s = math.cos(a) / zoom, math.sin(a) / zoom
    theta = torch.tensor([[[c, -s * h / w, 2 * tx_px / w],
                           [s * w / h, c, 2 * ty_px / h]]], dtype=torch.float32)
    grid = F.affine_grid(theta, img.shape, align_corners=False)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def yaw(img, d):
    """Turn the picture like a drum seen from the side: the middle slides d half-widths across,
    the left and right edges stay put, so things swing round the centre."""
    _, _, h, w = img.shape
    ys = ((torch.arange(h) + 0.5) / h * 2 - 1).view(h, 1).expand(h, w)
    xs = ((torch.arange(w) + 0.5) / w * 2 - 1).view(1, w).expand(h, w)
    grid = torch.stack([xs + d * torch.cos(xs * math.pi / 2), ys], dim=-1)[None]
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def mirror(img, mode):
    _, _, h, w = img.shape
    if mode in ("mirror", "quad"):
        left = img[..., : w // 2]
        img = torch.cat([left, left.flip(-1)], dim=-1)
    if mode == "quad":
        top = img[..., : h // 2, :]
        img = torch.cat([top, top.flip(-2)], dim=-2)
    return img


def sharpen(g, amount):
    blur = F.avg_pool2d(F.pad(g, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    return (g + amount * (g - blur)).clamp(0, 1)


def fit_image(path, w, h, colour=False):
    im = Image.open(path).convert("RGB" if colour else "L")
    scale = max(w / im.width, h / im.height)
    im = im.resize((max(w, round(im.width * scale)), max(h, round(im.height * scale))), Image.LANCZOS)
    x, y = (im.width - w) // 2, (im.height - h) // 2
    im = im.crop((x, y, x + w, y + h))
    a = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0)
    return a.permute(2, 0, 1)[None] if colour else a[None, None]


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- the model

class Dreamer:
    def __init__(self):
        self.ready = False
        self.error = None
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.lock = threading.Lock()      # one job on the GPU at a time (a sketch or a render)

    def load(self):
        try:
            from diffusers import AutoencoderTiny, StableDiffusionPipeline
            pipe = StableDiffusionPipeline.from_pretrained(
                BASE_MODEL, torch_dtype=torch.float16, variant="fp16",
                safety_checker=None, cache_dir=MODELS, local_files_only=True)
            pipe.load_lora_weights(LCM_LORA, weight_name="pytorch_lora_weights.safetensors",
                                   cache_dir=MODELS, local_files_only=True)
            pipe.fuse_lora()
            pipe.unload_lora_weights()
            self.unet = pipe.unet.to(self.device).eval()
            # the tiny autoencoder: 20 ms to go to and from a picture, where the full one takes 240
            self.vae = AutoencoderTiny.from_pretrained(TINY_VAE, cache_dir=MODELS, local_files_only=True
                                                       ).to(self.device, torch.float32).eval()
            self.text = pipe.text_encoder.to(self.device).eval()
            self.tok = pipe.tokenizer
            self.acp = pipe.scheduler.alphas_cumprod.float()
            self.ready = True
        except Exception as e:  # shown in the page
            self.error = f"{type(e).__name__}: {e}"
            raise

    @torch.no_grad()
    def embed(self, prompt):
        ids = self.tok(prompt, padding="max_length", max_length=self.tok.model_max_length,
                       truncation=True, return_tensors="pt").input_ids
        return self.text(ids.to(self.device))[0]

    @torch.no_grad()
    def encode(self, g):
        x = ((g if g.shape[1] == 3 else g.repeat(1, 3, 1, 1)) * 2 - 1).to(self.device, torch.float32)
        return self.vae.encode(x).latents

    @torch.no_grad()
    def decode(self, lat, colour=False):
        g = (self.vae.decode(lat.float()).sample.clamp(-1, 1) + 1) / 2
        if colour:
            return g.cpu()
        return (0.299 * g[:, 0:1] + 0.587 * g[:, 1:2] + 0.114 * g[:, 2:3]).cpu()

    @staticmethod
    def _timesteps(t_start, steps):
        out = []
        for i in range(steps):
            t = t_start * (1 - i / steps)
            t = int(min(999, max(19, round((t + 1) / 20) * 20 - 1)))
            if not out or t < out[-1]:
                out.append(t)
        return out

    @torch.no_grad()
    def denoise(self, lat, emb, shape, strength, steps, gen, fresh=1.0):
        """LCM sampling, no guidance pass. lat=None starts from pure noise.
        shape[0] pictures are made at once."""
        ts = self._timesteps(999 if lat is None else strength * 1000, steps)
        emb = emb.expand(shape[0], -1, -1)
        noise = torch.randn(shape, generator=gen).to(self.device)
        a = self.acp[ts[0]]
        x = noise if lat is None else a.sqrt() * lat + (1 - a).sqrt() * noise
        for i, t in enumerate(ts):
            tt = torch.tensor([t], device=self.device)
            eps = self.unet(x.half(), tt, encoder_hidden_states=emb).sample.float()
            a = self.acp[t]
            x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()
            if i + 1 < len(ts):
                a2 = self.acp[ts[i + 1]]
                new = torch.randn(shape, generator=gen).to(self.device)
                # fresh=1 is plain LCM (new noise each step); lower keeps the model's own
                # noise guess, which holds on to fine detail instead of smoothing it away
                mix = fresh * new + math.sqrt(1 - fresh * fresh) * eps
                x = a2.sqrt() * x0 + (1 - a2).sqrt() * mix
            else:
                x = x0
        return x


GREY_TAGS = {"monochrome", "greyscale", "grayscale", "black and white"}


def full_prompt(prompt, style, colour=False):
    if colour:      # the style lists ask for grey: take those tags out and ask for colour
        tags = [t.strip() for t in (style or "").split(",")]
        style = ", ".join(t for t in tags if t and t.lower() not in GREY_TAGS) + ", vivid colors"
    return ", ".join(s for s in ((prompt or "").strip(" ,"), (style or "").strip(" ,")) if s)


def sketch(dreamer, prompt, style, n, seed, quality="fast", colour=False, size=256):
    """n quick pictures of one prompt, to choose from. Returns n x 1 x H x W grey, or n x 3 in colour."""
    _, (w, h) = sizes(size, quality)
    emb = dreamer.embed(full_prompt(prompt, style, colour))
    with dreamer.lock:
        lat = dreamer.denoise(None, emb, (n, 4, h // 8, w // 8), 1.0, 4, torch.Generator().manual_seed(seed))
        g = dreamer.decode(lat, colour)
    # the model's dark pictures often use only the bottom of the range: stretch each to black..white
    return stretch(g)


def stretch(g):
    flat = g.flatten(1)
    lo = flat.quantile(0.005, dim=1).view(-1, 1, 1, 1)
    hi = flat.quantile(0.995, dim=1).view(-1, 1, 1, 1)
    return ((g - lo) / (hi - lo + 1e-5)).clamp(0, 1)


def redraw(dreamer, image_path, prompt, style, seed, quality="fast", colour=False, size=256, change=0.6):
    """A picture painted again from itself: the layout stays, the style, size and colour are
    the ones given. change 0..1 is how far it may move from the original."""
    _, (w, h) = sizes(size, quality)
    emb = dreamer.embed(full_prompt(prompt, style, colour))
    src = fit_image(image_path, w, h, colour)
    with dreamer.lock:
        lat = dreamer.denoise(dreamer.encode(src), emb, (1, 4, h // 8, w // 8), min(0.95, max(0.2, change)), 4,
                              torch.Generator().manual_seed(seed))
        g = dreamer.decode(lat, colour)
    return stretch(g)


def save_pic(g, path):
    """g: 1 x H x W grey or 3 x H x W colour, 0..1."""
    a = (g.clamp(0, 1).numpy() * 255).astype(np.uint8)
    Image.fromarray(a[0] if a.shape[0] == 1 else a.transpose(1, 2, 0)).save(path)


# ---------------------------------------------------------------- render

def render(dreamer, p, out_dir, on_frame=None, should_stop=None):
    with dreamer.lock:
        return _render(dreamer, p, out_dir, on_frame, should_stop)


def _render(dreamer, p, out_dir, on_frame, should_stop):
    """p: settings from the page. p["chain"] is the list of chosen pictures, each
    {"prompt", "image_path"}; the clip starts on the first and travels to each in turn."""
    fps = FPS
    (ow, oh), (w, h) = sizes(p.get("size"), p.get("quality", "fast"))
    bpm = float(p.get("bpm") or 120)
    bars = float(p.get("bars") or 4)
    n = max(8, round(bars * 4 * 60.0 / bpm * fps))
    loop = bool(p.get("loop", True))
    fade = min(fps, n // 4) if loop else 0
    total = n + fade

    mutation = float(p.get("mutation", 0.5))     # 0..1 -> how much each frame is repainted
    speed = float(p.get("speed", 0.5)) * 2       # 0..1 -> 0..2x the motion preset
    detail = float(p.get("detail", 0.5))         # 0..1 -> bold simple shapes .. fine intricate ones
    pull = float(p.get("pull", 0.6))             # 0..1 -> how firmly it lands on each chosen picture
    react = float(p.get("react", 0.5))
    motion = p.get("motion", "tunnel")
    zoom0, turn0, tx0, ty0, breathe = MOTIONS.get(motion, MOTIONS["tunnel"])
    sym = p.get("mirror", "off")
    seed = int(p.get("seed") or int(time.time()) % 1000000)
    base_strength = 0.30 + 0.40 * mutation
    fresh = 1.0 - 0.8 * detail                   # see Dreamer.denoise
    steps = 2
    match = float(p.get("_match", TONE_MATCH))
    px = w / 768.0                               # the motion presets are in 768-wide pixels

    colour = bool(p.get("colour"))
    style = (p.get("style") or DEFAULT_STYLE).strip()
    chain = [c for c in (p.get("chain") or []) if (c.get("prompt") or "").strip() or c.get("image_path")]
    if not chain:
        chain = [{"prompt": "giant eye, darkness"}]
    shape = (1, 4, h // 8, w // 8)

    def gen_for(i):
        return torch.Generator().manual_seed(seed + i)

    def flip(g):
        return mirror(g, sym) if sym != "off" else g

    embs, keys = [], []
    for j, c in enumerate(chain):
        emb = dreamer.embed(full_prompt(c.get("prompt"), style, colour))
        embs.append(emb)
        if c.get("image_path"):
            keys.append(flip(fit_image(c["image_path"], w, h, colour)))
        else:       # a prompt with no picture chosen: make one
            keys.append(flip(dreamer.decode(dreamer.denoise(None, emb, shape, 1.0, 4, gen_for(700000 + j)), colour)))
    K = len(keys)
    segs = K if loop else max(1, K - 1)

    env = envelopes(total, fps, bpm, p.get("audio_path"), float(p.get("audio_offset") or 0))
    frames = np.zeros((total, oh, ow, 3) if colour else (total, oh, ow), dtype=np.uint8)
    # The spread of greys each frame is pulled part of the way back to the first picture's,
    # so the loop cannot drift to grey, white or black however long it runs.
    # In colour each channel is matched on its own, toward the pictures the clip is between.
    tones = [k[0].flatten(1).sort(dim=1).values for k in keys]

    def finish(g, target):
        if match:
            flat = g[0].flatten(1)
            matched = torch.empty_like(flat)
            matched.scatter_(1, flat.argsort(dim=1), target)
            g = torch.lerp(g, matched.view_as(g), match)
        return flip(g)

    g = keys[0]
    t0 = time.time()
    for i in range(total):
        if should_stop and should_stop():
            raise Cancelled()
        if i > 0:
            bass, hit = float(env["bass"][i]), float(env["hit"][i])
            pos = (i / n) * segs                 # where we are along the chain
            a = int(pos) % K
            b = (a + 1) % K if loop else min(a + 1, K - 1)
            f = pos % 1.0
            emb = embs[a] if a == b else torch.lerp(embs[a], embs[b], smooth((f - 0.15) / 0.6))

            beat_phase = (i / fps) * bpm / 60.0
            zoom = 1 + (zoom0 - 1) * speed + breathe * speed * math.sin(beat_phase * math.pi / 2)
            push = react * bass * 0.05
            zoom *= (1 - push) if zoom0 < 1 else (1 + push)
            turn = turn0 * speed * (1 + react * bass)
            tx, ty = tx0 * speed * px, ty0 * speed * px
            if motion == "look":                 # the speed of a figure of eight, so it comes back
                ph = beat_phase * math.pi / 4
                tx = LOOK[0] * speed * px * math.cos(ph) * (1 + react * bass)
                ty = LOOK[1] * speed * px * math.cos(2 * ph)
                turn = LOOK[2] * speed * math.cos(ph + 1.0)
            moved = warp(g, zoom, turn, tx, ty)
            if motion == "orbit":
                moved = yaw(moved, ORBIT * speed * (1 + react * bass))
            feed = sharpen(moved, 0.15)
            feed = (feed + 0.03 * torch.randn(feed.shape, generator=gen_for(i + 500000))).clamp(0, 1)
            home = loop and i < n and a == K - 1     # the last leg of a loop: back to the first picture
            if (a != b or home) and pull > 0:    # in the last part of each leg, lean toward the next picture
                lean = 0.45 * pull * smooth((f - 0.45) / 0.5)
                if home:                         # and land on it, so the end meets the start
                    lean = max(lean, 0.85 * pull * smooth((f - 0.6) / 0.4))
                feed = torch.lerp(feed, keys[b], lean)
            strength = min(0.92, base_strength + react * hit * 0.22)
            lat = dreamer.denoise(dreamer.encode(feed), emb, shape, strength, steps, gen_for(i), fresh)
            target = tones[0]
            if colour and a != b:
                target = torch.lerp(tones[a], tones[b], smooth(f))
            elif colour:
                target = tones[a]
            g = finish(dreamer.decode(lat, colour), target)

        small = F.adaptive_avg_pool2d(g, (oh, ow))[0]
        small = small.permute(1, 2, 0) if colour else small[0]
        frames[i] = (small * 255).round().clamp(0, 255).byte().numpy()
        if on_frame:
            on_frame(i + 1, total, frames[i], time.time() - t0)

    if fade:  # dissolve the overrun into the opening frames so the clip loops
        for i in range(fade):
            m = i / fade
            frames[i] = (frames[n + i] * (1 - m) + frames[i] * m).round().astype(np.uint8)
        frames = frames[:n]

    os.makedirs(out_dir, exist_ok=True)
    file = "rgb.bin" if colour else "gray.bin"
    frames.tofile(os.path.join(out_dir, file))
    save_pic(g[0], os.path.join(out_dir, "last.png"))
    for j, key in enumerate(keys):               # kept so the chain can be loaded again later
        save_pic(key[0], os.path.join(out_dir, f"key_{j}.png"))
    thumb = frames[n // 2]
    if not colour:
        thumb = ((thumb / 255.0 > bayer_mask(oh, ow)) * 255).astype(np.uint8)
    Image.fromarray(thumb).save(os.path.join(out_dir, "thumb.png"))

    audio_file = None
    if p.get("audio_path"):
        audio_file = "audio.m4a"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(float(p.get("audio_offset") or 0)),
                        "-i", p["audio_path"], "-t", f"{n / fps:.3f}", "-vn", "-c:a", "aac", "-b:a", "192k",
                        os.path.join(out_dir, audio_file)], check=False)
        if not os.path.exists(os.path.join(out_dir, audio_file)):
            audio_file = None

    settings = {key: p.get(key) for key in ("style", "motion", "mirror", "mutation", "speed", "detail", "pull",
                                             "react", "bars", "loop", "quality", "size")}
    settings["colour"] = colour
    settings.update(bpm=bpm, seed=seed, chain=[
        {"prompt": c.get("prompt") or "", "src": f"clips/{os.path.basename(out_dir)}/key_{j}.png"}
        for j, c in enumerate(chain)])
    meta = {
        "id": os.path.basename(out_dir), "made": time.strftime("%Y-%m-%d %H:%M"),
        "w": ow, "h": oh, "channels": 3 if colour else 1, "file": file, "fps": fps, "frames": int(n), "seconds": round(n / fps, 2),
        "audio": audio_file, "audio_name": p.get("audio_name"), "render_seconds": round(time.time() - t0, 1),
        "settings": settings,
        "envelopes": {name: [round(float(v), 3) for v in curve[:n]] for name, curve in env.items()},
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh)
    return meta


# ---------------------------------------------------------------- the look (grey -> two colours)

def apply_tone(v, look):
    """v: float array 0..1. The same sums as the page's tone()."""
    if look.get("invert"):
        v = 1 - v
    v = np.power(np.clip(v, 0, 1), float(look.get("gamma", 1.0)))
    v = (v - 0.5) * float(look.get("contrast", 1.0)) + 0.5 + float(look.get("bright", 0.0))
    return np.clip(v, 0, 1)


def luma(a):
    """RGB (..., 3) to grey with the page's whole-number sums."""
    a = a.astype(np.int32)
    return (a[..., 0] * 77 + a[..., 1] * 150 + a[..., 2] * 29) >> 8


_luts = {}


def nearest_lut(colours):
    """For every 5-bit-a-channel colour, which of a machine's colours is nearest."""
    key = tuple(map(tuple, colours))
    if key not in _luts:
        pal = np.array(colours, np.int32)
        c = np.arange(32, dtype=np.int32) * 8 + 4
        r, g, b = np.meshgrid(c, c, c, indexing="ij")
        best = np.full(r.shape, 1 << 30, np.int32)
        idx = np.zeros(r.shape, np.uint8)
        for i, (pr, pg, pb) in enumerate(pal):
            d = 2 * (r - pr) ** 2 + 4 * (g - pg) ** 2 + 3 * (b - pb) ** 2
            better = d < best
            best[better] = d[better]
            idx[better] = i
        _luts[key] = idx
    return _luts[key]


def colour_frames(frames, look):
    """Frames, grey (n, h, w) or colour (n, h, w, 3), to RGB in a look, with the same sums as the
    page's paint(). look: {"matrix": rows of 0..255 thresholds, "scale", "bright", "contrast",
    "gamma", "invert", "pixel": block size} and either "ramp": colours dark to light that the
    picture's greys are spread along (or "ink" and "paper" for two), or "mode": "full" with
    "colours" (a machine's whole palette, plus "spread") or "bits" (levels per channel)."""
    n, h, w = frames.shape[:3]
    px = max(1, int(look.get("pixel", 1)))
    gh, gw = -(-h // px), -(-w // px)
    m = np.array(look.get("matrix") or ((BAYER4 + 0.5) / 16 * 255), dtype=np.float32)
    s = max(1, int(look.get("scale", 1)))
    m = np.kron(m, np.ones((s, s), dtype=np.float32))
    thr = np.tile(m, (gh // m.shape[0] + 1, gw // m.shape[1] + 1))[:gh, :gw]
    g = frames
    if px > 1:
        pad = ((0, 0), (0, gh * px - h), (0, gw * px - w)) + (((0, 0),) if frames.ndim == 4 else ())
        g = np.pad(g.astype(np.float32), pad, mode="edge")
        g = g.reshape((n, gh, px, gw, px) + g.shape[3:]).mean(axis=(2, 4))
        g = np.floor(g + 0.5).astype(np.uint8)
    full = look.get("mode") == "full" and (look.get("bits") or look.get("colours"))
    if full:
        if g.ndim == 3:
            g = np.repeat(g[..., None], 3, axis=3)
        v = apply_tone(g.astype(np.float32) / 255.0, look) * 255.0
        t = thr[None, :, :, None]
        if look.get("bits"):
            top = (1 << int(look["bits"])) - 1
            q = np.clip(np.floor(v / 255.0 * top + t / 255.0), 0, top)
            out = np.floor(q * 255.0 / top + 0.5).astype(np.uint8)
        else:
            c = np.clip(v + (t / 255.0 - 0.5) * float(look.get("spread", 64)), 0, 255).astype(np.int32) >> 3
            out = np.array(look["colours"], np.uint8)[nearest_lut(look["colours"])[c[..., 0], c[..., 1], c[..., 2]]]
    else:
        if g.ndim == 4:
            g = luma(g)
        ramp = look.get("ramp") or [look.get("paper") or (12, 15, 21), look.get("ink") or (245, 128, 37)]
        ramp = np.array(ramp, np.uint8)
        k = len(ramp) - 1
        v = apply_tone(g.astype(np.float32) / 255.0, look) * k
        a = np.minimum(k - 1, v.astype(np.int32))
        out = ramp[a + ((v - a) * 255.0 > thr[None])]
    if px > 1:
        out = out.repeat(px, axis=1).repeat(px, axis=2)[:, :h, :w]
    return out


def write_mp4(frames, fps, path, look=None, audio=None):
    """An MP4 of grey frames in a look (see colour_frames). No look = Bayer 4x4 in amber."""
    look = look or {}
    n, h, w = frames.shape[:3]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-"]
    if audio:
        cmd += ["-i", audio]
    k = max(1, 1024 // w)
    cmd += ["-vf", f"scale={w * k}:{h * k}:flags=neighbor", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "14"]
    if audio:
        cmd += ["-c:a", "copy", "-shortest"]
    p = subprocess.Popen(cmd + [path], stdin=subprocess.PIPE)
    try:
        for i in range(0, n, 48):          # a part at a time: a long clip in colour is large
            p.stdin.write(colour_frames(frames[i:i + 48], look).tobytes())
    finally:
        p.stdin.close()
        if p.wait():
            raise RuntimeError("ffmpeg stopped with an error")
