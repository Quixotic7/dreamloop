"""Dreamloop local server. Run:  ./run.sh   then open http://127.0.0.1:8377"""
import json
import os
import random
import re
import shutil
import threading
import time
import uuid

import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

import engine

HERE = os.path.dirname(os.path.abspath(__file__))
CLIPS = os.path.join(HERE, "clips")
UPLOADS = os.path.join(HERE, "uploads")
SKETCHES = os.path.join(HERE, "sketches")
for d in (CLIPS, UPLOADS, SKETCHES):
    os.makedirs(d, exist_ok=True)

# Sketches are throwaway: a chosen one is copied into its clip when the clip is made.
for name in os.listdir(SKETCHES):
    path = os.path.join(SKETCHES, name)
    if name.endswith(".png") and time.time() - os.path.getmtime(path) > 7 * 86400:
        os.remove(path)

app = FastAPI()
dreamer = engine.Dreamer()
job = {"state": "idle"}       # idle | running | done | error | cancelled
latest = {"frame": None, "n": 0}
lock = threading.Lock()
stop_flag = threading.Event()

threading.Thread(target=dreamer.load, daemon=True).start()


def safe_id(s):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", s or "") or ".." in s:
        raise HTTPException(400, "bad id")
    return s


def resolve_src(src):
    """A picture the page may name: sketches/x.png, uploads/x.ext, clips/<id>/key_0.png or last.png."""
    if not re.fullmatch(r"(sketches|uploads|clips)/[A-Za-z0-9_.\-/]+", src or "") or ".." in src:
        raise HTTPException(400, "bad picture path")
    path = os.path.realpath(os.path.join(HERE, src))
    root = os.path.realpath(os.path.join(HERE, src.split("/")[0]))
    if not path.startswith(root + os.sep) or not os.path.isfile(path):
        raise HTTPException(400, f"picture not found: {src}")
    return path


def run(params, clip_id):
    out_dir = os.path.join(CLIPS, clip_id)

    def on_frame(i, total, frame, elapsed):
        latest["frame"], latest["n"] = frame.tobytes(), i
        job.update(done=i, total=total, eta=round(elapsed / i * (total - i), 1), w=frame.shape[1], h=frame.shape[0])

    try:
        engine.render(dreamer, params, out_dir, on_frame, stop_flag.is_set)
        job.update(state="done", clip=clip_id)
    except engine.Cancelled:
        shutil.rmtree(out_dir, ignore_errors=True)
        job.update(state="cancelled")
    except Exception as e:
        shutil.rmtree(out_dir, ignore_errors=True)
        job.update(state="error", error=f"{type(e).__name__}: {e}")


@app.get("/api/state")
def state():
    model = "ready" if dreamer.ready else ("error" if dreamer.error else "loading")
    return {"model": model, "model_error": dreamer.error, "job": job, "frame_n": latest["n"]}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()[:8]
    if not re.fullmatch(r"\.[a-z0-9]+", ext or ""):
        ext = ".bin"
    uid = uuid.uuid4().hex[:12] + ext
    path = os.path.join(UPLOADS, uid)
    with open(path, "wb") as fh:
        shutil.copyfileobj(file.file, fh)
    info = {"id": uid, "src": "uploads/" + uid, "name": file.filename}
    if (file.content_type or "").startswith("audio") or ext in (".wav", ".mp3", ".m4a", ".aif", ".aiff", ".flac", ".ogg"):
        try:
            info.update(engine.audio_info(path))
        except Exception as e:
            raise HTTPException(400, f"could not read that audio file: {e}")
    return info


@app.post("/api/sketch")
def sketch(params: dict):
    """A handful of quick pictures of one prompt, to choose from."""
    if not dreamer.ready:
        raise HTTPException(409, "model still loading")
    if job.get("state") == "running":
        raise HTTPException(409, "busy rendering")
    n = max(1, min(12, int(params.get("n") or 6)))
    seed = int(params.get("seed") or random.randrange(1, 10 ** 6))
    t0 = time.time()
    g = engine.sketch(dreamer, params.get("prompt") or "", params.get("style") or engine.DEFAULT_STYLE,
                      n, seed, params.get("quality") or "fast", bool(params.get("colour")), params.get("size") or 256)
    out = []
    for k in range(n):
        name = f"{time.strftime('%Y%m%d-%H%M%S')}-{seed}-{k}.png"
        engine.save_pic(g[k], os.path.join(SKETCHES, name))
        out.append({"src": "sketches/" + name, "prompt": params.get("prompt") or ""})
    return {"sketches": out, "seconds": round(time.time() - t0, 2)}


@app.post("/api/redraw")
def redraw(params: dict):
    """One chain picture painted again from itself in the style, size and colour given."""
    if not dreamer.ready:
        raise HTTPException(409, "model still loading")
    if job.get("state") == "running":
        raise HTTPException(409, "busy rendering")
    path = resolve_src(params.get("src"))
    seed = int(params.get("seed") or random.randrange(1, 10 ** 6))
    g = engine.redraw(dreamer, path, params.get("prompt") or "", params.get("style") or engine.DEFAULT_STYLE, seed,
                      params.get("quality") or "fast", bool(params.get("colour")), params.get("size") or 256,
                      float(params.get("change") or 0.6))
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{seed}-r{uuid.uuid4().hex[:4]}.png"
    engine.save_pic(g[0], os.path.join(SKETCHES, name))
    return {"src": "sketches/" + name, "prompt": params.get("prompt") or ""}


@app.post("/api/render")
def start(params: dict):
    if not dreamer.ready:
        raise HTTPException(409, "model still loading")
    with lock:
        if job.get("state") == "running":
            raise HTTPException(409, "already rendering")
        p = dict(params)
        chain = []
        for c in p.get("chain") or []:
            item = {"prompt": str(c.get("prompt") or "")}
            if c.get("src"):
                item["image_path"] = resolve_src(c["src"])
            chain.append(item)
        if not chain:
            raise HTTPException(400, "the chain is empty: sketch a prompt and pick a picture first")
        p["chain"] = chain
        if p.get("audio"):
            path = os.path.join(UPLOADS, safe_id(p["audio"]))
            if not os.path.exists(path):
                raise HTTPException(400, "audio upload not found")
            p["audio_path"] = path
        clip_id = time.strftime("%Y%m%d-%H%M%S-") + re.sub(r"[^a-z]", "", str(p.get("motion", "dream")))
        stop_flag.clear()
        latest["n"] = 0
        job.clear()
        job.update(state="running", done=0, total=0, eta=None, test=bool(p.get("test")))
        threading.Thread(target=run, args=(p, clip_id), daemon=True).start()
    return {"clip": clip_id}


@app.post("/api/cancel")
def cancel():
    stop_flag.set()
    return {"ok": True}


@app.get("/api/frame")
def frame():
    if latest["frame"] is None:
        raise HTTPException(404)
    return Response(latest["frame"], media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


@app.get("/api/clips")
def clips():
    out = []
    for name in sorted(os.listdir(CLIPS), reverse=True):
        meta = os.path.join(CLIPS, name, "meta.json")
        if os.path.exists(meta):
            with open(meta) as fh:
                m = json.load(fh)
            m.pop("envelopes", None)
            out.append(m)
    return out


@app.post("/api/clips/{clip_id}/export")
def export(clip_id: str, look: dict):
    """An MP4 of the clip in the look the page shows. The look is kept beside the clip as look.json."""
    d = os.path.join(CLIPS, safe_id(clip_id))
    try:
        with open(os.path.join(d, "meta.json")) as fh:
            m = json.load(fh)
    except OSError:
        raise HTTPException(404)
    matrix = look.get("matrix")
    if matrix is not None:
        arr = np.array(matrix, dtype=np.float32)
        if arr.ndim != 2 or arr.size == 0 or arr.shape[0] > 128 or arr.shape[1] > 128:
            raise HTTPException(400, "the dither pattern must be a grid no larger than 128 by 128")
    ramp = look.get("ramp")
    if ramp is not None:
        arr = np.array(ramp)
        if arr.ndim != 2 or arr.shape[1] != 3 or not 2 <= arr.shape[0] <= 64 or arr.min() < 0 or arr.max() > 255:
            raise HTTPException(400, "the colours must be 2 to 64 red, green, blue values")
    if not 1 <= int(look.get("pixel", 1)) <= 16:
        raise HTTPException(400, "the pixel size must be 1 to 16")
    cols = look.get("colours")
    if cols is not None:
        arr = np.array(cols)
        if arr.ndim != 2 or arr.shape[1] != 3 or not 2 <= arr.shape[0] <= 256 or arr.min() < 0 or arr.max() > 255:
            raise HTTPException(400, "a palette must be 2 to 256 red, green, blue values")
    if look.get("bits") is not None and not 1 <= int(look["bits"]) <= 8:
        raise HTTPException(400, "bits must be 1 to 8")
    shape = (m["frames"], m["h"], m["w"]) + ((3,) if m.get("channels") == 3 else ())
    frames = np.fromfile(os.path.join(d, m.get("file") or "gray.bin"), dtype=np.uint8).reshape(shape)
    audio = os.path.join(d, m["audio"]) if m.get("audio") else None
    out = os.path.join(d, "look.mp4")
    try:
        engine.write_mp4(frames, m["fps"], out, look, audio)
    except Exception as e:
        raise HTTPException(500, f"ffmpeg could not write the film: {e}")
    with open(os.path.join(d, "look.json"), "w") as fh:
        json.dump(look, fh)
    return FileResponse(out, media_type="video/mp4", filename=clip_id + ".mp4")


@app.delete("/api/clips/{clip_id}")
def delete(clip_id: str):
    path = os.path.join(CLIPS, safe_id(clip_id))
    if not os.path.isdir(path):
        raise HTTPException(404)
    shutil.rmtree(path)
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"), headers={"Cache-Control": "no-store"})


app.mount("/clips", StaticFiles(directory=CLIPS), name="clips")
app.mount("/sketches", StaticFiles(directory=SKETCHES), name="sketches")
app.mount("/uploads", StaticFiles(directory=UPLOADS), name="uploads")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8377, log_level="warning")
