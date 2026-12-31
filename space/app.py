import time

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from models import ASR_LANGS, Engine

app = FastAPI()
engine = Engine()


@app.get("/api/health")
def health():
    if engine.error:
        raise HTTPException(500, "model failed to load: " + engine.error)
    if not engine.ready:
        raise HTTPException(503, "loading")
    return {"ok": True}


@app.post("/api/phrase")
async def phrase(request: Request, lang: str = "auto"):
    if not engine.ready:
        raise HTTPException(503, "loading")
    if lang not in ("auto", *ASR_LANGS):
        raise HTTPException(400, "bad language")
    body = await request.body()
    audio = np.frombuffer(body[: len(body) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0
    if audio.size < 4000:  # under 0.25 s
        return {"skip": True}
    t = time.time()
    out = engine.process(audio, lang)
    out["ms"] = int((time.time() - t) * 1000)
    return out


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index():
    return FileResponse("static/index.html", headers={"Cache-Control": "no-store"})
