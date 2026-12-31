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
async def phrase(request: Request, lang: str = "auto", hint: str = ""):
    if not engine.ready:
        raise HTTPException(503, "loading")
    if lang not in ("auto", *ASR_LANGS):
        raise HTTPException(400, "bad language")
    body = await request.body()
    audio = np.frombuffer(body[: len(body) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0
    if audio.size < 4000:  # under 0.25 s
        return {"skip": True}
    t = time.time()
    out = engine.process(audio, lang, hint if hint in ASR_LANGS else "")
    out["ms"] = int((time.time() - t) * 1000)
    return out


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index():
    return FileResponse("static/index.html", headers={"Cache-Control": "no-store"})


# ---- self-test: synthesise real speech with Meta MMS-TTS, then run it through the pipeline ----
SAMPLES = [
    ("ilo", "Naimbag a bigat yo amin. Mapanak idiay tiendaan."),
    ("tgl", "Magandang umaga po. Pupunta ako sa palengke mamaya."),
    ("eng", "Good morning everyone. I am going to the market later."),
]


@app.get("/api/selftest")
def selftest():
    if not engine.ready:
        raise HTTPException(503, "loading")
    import torch
    from transformers import AutoModelForTextToWaveform, AutoTokenizer

    out = []
    for lang, sentence in SAMPLES:
        try:
            tok = AutoTokenizer.from_pretrained(f"facebook/mms-tts-{lang}")
            tts = AutoModelForTextToWaveform.from_pretrained(f"facebook/mms-tts-{lang}")
        except Exception:  # no voice model available: check the translation step on its own
            t = time.time()
            with engine.lock:
                english = engine._translate(sentence, lang)
            out.append({"expected": lang, "mode": "text only", "spoken": sentence, "language": "(typed text)",
                        "ms": int((time.time() - t) * 1000), "seconds_of_audio": 0, "text": sentence, "english": english})
            continue
        with torch.inference_mode():
            wav = tts(**tok(sentence, return_tensors="pt")).waveform[0].numpy().astype(np.float32)
        for mode in ("auto", lang):
            t = time.time()
            r = engine.process(wav, mode)
            r.update(spoken=sentence, expected=lang, mode=mode, seconds_of_audio=round(len(wav) / 16000, 1),
                     ms=int((time.time() - t) * 1000))
            out.append(r)
    return {"results": out}
