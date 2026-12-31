"""Speech-to-text service: Meta MMS, used here for Ilocano (ilo), Tagalog (tgl) and English (eng).

POST /transcribe?lang=auto|ilo|tgl|eng  with a body of raw 16 kHz mono 16-bit PCM.
Returns {"candidates": [{"lang": "ilo", "text": "..."}, ...]}.
With lang=auto the audio is transcribed once per language; the bot lets Claude
decide which transcript is the real one.
"""
import os
import threading

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from transformers import AutoProcessor, Wav2Vec2ForCTC

MODEL_ID = os.environ.get("MMS_MODEL", "facebook/mms-1b-all")
# MMS language codes to try in auto mode. Each one adds a full pass over the audio.
LANGS = [l.strip() for l in os.environ.get("STT_LANGS", "ilo,tgl,eng").split(",") if l.strip()]
MAX_SECONDS = 30

torch.set_num_threads(int(os.environ.get("STT_THREADS", os.cpu_count() or 2)))

app = FastAPI()
lock = threading.Lock()  # one transcription at a time: the language adapter is shared state
state = {"ready": False}


def load():
    processor = AutoProcessor.from_pretrained(MODEL_ID, target_lang=LANGS[0])
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID, target_lang=LANGS[0], ignore_mismatched_sizes=True)
    model.eval()
    # Touch every language once so its adapter file is downloaded before the first request.
    for lang in reversed(LANGS):
        processor.tokenizer.set_target_lang(lang)
        model.load_adapter(lang)
    state.update(processor=processor, model=model, current=LANGS[0], ready=True)


threading.Thread(target=load, daemon=True).start()


def run(audio: np.ndarray, lang: str) -> str:
    processor, model = state["processor"], state["model"]
    if state["current"] != lang:
        processor.tokenizer.set_target_lang(lang)
        model.load_adapter(lang)
        state["current"] = lang
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**inputs).logits
    ids = torch.argmax(logits, dim=-1)[0]
    return processor.decode(ids)


@app.get("/health")
def health():
    if not state["ready"]:
        raise HTTPException(503, "loading model")
    return {"ok": True}


@app.post("/transcribe")
async def transcribe(request: Request, lang: str = "auto"):
    if not state["ready"]:
        raise HTTPException(503, "loading model")
    if lang not in ("auto", *LANGS):
        raise HTTPException(400, "lang must be auto or one of: " + ", ".join(LANGS))
    body = await request.body()
    audio = np.frombuffer(body[: len(body) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0
    if audio.size < 1600:
        return {"candidates": []}
    audio = audio[: 16000 * MAX_SECONDS]
    langs = LANGS if lang == "auto" else [lang]
    out = []
    with lock:
        # Start with whichever adapter is already loaded to avoid a needless swap.
        for l in sorted(langs, key=lambda l: l != state["current"]):
            out.append({"lang": l, "text": run(audio, l)})
    return {"candidates": out}
