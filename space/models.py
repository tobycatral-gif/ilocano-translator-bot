"""Speech recognition (Meta MMS) and translation (Meta NLLB-200), both on CPU."""
import os
import threading

import numpy as np
import torch

ASR_ID = os.environ.get("ASR_MODEL", "facebook/mms-1b-all")
MT_ID = os.environ.get("MT_MODEL", "facebook/nllb-200-distilled-1.3B")
ASR_LANGS = ["ilo", "tgl", "eng"]
NAMES = {"ilo": "Ilocano", "tgl": "Tagalog", "eng": "English"}
NLLB_CODES = {"ilo": "ilo_Latn", "tgl": "tgl_Latn", "eng": "eng_Latn"}

torch.set_num_threads(int(os.environ.get("THREADS", 2)))  # free Space hardware = 2 vCPU; the host reports far more


def enhance(audio: np.ndarray) -> np.ndarray:
    """Remove low rumble and even out the level. Kept gentle on purpose: strong boosting
    turns room noise into fake 'speech'."""
    if audio.size == 0:
        return audio
    from scipy.signal import lfilter
    a = 0.969  # one-pole high-pass, ~80 Hz at 16 kHz
    hp = lfilter([a, -a], [1.0, -a], audio).astype(np.float32)
    try:  # spectral noise reduction: learns the steady background hiss/hum and removes it
        import noisereduce as nr
        # The phrase starts with ~0.15 s of room sound recorded just before speaking: use it as the noise sample.
        noise = hp[:2400] if hp.size > 8000 else None
        hp = nr.reduce_noise(y=hp, sr=16000, y_noise=noise, stationary=True, prop_decrease=0.6).astype(np.float32)
    except Exception as e:  # never let clean-up break recognition
        print("noise reduction skipped:", e, flush=True)
    peak = float(np.max(np.abs(hp))) or 1.0
    gain = min(0.9 / peak, 6.0)
    return np.clip(hp * gain, -1.0, 1.0).astype(np.float32)


def looks_like_speech(text: str) -> bool:
    """Reject recogniser output made of stray letters ('p p pa p'), which is what noise produces."""
    words = [w for w in text.split() if w]
    if not words:
        return False
    real = [w for w in words if len(w) >= 3]
    return len(real) >= 1 and len(real) / len(words) >= 0.5


class Engine:
    def __init__(self):
        self.ready = False
        self.error = None
        self.lock = threading.Lock()  # the shared adapter makes recognition one-at-a-time
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoProcessor, AutoTokenizer, Wav2Vec2ForCTC

            self.proc = AutoProcessor.from_pretrained(ASR_ID, target_lang=ASR_LANGS[0])
            self.asr = Wav2Vec2ForCTC.from_pretrained(ASR_ID, target_lang=ASR_LANGS[0], ignore_mismatched_sizes=True).eval()
            self.current = ASR_LANGS[0]
            self.tok = AutoTokenizer.from_pretrained(MT_ID)
            self.mt = AutoModelForSeq2SeqLM.from_pretrained(MT_ID).eval()
            self.ready = True
            print("models ready", flush=True)
        except Exception as e:  # surfaced on /api/health
            self.error = repr(e)
            print("model load failed:", self.error, flush=True)

    def _recognise(self, audio: np.ndarray, lang: str):
        if self.current != lang:
            self.proc.tokenizer.set_target_lang(lang)
            self.asr.load_adapter(lang)
            self.current = lang
        inputs = self.proc(audio, sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            logits = self.asr(**inputs).logits[0]
        logp = torch.log_softmax(logits, dim=-1)
        best, ids = logp.max(dim=-1)
        blank = self.proc.tokenizer.pad_token_id
        speech = ids != blank
        # Confidence: mean log-probability on non-blank frames. The adapter for the language
        # actually spoken tends to be the most confident, which is how Auto picks a language.
        score = float(best[speech].mean()) if bool(speech.any()) else -99.0
        text = self.proc.decode(ids).strip()
        return text, score

    def _translate(self, text: str, lang: str) -> str:
        if lang == "eng" or not text:
            return text
        self.tok.src_lang = NLLB_CODES[lang]
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=256)
        with torch.inference_mode():
            out = self.mt.generate(
                **enc,
                forced_bos_token_id=self.tok.convert_tokens_to_ids("eng_Latn"),
                max_new_tokens=min(200, 2 * enc["input_ids"].shape[1] + 10),
                num_beams=2,
                no_repeat_ngram_size=3,
                repetition_penalty=1.3,
            )
        return self.tok.batch_decode(out, skip_special_tokens=True)[0].strip()

    def process(self, audio: np.ndarray, lang: str = "auto", hint: str = "") -> dict:
        audio = enhance(audio[: 16000 * 20])
        langs = ASR_LANGS if lang == "auto" else [lang]
        with self.lock:
            # Start with whichever adapter is loaded already, to skip one swap.
            order = sorted(langs, key=lambda l: l != self.current)
            results = [(l, *self._recognise(audio, l)) for l in order]
            results = [r for r in results if r[1]]
            if not results:
                return {"skip": True}
            # Sticky auto-detect: the language of the previous phrase gets a small head start,
            # so it only switches when another language is clearly a better match.
            best_lang, text, score = max(results, key=lambda r: r[2] + (0.15 if r[0] == hint else 0.0))
            if not looks_like_speech(text) or score < -1.2:
                return {"skip": True}
            english = self._translate(text, best_lang)
        return {
            "skip": False,
            "lang": best_lang,
            "language": NAMES[best_lang],
            "text": text,
            "english": english,
            "confidence": "low" if score < -0.6 else "ok",
        }
