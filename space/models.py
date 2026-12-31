"""Speech recognition (Meta MMS) and translation (Meta NLLB-200), both on CPU."""
import os
import threading

import numpy as np
import torch

ASR_ID = os.environ.get("ASR_MODEL", "facebook/mms-1b-all")
MT_ID = os.environ.get("MT_MODEL", "facebook/nllb-200-distilled-600M")
ASR_LANGS = ["ilo", "tgl", "eng"]
NAMES = {"ilo": "Ilocano", "tgl": "Tagalog", "eng": "English"}
NLLB_CODES = {"ilo": "ilo_Latn", "tgl": "tgl_Latn", "eng": "eng_Latn"}

torch.set_num_threads(int(os.environ.get("THREADS", 2)))  # free Space hardware = 2 vCPU; the host reports far more


def enhance(audio: np.ndarray) -> np.ndarray:
    """Help quiet or muffled speech: remove rumble, lift treble a little, normalise level."""
    if audio.size == 0:
        return audio
    from scipy.signal import lfilter
    a = 0.969  # one-pole high-pass, ~80 Hz at 16 kHz
    hp = lfilter([a, -a], [1.0, -a], audio).astype(np.float32)
    lifted = hp.copy()
    lifted[1:] += 0.45 * (hp[1:] - hp[:-1])
    peak = float(np.max(np.abs(lifted))) or 1.0
    gain = min(0.7 / peak, 40.0)
    return np.clip(lifted * gain, -1.0, 1.0).astype(np.float32)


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
                max_new_tokens=200,
                num_beams=2,
            )
        return self.tok.batch_decode(out, skip_special_tokens=True)[0].strip()

    def process(self, audio: np.ndarray, lang: str = "auto") -> dict:
        audio = enhance(audio[: 16000 * 20])
        langs = ASR_LANGS if lang == "auto" else [lang]
        with self.lock:
            # Start with whichever adapter is loaded already, to skip one swap.
            order = sorted(langs, key=lambda l: l != self.current)
            results = [(l, *self._recognise(audio, l)) for l in order]
            results = [r for r in results if r[1]]
            if not results:
                return {"skip": True}
            best_lang, text, score = max(results, key=lambda r: r[2])
            english = self._translate(text, best_lang)
        return {
            "skip": False,
            "lang": best_lang,
            "language": NAMES[best_lang],
            "text": text,
            "english": english,
            "confidence": "low" if score < -0.6 else "ok",
        }
