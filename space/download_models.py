"""Runs once at build time: fetch both models and the MMS language adapters."""
from transformers import AutoModelForSeq2SeqLM, AutoProcessor, AutoTokenizer, Wav2Vec2ForCTC

from models import ASR_ID, MT_ID, ASR_LANGS

for lang in ASR_LANGS:
    AutoProcessor.from_pretrained(ASR_ID, target_lang=lang)
    m = Wav2Vec2ForCTC.from_pretrained(ASR_ID, target_lang=lang, ignore_mismatched_sizes=True)
    m.load_adapter(lang)
    del m
AutoTokenizer.from_pretrained(MT_ID)
AutoModelForSeq2SeqLM.from_pretrained(MT_ID)
print("models downloaded")
