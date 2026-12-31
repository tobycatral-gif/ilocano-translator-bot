---
title: Ilocano Tagalog Live Translator
emoji: 🎙️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Live transcriber + English translator (Ilocano, Tagalog, English)

Open the Space on your phone, tap **Start**, and speak. Each phrase is transcribed
and translated to English after you pause.

- Speech recognition: Meta MMS (`facebook/mms-1b-all`), adapters `ilo`, `tgl`, `eng`
- Translation: Meta NLLB-200 (`facebook/nllb-200-distilled-600M`)
- Runs entirely on this Space's free CPU. No paid APIs, no keys.

Both models are licensed CC-BY-NC 4.0 (non-commercial use only).

Speed: on the free 2-CPU hardware, expect a few seconds per phrase, longer in Auto mode,
which tries each language. Picking a fixed language is faster.
The Space sleeps when unused and takes a minute or two to wake.
