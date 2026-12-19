<p align="center"><img src="assets/banner.svg" alt="Lip Reading banner" width="100%"></p>

# Lip Reading — Bangla + English Visual Speech Toolkit

**Landmark-based lip-reading prototype: mouth features, visemes, DTW phrase recognition, silent Bangla commands, subtitles, streaming and big-text accessibility — zero dependencies, no model download, fully offline.**

![License: MIT](https://img.shields.io/badge/License-MIT-C9A227) ![Python](https://img.shields.io/badge/Python-3.11%2B-0A1F44) ![CI](https://img.shields.io/badge/CI-GitHub%20Actions-0A1F44) ![Version](https://img.shields.io/badge/version-0.1.0-C9A227) ![PRs Welcome](https://img.shields.io/badge/PRs-welcome-C9A227)

By **Abu Samet Ibna Haque** · Navy/gold True North branding

## Why this exists
Production visual speech recognition needs large trained models and datasets (see [docs/research.md](docs/research.md): LipBengal, BenAV, English LRW). But builders, accessibility prototypes and silent-command interfaces need a small, inspectable starting layer. This repo is that layer: bring landmarks from MediaPipe (468) or dlib (68), get features/visemes/phrase matches with confidence and honest unknown rejection.

## Features
- **Landmark input** — MediaPipe 468, dlib 68, or mouth-only points; JSON/CSV loaders
- **Mouth features** — width/height/aspect/openness/roundness/area/corner-lift + velocity deltas
- **Viseme classifier + maps** — rule-based frame visemes; English phoneme and Bangla grapheme → viseme maps
- **Phrase training** — DTW template matching, confidence, margin, **unknown rejection**
- **Advanced** — multi-speaker diarization by face-track id, emotion-from-mouth *hints*, silent Bangla command mode, SRT subtitle generator, lip-sync viseme score vs transcript, augmentation (noise/speed/scale), k-fold cross-validation, model export/import JSON, real-time streaming API, deaf-accessibility big-text output (text + HTML)
- **PPM frame analyzer** — mouth-ROI openness proxy for frame sequences
- **Dataset builder** — consent-gated, train/test split, label/speaker stats
- **Metrics** — accuracy, precision/recall/F1, confusion matrix, WER/CER
- **Privacy** — consent required, local-only, not surveillance

<p align="center"><img src="assets/architecture.svg" alt="Architecture" width="100%"></p>

## Quick start
```bash
git clone https://github.com/abusamet/lip-reading.git
cd lip-reading
PYTHONPATH=src python -m lip_reading demo
PYTHONPATH=src python -m lip_reading visemes "mama" 
PYTHONPATH=src python -m lip_reading visemes "মা" --lang bn
PYTHONPATH=src python examples/demo.py
PYTHONPATH=src python -m unittest discover -s tests -v
```
Not on PyPI — install from git or run with `PYTHONPATH=src`.

## Library
```python
from lip_reading import demo_recognizer, synthetic_frames, text_to_visemes
from lip_reading.core import DEMO_PHRASES
from lip_reading.advanced import SilentCommandMode, accessibility_output
r = demo_recognizer()
print(r.predict(synthetic_frames(DEMO_PHRASES["dhonnobad"])))
print(text_to_visemes("মা", "bn"))
print(accessibility_output({"label": "dhonnobad", "confidence": 0.9})["display"])
```

## Optional OpenAI adapter (GPT-6.3 Astra)
Cloud mode is **opt-in**. Frames leave your device — only send a consenting speaker's video.
```bash
export OPENAI_API_KEY="..."   # never hardcode/commit this
# optional: export OPENAI_MODEL="gpt-6.3-astra"
```
```python
from lip_reading.openai_adapter import OpenAILipReader, read_with_fallback
reader = OpenAILipReader()  # model gpt-6.3-astra, Responses API
print(reader.read_frames([open("frame1.jpg","rb").read()], lang="bn", consent=True))
# No key / no consent -> automatic local viseme-engine fallback:
print(read_with_fallback([], local_frames=my_landmark_frames))
```
- Pricing used by the cost estimator: **$8 / $40 per 1M input/output tokens** (verify current pricing and that `gpt-6.3-astra` is available on your account; override via `OPENAI_MODEL`).
- Dry-run/mock mode for tests: `OpenAILipReader(dry_run=True)` — no key, no network.
- Consent gate: without `consent=True` nothing is sent.

## Honest limitations
- **Prototype, not production ASR.** DTW templates work for small, consented, per-speaker phrase sets — not open-vocabulary speech.
- No face/landmark detector included; you supply landmarks (e.g. MediaPipe export). PPM mode is an ROI darkness proxy.
- Visemes are ambiguous (/p,b,m/ look alike); confidence + unknown rejection are features, not decoration.
- Emotion output is a mouth-shape hint only. Lip-sync score compares viseme sequences, not audio waveforms.
- Real accuracy needs a trained VSR model on consented data (LipBengal/BenAV are starting points).

## Privacy & ethics
Use only with the speaker's informed consent. Not for surveillance, identification, or covert recording. Features stay local. Never use lip reading alone for legal/medical decisions.

## Roadmap
- Optional MediaPipe exporter example, ONNX VSR adapter interface, Bangla phrase packs, web demo.

## Contributing
PRs welcome — stdlib-only core, tests required, never commit face data.

## License
MIT © 2026 Abu Samet Ibna Haque
