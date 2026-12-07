# 1. The voice engine is Qwen3-TTS Base, run by faster-qwen3-tts

Date: 2026-12-06. Replaces the Fun-CosyVoice 3 engine (on vLLM 0.9.0).

## Context

Every spoken word in Phansora (SpokenVerse, Narrava narration, Book Alchemy lessons, voice
previews) comes from one in-process engine that clones a voice from a short reference clip.
That was Fun-CosyVoice 3 0.5B, accelerated by vLLM. It needed a git checkout of CosyVoice,
its requirements installed with pins stripped, vLLM 0.9.0 (which held torch at 2.7.0 and
transformers at 4.51.3) and a ModelScope download: about 12.7 GB on disk.

Qwen3-TTS 1.7B was compared on prod through a test bench (`/var/www/tts-test`), with every
built-in voice read by both engines. Its cloned voices sounded better. Three ways of running
it were measured on the A4000:

| How | Real-time factor | GPU | Disk |
|---|---:|---:|---:|
| qwen-tts, plain | about 7.5 (slower than real time) | | |
| vLLM-Omni 0.18 (Docker) | about 0.6 | 12.9 GB | 23.3 GB image + model |
| faster-qwen3-tts 0.5.4 | about 0.5 | about 5.5 GB | about 10.2 GB with the model |

CosyVoice on vLLM ran at about 0.35. vLLM 0.10+ wheels need glibc 2.31; prod is CentOS
Stream 8 (glibc 2.28), so only the Docker route could run a current vLLM.

## Decision

- The engine is **Qwen3-TTS 1.7B Base** (the cloning model only; not CustomVoice or
  VoiceDesign), run in-process by **faster-qwen3-tts**, which records the per-step GPU work
  once as CUDA graphs. No vLLM.
- The model is named by `TTS_MODEL` and lives in the Hugging Face cache.
- The **delivery direction** ("speak calmly") is removed from the whole app. The Base model
  does not take one; a voice reads the way its reference clip was spoken.
- **Speed** stays, as a pitch-preserving tempo change on the rendered audio (ffmpeg
  `atempo`), because the model has no speed control.
- The two engine packages are installed with `--no-deps` by `make install-tts`; their
  runtime libraries are pinned in `requirements.txt`. qwen-tts-hf otherwise pulls gradio and
  an older fastapi.

## Consequences

- About 2.5 GB less on disk than CosyVoice, and no separate checkout to keep in step.
- Synthesis is somewhat slower than CosyVoice on vLLM (RTF 0.5 against 0.35), still about
  twice real time.
- transformers moves from 4.51.3 to 5.15.1, held there: 5.24 breaks the speech tokenizer.
- Cantonese (`yue`) is no longer offered; the model speaks en, zh, ja, ko, de, fr, ru, pt,
  es and it.
- Stored `instruct_text` on voices, Narrava narrations and Book Alchemy courses is ignored,
  not migrated.
- The CUDA-graph recording still needs the GPU to itself, so the load keeps running inside
  `gpu.exclusive()` (`shared/gpu.py`).
