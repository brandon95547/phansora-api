"""Qwen3-TTS adapter — the project's voice engine (voice cloning only).

Qwen3-TTS 1.7B Base (``TTS_MODEL``, e.g. ``Qwen/Qwen3-TTS-12Hz-1.7B-Base``) speaks new text
in the voice of a short reference clip. Given the clip's transcript (``prompt_text``; voices
store it as ``ref_text``) it matches the voice closely; without one it falls back to the
speaker's overall sound alone (x-vector mode), a looser match. It replaced Fun-CosyVoice 3
on 2026-12-06: it sounded better in a side-by-side of every built-in voice, and it is smaller
on disk with no vLLM or CosyVoice checkout behind it.

It runs through faster-qwen3-tts, which records the model's per-step GPU work once as CUDA
graphs and replays it. Without that, one CPU core feeding the GPU thousands of tiny steps
set the pace: about 7.5x slower than real time on prod's A4000, against about 2x faster with
it (measured 2026-12-06, 20 s of audio in 10 s). The recording happens once, in
``warmup()`` at load, and needs the GPU to itself — see shared/gpu.py, and ``_load`` below.
faster-qwen3-tts runs only on an NVIDIA GPU.

There is no delivery instruction. The base (cloning) model does not take one: a voice reads
the way its reference clip was spoken. Speed is not native to the model either; it is a
pitch-preserving tempo change applied to the rendered audio (shared/utils/ffmpeg.py).

Exposes the backend surface used by ``adapters.backend``:
    * ``synthesize_to_file(...)`` — async, writes a WAV to ``out_path``
    * ``_discover_voices_sync()`` / ``list_voices()`` — the selectable presets ("default")
    * ``preload()`` — load the model once (called at FastAPI startup)
    * ``unavailable_reason()`` — why this process cannot synthesize, or None

Settings (.env): TTS_MODEL (required), TTS_DEFAULT_REF + TTS_DEFAULT_REF_TEXT (the built-in
"default" voice; without them only cloned voices work), TTS_MAX_CHARS, TTS_SPEED,
TTS_MAX_SEQ_LEN. The model downloads to the Hugging Face cache on first load (`make
install-tts` fetches it ahead of time).
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import tempfile
import uuid
import wave
from pathlib import Path
from threading import Lock
from typing import Callable, Optional

from phansora.products.spokenverse import admission
from phansora.shared import gpu, memory
from phansora.shared.utils.ffmpeg import change_tempo_wav
from phansora.shared.utils.tts_text import normalize_for_tts

from .pieces import split_into_pieces

logger = logging.getLogger(__name__)

_MODEL_LOCK = Lock()      # guards the one-per-process model construction
_MODEL = None             # the loaded FasterQwen3TTS
_DEAD: Optional[str] = None  # set once the CUDA context is beyond repair — see _poisoned

_AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"}
_DEFAULT_VOICES = ["default"]

# The languages the model speaks, by the codes the app stores (whisper's codes, which also
# transcribe the reference clips), and the names the model takes. "auto" lets it decide.
_MODEL_LANGUAGE = {
    "en": "English", "zh": "Chinese", "ja": "Japanese", "ko": "Korean", "de": "German",
    "fr": "French", "ru": "Russian", "pt": "Portuguese", "es": "Spanish", "it": "Italian",
    "auto": "Auto",
}
LANGUAGES = list(_MODEL_LANGUAGE)
LANGUAGE_DEFAULT = "en"

# Speed is applied after rendering (atempo), within the range one atempo pass allows.
SPEED_MIN, SPEED_MAX, SPEED_DEFAULT = 0.5, 2.0, 1.0

# Characters per piece. A piece is read in one pass, so this trades how often a render can
# stop or step aside (admission.py) against how many joins the audio has. 400 characters is
# about 25 s of speech and about 13 s of rendering on prod. Override with TTS_MAX_CHARS.
MAX_CHARS_DEFAULT = 400

# The model's working length in tokens: the reference clip and its transcript, the piece,
# and the audio it writes (12 tokens a second). 4096 leaves room for a 400-character piece
# beside a 20 s reference. Override with TTS_MAX_SEQ_LEN.
MAX_SEQ_LEN_DEFAULT = 4096

# faster-qwen3-tts keeps each reference clip's prepared prompt, keyed by its path. Every
# voice preview is a new pending clip, so over a long uptime that grows without end; past
# this many entries it is cleared and rebuilt as voices are used.
_PROMPT_CACHE_MAX = 64

# A reference clip is trimmed when it is longer than this (uploads are already capped in
# voices.py, but the default voice and direct paths may not be).
_REF_MAX_SECONDS = 20.0
_REF_TRIM_SECONDS = 15.0


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, "").split("#", 1)[0].strip() or default


def _env_number(name: str, default, kind=float):
    raw = _env(name)
    try:
        return kind(raw) if raw else default
    except ValueError:
        return default


class SynthesisStopped(RuntimeError):
    """The caller asked this render to stop (``should_stop``) — not an engine fault."""


class EngineNeedsRestart(RuntimeError):
    """The CUDA context is broken for the life of this process. Only a restart fixes it."""


# A failed CUDA-graph capture leaves PyTorch's allocator with a capture permanently
# "underway", and every allocation after that asserts (shared/gpu.py has the history). A load
# that fails like this is remembered and never retried: retrying cannot succeed. Matched on
# the messages torch and CUDA actually produce; "cuda error" is deliberately broad, since a
# sticky CUDA error at load leaves a context torch cannot clear either way.
_POISON_MARKERS = (
    "previous error during capture",
    "captures_underway",
    "cuda error",
)


def _poisoned(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in _POISON_MARKERS)


def unavailable_reason() -> Optional[str]:
    """Why this process can no longer synthesize, or None if it can (or hasn't tried).

    Read by ``/health`` and checked before a generation is admitted, so a wedged engine
    answers with "restart me" instead of a 500 per request.
    """
    return _DEAD


def _model_name() -> str:
    name = _env("TTS_MODEL")
    if not name:
        raise RuntimeError(
            "No voice model configured. Set TTS_MODEL in .env "
            "(e.g. Qwen/Qwen3-TTS-12Hz-1.7B-Base)."
        )
    return name


def _load():
    """Load the model once per process (lock-guarded, cached) and record its CUDA graphs.

    Called from ``preload`` at startup so requests never pay for it; a request that races
    the warmup waits here. The whole load holds the GPU exclusively: ``warmup()`` captures
    the CUDA graphs, and any other CUDA work during a capture breaks the process's context
    for good (shared/gpu.py).
    """
    global _MODEL, _DEAD
    with _MODEL_LOCK:
        if _MODEL is not None:
            return _MODEL
        if _DEAD:
            raise EngineNeedsRestart(_DEAD)
        name = _model_name()
        try:
            import torch  # type: ignore

            if not torch.cuda.is_available():
                raise RuntimeError("The voice engine needs an NVIDIA GPU with CUDA; none is available.")
            from faster_qwen3_tts import FasterQwen3TTS  # type: ignore

            max_seq_len = _env_number("TTS_MAX_SEQ_LEN", MAX_SEQ_LEN_DEFAULT, int)
            logger.info("Loading voice model %s (max_seq_len=%d). Before: %s.", name, max_seq_len, memory.describe())
            with gpu.exclusive("the voice engine load"):
                model = FasterQwen3TTS.from_pretrained(
                    name, device="cuda", dtype=torch.bfloat16, max_seq_len=max_seq_len,
                )
                model.warmup()
            _MODEL = model
            logger.info("Voice model loaded and its CUDA graphs captured; %s.", memory.describe())
        except gpu.GpuBusy:
            # Nothing was loaded and nothing was corrupted: the device was busy. The next
            # request tries again on an idle GPU, and the engine is NOT marked dead.
            raise
        except Exception as e:  # noqa: BLE001
            detail = f"{type(e).__name__}: {e}"
            if _poisoned(detail):
                _DEAD = (
                    "The voice engine's CUDA context is unusable in this process and cannot "
                    "be repaired from inside it — restart the API "
                    f"(systemctl restart phansora-api). Original error: {detail}"
                )
                logger.error("Voice model load left CUDA unusable — this process cannot synthesize: %s", detail)
                raise EngineNeedsRestart(_DEAD) from e
            raise RuntimeError(
                f"Could not load the voice model {name} — check TTS_MODEL and that "
                f"faster-qwen3-tts is installed (make install-tts).\nOriginal error: {detail}"
            ) from e
        return _MODEL


def preload() -> None:
    """Load the model and capture its CUDA graphs so the first real request is fast.

    Safe from a background thread (a racing request waits on the same load). Every failure is
    logged, never raised: the API keeps serving everything else, and a request retries the
    load unless the CUDA context is broken.
    """
    try:
        _load()
    except Exception as e:  # noqa: BLE001
        logger.warning("Voice engine preload skipped (model load failed): %s: %s", type(e).__name__, e)


def _probe_seconds(path: str) -> float:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nokey=1:noprint_wrappers=1", str(path)],
            capture_output=True, text=True, timeout=30,
        )
        return float((out.stdout or "0").strip() or 0)
    except Exception:  # noqa: BLE001 — an unreadable length just skips the trim
        return 0.0


def _ensure_ref_length(ref_clip: str) -> tuple[str, Optional[str]]:
    """Trim a reference clip over ``_REF_MAX_SECONDS`` to its first ``_REF_TRIM_SECONDS``.

    Returns (path_to_use, temp_to_delete_or_None)."""
    if _probe_seconds(ref_clip) <= _REF_MAX_SECONDS:
        return ref_clip, None
    tmp = str(Path(tempfile.gettempdir()) / f"voiceref_{uuid.uuid4().hex}.wav")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(ref_clip), "-t", str(_REF_TRIM_SECONDS),
             "-ac", "1", "-ar", "24000", tmp],
            check=True, capture_output=True, timeout=60,
        )
        return tmp, tmp
    except Exception:  # noqa: BLE001 — best effort; the engine reports a clip it cannot read
        logger.warning("Could not trim the reference clip %s; using it as is.", ref_clip, exc_info=True)
        return ref_clip, None


def _resolve_reference(voice: str, speaker: Optional[str], ref_audio: Optional[str]) -> Optional[str]:
    for candidate in (ref_audio, speaker, voice):
        c = str(candidate or "").strip()
        if not c:
            continue
        p = Path(c)
        if p.suffix.lower() in _AUDIO_SUFFIXES and p.is_file():
            return str(p)
    return None


def _model_language(language: Optional[str]) -> str:
    code = str(language or "").strip().lower()
    return _MODEL_LANGUAGE.get(code, "Auto")


def _limit_prompt_cache(model) -> None:
    cache = getattr(model, "_voice_prompt_cache", None)
    if isinstance(cache, dict) and len(cache) > _PROMPT_CACHE_MAX:
        cache.clear()


def _write_wav(path: Path, samples, sample_rate: int) -> None:
    """Write float samples (-1..1) as a 16-bit mono WAV."""
    import numpy as np  # type: ignore

    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())


def _synthesize_sync(
    text: str,
    out_path: Path,
    voice: str,
    speaker: Optional[str],
    language: Optional[str],
    ref_audio: Optional[str],
    prompt_text: Optional[str] = None,
    speed: Optional[float] = None,
    *,
    should_stop: Optional[Callable[[], bool]] = None,
) -> None:
    text = (text or "").strip()
    if not text:
        raise ValueError("Empty text; nothing to synthesize.")

    ref_clip = _resolve_reference(voice, speaker, ref_audio) or _env("TTS_DEFAULT_REF")
    if not ref_clip:
        raise RuntimeError(
            "The voice engine needs a reference clip. Select a cloned voice, or set "
            "TTS_DEFAULT_REF (and TTS_DEFAULT_REF_TEXT) for the default voice."
        )
    # The clip's transcript gives the closest match. A voice without one is cloned from
    # the speaker's sound alone.
    ref_text = (prompt_text or "").strip() or (_env("TTS_DEFAULT_REF_TEXT") if ref_clip == _env("TTS_DEFAULT_REF") else "")

    speed = max(SPEED_MIN, min(SPEED_MAX, float(
        speed if speed is not None else _env_number("TTS_SPEED", SPEED_DEFAULT))))
    max_chars = _env_number("TTS_MAX_CHARS", MAX_CHARS_DEFAULT, int)
    lang = _model_language(language)

    model = _load()

    import numpy as np  # type: ignore

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ref_clip, ref_tmp = _ensure_ref_length(ref_clip)
    try:
        parts: list = []
        sample_rate = 24000
        for piece in split_into_pieces(text, max_chars):
            # Checked between pieces, the only place a thread can stop cleanly: when one
            # chunk of a file fails, the others stop rather than keep the GPU for audio
            # nobody will get.
            if should_stop is not None and should_stop():
                raise SynthesisStopped("Stopped: another part of this file failed.")
            # One shared engine, one call at a time, taken per piece so a book steps aside
            # for a person within seconds (spokenverse/admission.py, rule 4).
            with admission.turn():
                wavs, sample_rate = model.generate_voice_clone(
                    text=piece, language=lang, ref_audio=ref_clip, ref_text=ref_text,
                    xvec_only=not ref_text,
                )
                _limit_prompt_cache(model)
            parts.extend(w for w in wavs if len(w))
        if not parts:
            raise RuntimeError("The voice engine produced no audio.")
        _write_wav(out_path, np.concatenate(parts), sample_rate)
        if abs(speed - 1.0) > 1e-3:
            change_tempo_wav(out_path, speed)
        if not out_path.is_file() or out_path.stat().st_size == 0:
            raise RuntimeError("The voice engine produced no audio.")
    finally:
        if ref_tmp:
            Path(ref_tmp).unlink(missing_ok=True)


async def synthesize_to_file(
    text: str,
    out_path: Path,
    voice: str,  # reference-clip path for cloning, or a preset name ("default")
    use_gpu: bool = True,  # accepted for interface parity; the engine always runs on the GPU
    speaker: Optional[str] = None,  # optional alias; treated like voice
    language: Optional[str] = None,  # one of LANGUAGES
    ref_audio: Optional[str] = None,  # explicit reference clip for cloning
    prompt_text: Optional[str] = None,  # transcript of the reference clip
    speed: Optional[float] = None,  # 0.5-2.0, applied after rendering
    should_stop: Optional[Callable[[], bool]] = None,  # polled between pieces; True abandons the file
    **_ignored,
) -> None:
    # Spoken-form normalization happens here, at the engine boundary, so every caller gets
    # it: Narrava Studio narration, SpokenVerse txt-to-audio, Book Alchemy, voice previews
    # and the CLI all come through this function. It must run before the text is split
    # into pieces: its main job is removing abbreviation periods the splitter would take
    # for sentence ends. It is idempotent, so the pipeline running it first costs nothing.
    #
    # prompt_text is NOT normalized: it is the reference clip's verbatim transcript.
    _ = use_gpu
    text = normalize_for_tts(text)
    await asyncio.to_thread(
        _synthesize_sync,
        text, out_path, voice, speaker, language, ref_audio, prompt_text, speed,
        should_stop=should_stop,
    )


def _discover_voices_sync() -> list[str]:
    return list(_DEFAULT_VOICES)


async def list_voices() -> None:
    for voice in await asyncio.to_thread(_discover_voices_sync):
        print(voice)
    print(
        "\n(The engine clones a voice from a reference clip and its transcript: pass "
        "--ref-audio /path/to/sample.wav and the clip's text. Speed 0.5-2.0.)"
    )
    print("Languages: " + ", ".join(LANGUAGES))
