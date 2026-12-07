"""TTS engine selection.

Qwen3-TTS (voice cloning, qwen3_tts_client.py) is the sole engine. The selector is kept as
a thin indirection so the rest of the pipeline stays engine-agnostic, but there is only one
implementation.

The engine module exposes: ``synthesize_to_file``, ``_discover_voices_sync``,
``list_voices``, ``preload`` and ``unavailable_reason``.
"""

from __future__ import annotations

import logging
import os
from typing import Awaitable, Callable

LOG = logging.getLogger("txt_to_voice")

ENGINE = "qwen3-tts"

_warned: set[str] = set()


def resolve_engine(engine: str | None = None) -> str:
    """The engine to use. Any other name (an old TTS_ENGINE or --engine such as
    ``cosyvoice3``) warns once and resolves to Qwen3-TTS rather than failing every request."""
    name = (engine if engine is not None else os.getenv("TTS_ENGINE", "")).strip().lower()
    if name and name != ENGINE and name not in _warned:
        LOG.warning("TTS engine '%s' is not available; using %s. Remove TTS_ENGINE / --engine.", name, ENGINE)
        _warned.add(name)
    return ENGINE


def _module(engine: str | None):
    resolve_engine(engine)
    from . import qwen3_tts_client as mod  # type: ignore
    return mod


def get_synthesizer(engine: str | None = None) -> Callable[..., Awaitable[None]]:
    """Return the engine's async ``synthesize_to_file``."""
    return _module(engine).synthesize_to_file


def discover_voices(engine: str | None = None) -> list[str]:
    return _module(engine)._discover_voices_sync()


async def list_voices(engine: str | None = None) -> None:
    await _module(engine).list_voices()


def preload(engine: str | None = None) -> None:
    """Load the engine's model once (called at FastAPI startup)."""
    _module(engine).preload()


def unavailable_reason(engine: str | None = None) -> str | None:
    """Why this process cannot synthesize at all, or None if it can.

    Non-None means the engine is wedged for the life of the process — a broken CUDA
    context, which only a restart clears. Requests check it before they are admitted so a
    dead engine answers 503 with the cure rather than a 500 per attempt, and /health
    reports it so nobody has to discover it by generating narration.
    """
    return _module(engine).unavailable_reason()
