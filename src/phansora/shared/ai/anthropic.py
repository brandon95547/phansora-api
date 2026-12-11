"""The one Anthropic (Claude) client every product calls through.

    complete_text  one reply as text, streamed
    complete_json  the same reply, parsed with shared.ai.json_repair.parse_json_loose

Every call streams: a long answer (a whole HTML document, a sixty-scene plan) then keeps
the connection busy instead of sitting silent past an HTTP timeout.

Env vars (via .env):
    ANTHROPIC_API_KEY       the key (REQUIRED for any product that calls this)
    ANTHROPIC_MODEL         the model every product on Anthropic uses unless it overrides
                            with its own <PRODUCT>_MODEL (see shared/ai/models.py)
    ANTHROPIC_TIMEOUT_S     seconds per read of the stream (default 600)
    ANTHROPIC_MAX_RETRIES   attempts after the first, for what may answer differently next
                            time: a timeout, a dropped connection, a 429 or a 5xx (default 2)

The SDK is imported inside the call, never at module scope: main.py mounts a product only
if it imports cleanly, so a missing `anthropic` package must fail the call that needs it,
not the whole product.
"""
from __future__ import annotations

import os
from typing import Any, Optional

from .json_repair import parse_json_loose
from .models import resolve_model
from .retries import ProviderError, refusal_message

KEY_VAR = "ANTHROPIC_API_KEY"

_DEFAULT_TIMEOUT_S = 600.0
_DEFAULT_MAX_RETRIES = 2


class ModelDeclined(ProviderError):
    """The model answered with ``stop_reason == "refusal"``: it declined this request.

    Not an account problem (no status) and not worth the same request again."""


class ReplyCutOff(ProviderError):
    """The reply ran out of ``max_tokens`` before it was finished."""


def api_key() -> str:
    return (os.getenv(KEY_VAR) or "").strip()


def key_configured() -> bool:
    """Is a key set? What a product's /health and its 503 for a missing key ask."""
    return bool(api_key())


def _env_number(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").split("#", 1)[0].strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _client(timeout_s: Optional[float], max_retries: Optional[int]) -> Any:
    import anthropic  # lazy: see the module note

    return anthropic.Anthropic(
        api_key=api_key() or None,
        timeout=timeout_s if timeout_s is not None else _env_number("ANTHROPIC_TIMEOUT_S", _DEFAULT_TIMEOUT_S),
        max_retries=(
            max_retries if max_retries is not None
            else max(0, int(_env_number("ANTHROPIC_MAX_RETRIES", _DEFAULT_MAX_RETRIES)))
        ),
    )


def _provider_error(exc: BaseException, model_var: Optional[str]) -> ProviderError:
    """An SDK error as a ProviderError carrying its status, in the house's words.

    The SDK has already retried what was worth retrying (a timeout, a dropped connection,
    429, 5xx) up to max_retries, so whatever reaches here is final. The message never
    carries the provider's body: callers log it, and fail() keeps it out of responses."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        message = refusal_message(
            status, provider="Anthropic", key_var=KEY_VAR,
            model_vars=" / ".join(v for v in (model_var, "ANTHROPIC_MODEL") if v),
        ) or f"Anthropic HTTP {status}."
        return ProviderError(message, status=status)
    return ProviderError(f"Anthropic call failed: {type(exc).__name__}")


def complete_text(
    system: str,
    user: str,
    *,
    model_var: Optional[str],
    max_tokens: int,
    effort: Optional[str] = None,
    thinking: Optional[dict] = None,
    timeout_s: Optional[float] = None,
    max_retries: Optional[int] = None,
) -> str:
    """One reply's text. The model is ``model_var`` if set, else ANTHROPIC_MODEL.

    ``effort`` goes in ``output_config``; ``thinking`` is sent as given (omitted, the
    model's own default applies). Raises MissingModelConfig before any call when no model
    is configured, ModelDeclined for a refusal, ReplyCutOff when ``max_tokens`` ran out,
    and ProviderError (with ``status``) for every other failure.
    """
    import anthropic  # lazy: see the module note

    model = resolve_model(model_var, provider="anthropic")
    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": user}],
    }
    if effort:
        kwargs["output_config"] = {"effort": effort}
    if thinking is not None:
        kwargs["thinking"] = thinking
    try:
        with _client(timeout_s, max_retries).messages.stream(**kwargs) as stream:
            response = stream.get_final_message()
    except anthropic.APIError as exc:
        raise _provider_error(exc, model_var) from exc
    if response.stop_reason == "refusal":
        raise ModelDeclined("The model declined this request.")
    if response.stop_reason == "max_tokens":
        raise ReplyCutOff(f"The reply was cut off at max_tokens={max_tokens}.")
    return "".join(block.text for block in response.content if block.type == "text").strip()


def complete_json(system: str, user: str, **kwargs: Any) -> Any:
    """complete_text(), parsed as JSON. Raises ValueError when there is no JSON to read;
    the prompt must ask for JSON only. Takes complete_text()'s other arguments."""
    return parse_json_loose(complete_text(system, user, **kwargs))
