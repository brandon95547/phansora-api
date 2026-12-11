"""The shared Anthropic client: what it sends, and what each failure becomes.

The SDK's client is replaced with a stub, so nothing reaches the network.
"""
from __future__ import annotations

from types import SimpleNamespace

import anthropic as sdk
import httpx
import pytest

from phansora.products.narrava_studio.services import animation
from phansora.shared.ai import anthropic as client
from phansora.shared.ai.models import MissingModelConfig
from phansora.shared.ai.retries import ProviderError


def _message(text: str, stop: str = "end_turn"):
    return SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=text)])


@pytest.fixture
def sdk_stub(monkeypatch):
    """Each call answers with the next item: a message, or an exception to raise."""
    sent: list[dict] = []
    made: list[dict] = []
    answers: list = []

    class Stream:
        def __init__(self, answer):
            self.answer = answer

        def __enter__(self):
            if isinstance(self.answer, BaseException):
                raise self.answer
            return self

        def __exit__(self, *exc):
            return False

        def get_final_message(self):
            return self.answer

    class Client:
        def __init__(self, **kwargs):
            made.append(kwargs)
            self.messages = SimpleNamespace(stream=self.stream)

        def stream(self, **kwargs):
            sent.append(kwargs)
            return Stream(answers.pop(0))

    monkeypatch.setattr(sdk, "Anthropic", Client)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("ANTHROPIC_MODEL", "provider-wide")
    monkeypatch.delenv("ANTHROPIC_TIMEOUT_S", raising=False)
    monkeypatch.delenv("ANTHROPIC_MAX_RETRIES", raising=False)
    return sent, made, answers


def _status_error(cls, status: int):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("provider body", response=httpx.Response(status, request=request), body=None)


def test_it_sends_the_products_model_effort_and_a_bounded_client(sdk_stub, monkeypatch):
    sent, made, answers = sdk_stub
    monkeypatch.setenv("SOME_PRODUCT_MODEL", "own-model")
    answers.append(_message(' {"a": 1} '))
    assert client.complete_json("sys", "user", model_var="SOME_PRODUCT_MODEL", max_tokens=100, effort="low") == {"a": 1}
    (request,) = sent
    assert request["model"] == "own-model" and request["output_config"] == {"effort": "low"}
    assert request["system"] == "sys" and "thinking" not in request
    assert made[0]["timeout"] == 600.0 and made[0]["max_retries"] == 2


def test_the_provider_wide_model_is_the_fallback_and_none_is_an_error(sdk_stub, monkeypatch):
    sent, _made, answers = sdk_stub
    monkeypatch.delenv("SOME_PRODUCT_MODEL", raising=False)
    answers.append(_message("hi"))
    assert client.complete_text("s", "u", model_var="SOME_PRODUCT_MODEL", max_tokens=10) == "hi"
    assert sent[0]["model"] == "provider-wide"
    monkeypatch.delenv("ANTHROPIC_MODEL")
    with pytest.raises(MissingModelConfig, match="ANTHROPIC_MODEL"):
        client.complete_text("s", "u", model_var="SOME_PRODUCT_MODEL", max_tokens=10)


def test_a_refusal_and_a_cut_off_are_typed(sdk_stub):
    _sent, _made, answers = sdk_stub
    answers.extend([_message("", "refusal"), _message("{", "max_tokens")])
    with pytest.raises(client.ModelDeclined):
        client.complete_text("s", "u", model_var=None, max_tokens=10)
    with pytest.raises(client.ReplyCutOff):
        client.complete_text("s", "u", model_var=None, max_tokens=10)


@pytest.mark.parametrize("cls,status,says", [
    (sdk.AuthenticationError, 401, "ANTHROPIC_API_KEY"),
    (sdk.PermissionDeniedError, 403, "NARRAVA_GEOMETRY_MODEL / ANTHROPIC_MODEL"),
    (sdk.RateLimitError, 429, "rate limit"),
    (sdk.InternalServerError, 500, "HTTP 500"),
])
def test_http_errors_carry_their_status_and_never_the_body(sdk_stub, cls, status, says):
    _sent, _made, answers = sdk_stub
    answers.append(_status_error(cls, status))
    with pytest.raises(ProviderError) as err:
        client.complete_text("s", "u", model_var="NARRAVA_GEOMETRY_MODEL", max_tokens=10)
    assert err.value.status == status and says in str(err.value)
    assert "provider body" not in str(err.value)


def test_a_dropped_connection_is_a_provider_error_without_status(sdk_stub):
    _sent, _made, answers = sdk_stub
    answers.append(sdk.APIConnectionError(request=httpx.Request("POST", "https://x")))
    with pytest.raises(ProviderError) as err:
        client.complete_text("s", "u", model_var=None, max_tokens=10)
    assert err.value.status is None


def test_bad_json_is_a_value_error(sdk_stub):
    _sent, _made, answers = sdk_stub
    answers.append(_message("no json here"))
    with pytest.raises(ValueError):
        client.complete_json("s", "u", model_var=None, max_tokens=10)


# ── Narrava's animation, on the Anthropic branch ─────────────────────────────
_DOC = '<!doctype html><canvas id="stage"></canvas><script>window.renderFrame = t => {};</script>'


def test_the_animation_keeps_thinking_off_at_medium_effort(sdk_stub, monkeypatch):
    sent, _made, answers = sdk_stub
    monkeypatch.setenv("NARRAVA_ANIMATION_PROVIDER", "anthropic")
    monkeypatch.setenv("NARRAVA_ANIMATION_MODEL", "anim-model")
    answers.append(_message(_DOC))
    assert "renderFrame" in animation.generate_animation_html("a ball", duration_sec=3, width=640, height=360)
    (request,) = sent
    assert request["model"] == "anim-model" and request["max_tokens"] == 24000
    assert request["thinking"] == {"type": "disabled"} and request["output_config"] == {"effort": "medium"}
    assert animation.model_name() == "anim-model" and animation.required_key_name() == "ANTHROPIC_API_KEY"


def test_the_animation_says_a_refusal_and_a_cut_off_as_before(sdk_stub, monkeypatch):
    _sent, _made, answers = sdk_stub
    monkeypatch.setenv("NARRAVA_ANIMATION_PROVIDER", "anthropic")
    answers.extend([_message("", "refusal"), _message("<html", "max_tokens")])
    with pytest.raises(ValueError, match="declined"):
        animation.generate_animation_html("a ball", duration_sec=3, width=640, height=360)
    with pytest.raises(ValueError, match="cut off"):
        animation.generate_animation_html("a ball", duration_sec=3, width=640, height=360)
