"""OpenAI GPT-5 Nano research client — Chrono-Origin's default provider.

Exposes the same surface the orchestrator uses (a drop-in for the DeepSeek
research client):
  - ``grounded_search(prompt)`` -> GroundedAnswer(text, citations, queries)
  - ``reason_json(prompt, *, use_reasoning_model)`` -> dict

Unlike DeepSeek, GPT-5 Nano searches the web itself: ``grounded_search`` runs a
Responses API call with the native ``web_search`` tool, so the model picks the
queries, runs them on OpenAI's infrastructure, and returns an answer with URL
citations — no external search step. ``reason_json`` is a plain
Responses call in JSON-object mode.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from openai import APIConnectionError, OpenAI
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from . import usage
from .json_repair import parse_json_loose
from .research import GroundedAnswer
from .retries import worth_retrying

logger = logging.getLogger(__name__)

_JSON_SYSTEM = (
    "You are a precise research assistant. Respond with ONLY a single valid JSON "
    "object that satisfies the structure described in the user's message. Do not "
    "wrap it in markdown code fences and do not add any prose before or after the "
    "JSON."
)


def _parse_json(raw: str) -> Dict[str, Any]:
    """Parse a JSON answer with the shared salvage; {} for an empty one.

    An answer with nothing parseable in it raises ValueError, which reason_json's retry
    treats as worth another attempt.
    """
    if not (raw or "").strip():
        return {}
    return parse_json_loose(raw)


def _worth_retrying(exc: BaseException) -> bool:
    """A timeout, a dropped connection, a 408/429/5xx — or an answer that did not parse,
    which the model may well get right the second time. Never a 4xx refusal: a bad key
    or an empty account answers the same way three times over."""
    return worth_retrying(exc, (APIConnectionError, ValueError))


# reraise: when the attempts run out, the caller gets the provider's own error rather than
# tenacity's RetryError wrapped around it.
_RETRY = dict(
    stop=stop_after_attempt(3),
    wait=wait_exponential(min=1, max=8),
    retry=retry_if_exception(_worth_retrying),
    reraise=True,
)


def _env(name: str, default: str = "") -> str:
    """Read an env var, stripping any inline ``# comment`` and whitespace.

    Guards against a ``.env.example`` line like ``OPENAI_REASON_EFFORT=low  # note``
    being copied verbatim so the value becomes ``low`` (not ``low  # note``). Not
    used for secrets, which are read directly.
    """
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.split("#", 1)[0].strip() or default


# The smallest reasoning budget that still leaves room for an answer.
#
# This is a real failure that shipped: OPENAI_REASON_MAX_TOKENS was set to 8000 in an
# environment file, reasoning consumed the whole allowance on a non-trivial prompt, and
# the synthesis came back as empty JSON — a trace with no origin and no timeline that
# the user had already paid for. The docstring below has warned about that exact value
# for as long as the setting has existed, which was not enough: a comment cannot stop a
# deploy. So the floor is enforced here, and a too-small value is raised with a loud
# line in the log rather than silently honoured.
#
# It is a CAP, not a fixed cost — raising it bills nothing extra unless the tokens are
# actually generated, so there is no reason to run near the cliff.
MIN_REASON_OUTPUT_TOKENS = 16000


def _reason_budget() -> int:
    raw = _env("OPENAI_REASON_MAX_TOKENS", "24000")
    try:
        value = int(raw)
    except (TypeError, ValueError):
        logger.warning("OPENAI_REASON_MAX_TOKENS=%r is not a number; using 24000", raw)
        return 24000
    if value < MIN_REASON_OUTPUT_TOKENS:
        logger.warning(
            "OPENAI_REASON_MAX_TOKENS=%d is below the %d floor: reasoning can consume the "
            "whole budget and return empty JSON. Raising it to the floor for this run.",
            value,
            MIN_REASON_OUTPUT_TOKENS,
        )
        return MIN_REASON_OUTPUT_TOKENS
    return value


@dataclass
class OpenAIResearchConfig:
    api_key: str = ""
    base_url: str = ""  # blank = api.openai.com
    # No literals: from_env() resolves both through shared.ai.models, which raises
    # if nothing is configured rather than falling back to a name that may be retired.
    search_model: str = ""
    reasoning_model: str = ""
    # Reasoning effort: none | low | medium | high on GPT-6 (none still searches);
    # minimal | low | medium | high on GPT-5.
    reason_effort: str = "medium"
    light_effort: str = "low"
    search_effort: str = "low"
    # GPT-5 Nano is a reasoning model: reasoning tokens count against
    # max_output_tokens. Too small a budget (e.g. 8000) gets fully consumed by
    # reasoning on non-trivial prompts, leaving EMPTY output ({} JSON) — which
    # collapsed Chrono-Origin syntheses to "unknown". Keep this generous; it is a
    # CAP, not a fixed cost (you only pay for tokens actually generated).
    reason_max_output_tokens: int = 24000
    search_max_output_tokens: int = 4000
    # The hosted web-search tool type; override to "web_search_preview" on older tiers.
    web_search_tool: str = "web_search"
    # Per attempt, and its own variable. It used to read CHRONO_REQUEST_TIMEOUT_S, the
    # handler's whole budget, so raising that budget made each attempt longer by the
    # same amount and the budget could never get ahead of the client's worst case.
    timeout_s: int = 120

    @classmethod
    def from_env(cls) -> "OpenAIResearchConfig":
        from .models import resolve_model
        model = resolve_model("CHRONO_MODEL", provider="openai")
        return cls(
            api_key=(os.getenv("OPENAI_API_KEY") or "").strip(),
            base_url=_env("OPENAI_BASE_URL", ""),
            search_model=_env("OPENAI_SEARCH_MODEL", model),
            reasoning_model=_env("OPENAI_REASONING_MODEL", model),
            reason_effort=_env("OPENAI_REASON_EFFORT", "medium"),
            light_effort=_env("OPENAI_LIGHT_EFFORT", "low"),
            search_effort=_env("OPENAI_SEARCH_EFFORT", "low"),
            reason_max_output_tokens=_reason_budget(),
            search_max_output_tokens=int(_env("OPENAI_SEARCH_MAX_TOKENS", "4000")),
            web_search_tool=_env("OPENAI_WEB_SEARCH_TOOL", "web_search"),
            timeout_s=int(_env("OPENAI_TIMEOUT_S", "120")),
        )


class OpenAIResearchClient:
    def __init__(self, config: Optional[OpenAIResearchConfig] = None) -> None:
        self._cfg = config or OpenAIResearchConfig.from_env()
        if not self._cfg.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        # max_retries=0: the tenacity decorators below are the retry policy. The SDK's own
        # default of two retries would run inside each of their attempts, nine calls where
        # three were meant, and put the worst case far past the handler's budget.
        kwargs: Dict[str, Any] = {
            "api_key": self._cfg.api_key,
            "timeout": self._cfg.timeout_s,
            "max_retries": 0,
        }
        if self._cfg.base_url:
            kwargs["base_url"] = self._cfg.base_url
        self._client = OpenAI(**kwargs)

    # ------------------------------------------------------------------ search
    @retry(**_RETRY)
    def grounded_search(self, prompt: str, *, temperature: float = 0.1) -> GroundedAnswer:
        """Responses API call with the native web_search tool (grounded + cited).

        ``temperature`` is accepted for interface parity but not sent — GPT-5
        reasoning models reject sampling params.
        """
        resp = self._client.responses.create(
            model=self._cfg.search_model,
            input=prompt,
            tools=[{"type": self._cfg.web_search_tool}],
            reasoning={"effort": self._cfg.search_effort},
            max_output_tokens=self._cfg.search_max_output_tokens,
        )
        usage.record_response(resp)

        citations: List[Dict[str, str]] = []
        queries: List[str] = []
        seen: set[str] = set()
        for item in getattr(resp, "output", None) or []:
            itype = getattr(item, "type", None)
            if itype == "web_search_call":
                action = getattr(item, "action", None)
                query = action.get("query") if isinstance(action, dict) else getattr(action, "query", None)
                if query:
                    queries.append(query)
            elif itype == "message":
                for part in getattr(item, "content", None) or []:
                    for ann in getattr(part, "annotations", None) or []:
                        if getattr(ann, "type", None) == "url_citation":
                            url = getattr(ann, "url", "") or ""
                            if url and url not in seen:
                                seen.add(url)
                                citations.append({"url": url, "title": getattr(ann, "title", "") or url})

        text = (getattr(resp, "output_text", "") or "").strip()
        # "incomplete" is the Responses API's answer stopped at max_output_tokens, which
        # Chrono asks once more for the rest of.
        truncated = getattr(resp, "status", None) == "incomplete"
        return GroundedAnswer(text=text, citations=citations, queries=queries, truncated=truncated)

    # --------------------------------------------------------------- reasoning
    @retry(**_RETRY)
    def reason_json(
        self,
        prompt: str,
        *,
        temperature: float = 0.2,
        use_reasoning_model: bool = True,
    ) -> Dict[str, Any]:
        """Responses call in JSON-object mode.

        ``temperature`` is accepted for interface parity; the JSON
        shape is steered via the system prompt. ``use_reasoning_model`` toggles
        reasoning effort (heavier for the main reasoning passes, lighter for the
        cheap auxiliary ones).
        """
        effort = self._cfg.reason_effort if use_reasoning_model else self._cfg.light_effort
        resp = self._client.responses.create(
            model=self._cfg.reasoning_model,
            input=[
                {"role": "system", "content": _JSON_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            reasoning={"effort": effort},
            text={"format": {"type": "json_object"}},
            max_output_tokens=self._cfg.reason_max_output_tokens,
        )
        usage.record_response(resp)
        raw = getattr(resp, "output_text", "") or ""
        return _parse_json(raw or "{}")
