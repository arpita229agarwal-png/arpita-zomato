"""The one place that talks to Groq (architecture.md §4.6).

`LLMService.rank()` sends the prompt and returns validated
`RankedRecommendations`, or raises:

- `LLMUnavailableError`: no API key, network or timeout failure, rate limit,
  bad key, unknown model or a server error.
- `LLMOutputError`: the model replied, but the reply was unusable: cut off
  (`finish_reason` "length"), not JSON, or not matching the schema. JSON and
  schema failures get one retry first.

Time budget: everything, retries included, must finish within LLM_TIMEOUT_S,
so the caller can fall back promptly (edge case P3-17). For that reason the
service does its own retries instead of the SDK's: connection errors and Groq
5xx are retried up to LLM_MAX_RETRIES times with short backoffs. Rate limits
(429) are not retried. Groq's free tier allows a few thousand tokens per
minute, and the SDK would otherwise wait up to a minute per retry for the
limit to reset; the fallback is the better answer for the user.

Structured output: strict `json_schema` mode is used first (supported by the
gpt-oss models). If Groq rejects it for the configured model, the service
switches to JSON object mode, where the schema is described in the system
prompt, and remembers that for later calls. Either way the reply is validated
with Pydantic before use.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx
from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    BadRequestError,
    Groq,
    InternalServerError,
    NotFoundError,
    RateLimitError,
)
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.llm.schemas import RankedRecommendations, strict_json_schema

log = logging.getLogger(__name__)

MAX_OUTPUT_ATTEMPTS = 2  # first try + one retry for unusable output
RAW_LOG_CHARS = 500  # how much of a bad reply to log for debugging
BACKOFF_S = (0.5, 1.0, 2.0, 4.0, 8.0)  # waits between transport retries
MIN_ATTEMPT_S = 2.0  # don't start an attempt with less time than this left


class LLMError(Exception):
    """Base class: the LLM could not produce usable recommendations."""

    reason = "llm_error"


class LLMUnavailableError(LLMError):
    reason = "llm_unavailable"


class LLMOutputError(LLMError):
    reason = "llm_bad_output"


@dataclass(frozen=True)
class LLMResult:
    output: RankedRecommendations
    model: str
    latency_ms: int
    prompt_tokens: int | None
    completion_tokens: int | None
    attempts: int
    mode: str  # "json_schema" or "json_object"


_OUTPUT_REJECTED = ("does not match", "failed to generate", "json_validate_failed")


def _output_rejected(err: BadRequestError) -> bool:
    """Groq checked the model's output against the schema and it failed."""
    text = str(err).lower()
    return any(marker in text for marker in _OUTPUT_REJECTED)


def _schema_not_supported(err: BadRequestError) -> bool:
    """Groq rejected the response_format itself for this model."""
    text = str(err).lower()
    if _output_rejected(err):
        return False
    return "response_format" in text or "json_schema" in text or "structured output" in text


class LLMService:
    def __init__(self, settings: Settings | None = None, client: Groq | None = None) -> None:
        self._settings = settings or get_settings()
        self._client = client
        self._mode = "json_schema"
        self._sleep = time.sleep  # replaceable in tests

    @property
    def model(self) -> str:
        return self._settings.llm_model

    @property
    def available(self) -> bool:
        """False when no API key is configured (and no client was injected)."""
        return self._client is not None or self._settings.groq_api_key is not None

    def _get_client(self) -> Groq:
        if self._client is None:
            key = self._settings.groq_api_key
            if key is None:
                raise LLMUnavailableError("no Groq API key found (set GROQ_API_KEY in .env)")
            http_client = None
            if self._settings.llm_force_ipv4:
                http_client = httpx.Client(transport=httpx.HTTPTransport(local_address="0.0.0.0"))
            self._client = Groq(
                api_key=key.get_secret_value(),
                max_retries=0,  # retries are done here, within the time budget
                http_client=http_client,
            )
        return self._client

    def _request(self, messages: list[dict[str, str]], timeout: float) -> dict[str, Any]:
        s = self._settings
        kwargs: dict[str, Any] = {
            "model": s.llm_model,
            "messages": messages,
            "temperature": s.llm_temperature,
            "max_tokens": s.llm_max_tokens,
            "timeout": timeout,
        }
        if s.llm_reasoning_effort:
            kwargs["reasoning_effort"] = s.llm_reasoning_effort
        if self._mode == "json_schema":
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "ranked_recommendations", "strict": True, "schema": strict_json_schema()},
            }
        else:
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    def _call(self, client: Groq, messages: list[dict[str, str]], deadline: float) -> Any:
        """One completion, with transport retries inside the time budget."""
        s = self._settings
        retries = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining < MIN_ATTEMPT_S:
                raise LLMUnavailableError(f"time budget of {s.llm_timeout_s:g}s used up")
            try:
                return client.chat.completions.create(**self._request(messages, remaining))
            except (APIConnectionError, InternalServerError) as e:  # includes timeouts, 5xx
                what = f"Groq error {e.status_code}" if isinstance(e, APIStatusError) else e.__class__.__name__
                if retries >= s.llm_max_retries:
                    raise LLMUnavailableError(f"could not reach Groq: {what}") from e
                wait = BACKOFF_S[min(retries, len(BACKOFF_S) - 1)]
                retries += 1
                log.warning("Groq call failed (%s); retry %d/%d in %.1fs", what, retries, s.llm_max_retries, wait)
                self._sleep(min(wait, max(0.0, deadline - time.monotonic())))
            except RateLimitError as e:  # P3-11: say which limit, and when it resets
                headers = e.response.headers
                reset = headers.get("x-ratelimit-reset-tokens") or headers.get("retry-after") or "?"
                log.warning(
                    "Groq rate limit hit (tokens left %s, requests left %s, resets in %s)",
                    headers.get("x-ratelimit-remaining-tokens", "?"),
                    headers.get("x-ratelimit-remaining-requests", "?"),
                    reset,
                )
                raise LLMUnavailableError(f"rate limited by Groq (resets in {reset})") from e
            except AuthenticationError as e:
                raise LLMUnavailableError("Groq rejected the API key") from e
            except NotFoundError as e:
                raise LLMUnavailableError(f"model {s.llm_model!r} not found") from e

    def rank(self, system_prompt: str, user_message: str) -> LLMResult:
        client = self._get_client()
        s = self._settings
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        start = time.monotonic()
        deadline = start + s.llm_timeout_s
        prompt_tokens = completion_tokens = 0
        have_usage = False
        attempts = 0
        last_error: LLMError | None = None

        while attempts < MAX_OUTPUT_ATTEMPTS:
            if attempts and deadline - time.monotonic() < MIN_ATTEMPT_S:
                break  # no time left for a retry
            attempts += 1
            try:
                response = self._call(client, messages, deadline)
            except BadRequestError as e:
                if self._mode == "json_schema" and _schema_not_supported(e):
                    log.warning("Model %s rejected json_schema mode; switching to json_object mode", s.llm_model)
                    self._mode = "json_object"
                    attempts -= 1  # a format switch is not a retry
                    continue
                if _output_rejected(e):
                    last_error = LLMOutputError(f"output failed Groq's schema check: {e}")
                    log.warning("LLM output rejected by Groq (attempt %d): %s", attempts, e)
                    continue
                raise LLMUnavailableError(f"bad request: {e}") from e
            except APIStatusError as e:  # any other 4xx
                raise LLMUnavailableError(f"Groq error {e.status_code}") from e

            if response.usage is not None:
                have_usage = True
                prompt_tokens += response.usage.prompt_tokens or 0
                completion_tokens += response.usage.completion_tokens or 0

            choice = response.choices[0]
            content = choice.message.content or ""
            if choice.finish_reason != "stop":
                # Cut off: retrying with the same limit would fail the same way (P3-14).
                raise LLMOutputError(f"unexpected finish_reason {choice.finish_reason!r}; raise LLM_MAX_TOKENS?")
            try:
                output = RankedRecommendations.model_validate_json(content)
            except ValidationError as e:
                last_error = LLMOutputError(f"reply is not valid JSON for the schema: {e.error_count()} error(s)")
                log.warning(
                    "Invalid LLM output (attempt %d, mode %s): %s | raw: %r",
                    attempts, self._mode, e.errors()[0]["msg"], content[:RAW_LOG_CHARS],
                )
                continue

            latency_ms = int((time.monotonic() - start) * 1000)
            log.info(
                "llm call ok",
                extra={
                    "model": s.llm_model, "mode": self._mode, "attempts": attempts, "llm_latency_ms": latency_ms,
                    "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                },
            )
            return LLMResult(
                output=output,
                model=getattr(response, "model", None) or s.llm_model,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens if have_usage else None,
                completion_tokens=completion_tokens if have_usage else None,
                attempts=attempts,
                mode=self._mode,
            )

        raise last_error or LLMUnavailableError("time budget used up")
