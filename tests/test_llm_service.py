"""LLM service with a fake Groq client (edge cases P3-10 to P3-17)."""

import json
from types import SimpleNamespace

import groq
import httpx
import pytest

from app.config import Settings
from app.llm.llm_service import LLMOutputError, LLMService, LLMUnavailableError

GOOD = json.dumps(
    {"recommendations": [{"id": "r_1", "rank": 1, "explanation": "Great.", "match_highlights": ["Italian"]}],
     "summary": "One pick."}
)
REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def reply(content=GOOD, finish_reason="stop", prompt_tokens=100, completion_tokens=50):
    return SimpleNamespace(
        model="openai/gpt-oss-120b",
        choices=[SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


def status_error(cls, code, message="error", headers=None):
    return cls(message, response=httpx.Response(code, request=REQUEST, headers=headers), body=None)


class FakeClient:
    """Returns (or raises) the queued outcomes in order and records each call."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def service(*outcomes, **settings):
    client = FakeClient(*outcomes)
    svc = LLMService(Settings(_env_file=None, **settings), client=client)
    svc._sleep = lambda seconds: None  # no real waiting in tests
    return svc, client


def test_success_and_request_shape():
    svc, client = service(reply(), llm_model="m-1", llm_temperature=0.3, llm_max_tokens=1234)
    result = svc.rank("SYSTEM", "USER")
    assert result.output.recommendations[0].id == "r_1"
    assert (result.prompt_tokens, result.completion_tokens, result.attempts) == (100, 50, 1)
    call = client.calls[0]
    assert call["model"] == "m-1" and call["temperature"] == 0.3 and call["max_tokens"] == 1234
    assert call["messages"] == [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "USER"}]
    fmt = call["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    assert fmt["json_schema"]["schema"]["additionalProperties"] is False
    assert call["reasoning_effort"] == "low"
    assert 0 < call["timeout"] <= 30


def test_reasoning_effort_can_be_turned_off():
    svc, client = service(reply(), llm_reasoning_effort="")
    svc.rank("s", "u")
    assert "reasoning_effort" not in client.calls[0]


def test_invalid_json_retried_once_then_succeeds():  # P3-13
    svc, client = service(reply("not json"), reply())
    result = svc.rank("s", "u")
    assert result.attempts == 2 and len(client.calls) == 2
    assert result.prompt_tokens == 200  # usage summed over attempts


def test_schema_mismatch_twice_raises_output_error():  # P3-15
    bad = json.dumps({"recommendations": [{"rank": 1}], "summary": "x"})  # missing id
    svc, client = service(reply(bad), reply(bad))
    with pytest.raises(LLMOutputError):
        svc.rank("s", "u")
    assert len(client.calls) == 2


def test_cut_off_output_not_retried():  # P3-14
    svc, client = service(reply('{"recommendations": [', finish_reason="length"))
    with pytest.raises(LLMOutputError, match="finish_reason"):
        svc.rank("s", "u")
    assert len(client.calls) == 1


def test_groq_schema_validation_400_is_retried():
    err = status_error(groq.BadRequestError, 400, "Generated JSON does not match the expected schema.")
    svc, client = service(err, reply())
    assert svc.rank("s", "u").attempts == 2


def test_unsupported_json_schema_switches_to_json_object():  # P3-16b
    err = status_error(groq.BadRequestError, 400, "response_format `json_schema` is not supported with this model")
    svc, client = service(err, reply(), reply())
    result = svc.rank("s", "u")
    assert result.mode == "json_object" and result.attempts == 1
    assert client.calls[1]["response_format"] == {"type": "json_object"}
    svc.rank("s", "u")  # remembered for later calls
    assert client.calls[2]["response_format"] == {"type": "json_object"}


TRANSIENT = [
    groq.APIConnectionError(request=REQUEST),  # P3-10
    groq.APITimeoutError(request=REQUEST),  # P3-17
    status_error(groq.InternalServerError, 503),  # P3-12
]


@pytest.mark.parametrize("error", TRANSIENT)
def test_transient_errors_retried_then_unavailable(error):
    svc, client = service(error, error, error, llm_max_retries=2)
    with pytest.raises(LLMUnavailableError, match="could not reach Groq"):
        svc.rank("s", "u")
    assert len(client.calls) == 3  # first try + 2 retries


def test_transient_error_then_success():
    svc, client = service(groq.APIConnectionError(request=REQUEST), reply())
    assert svc.rank("s", "u").attempts == 1
    assert len(client.calls) == 2


@pytest.mark.parametrize(
    "error",
    [
        status_error(groq.RateLimitError, 429, headers={"x-ratelimit-reset-tokens": "45s"}),  # P3-11
        status_error(groq.AuthenticationError, 401),  # P0-02
        status_error(groq.NotFoundError, 404),  # P3-16
        status_error(groq.BadRequestError, 400, "context length exceeded"),
    ],
)
def test_non_transient_errors_not_retried(error):
    svc, client = service(error)
    with pytest.raises(LLMUnavailableError):
        svc.rank("s", "u")
    assert len(client.calls) == 1


def test_rate_limit_reports_reset_time(caplog):
    error = status_error(groq.RateLimitError, 429, headers={"x-ratelimit-reset-tokens": "45s"})
    svc, _ = service(error)
    with pytest.raises(LLMUnavailableError, match="resets in 45s"):
        svc.rank("s", "u")
    assert "rate limit" in caplog.text


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_time_budget_stops_retries(monkeypatch):  # P3-17
    clock = FakeClock()
    monkeypatch.setattr("app.llm.llm_service.time", clock)
    svc, client = service(*([groq.APITimeoutError(request=REQUEST)] * 5), llm_timeout_s=10, llm_max_retries=5)

    def slow_sleep(seconds):
        clock.now += 6  # each failed attempt + backoff burns 6 s of a 10 s budget

    svc._sleep = slow_sleep
    with pytest.raises(LLMUnavailableError, match="time budget"):
        svc.rank("s", "u")
    assert len(client.calls) == 2  # third attempt would start with < 2 s left


def test_no_output_retry_when_out_of_time(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr("app.llm.llm_service.time", clock)
    svc, client = service(reply("not json"), reply(), llm_timeout_s=10)
    original = client._create

    def slow_create(**kwargs):
        clock.now += 9  # the first answer takes 9 s of a 10 s budget
        return original(**kwargs)

    client.chat.completions.create = slow_create
    with pytest.raises(LLMOutputError):
        svc.rank("s", "u")
    assert len(client.calls) == 1


def test_no_api_key_is_unavailable(monkeypatch):  # P0-01
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    svc = LLMService(Settings(_env_file=None))
    assert not svc.available
    with pytest.raises(LLMUnavailableError, match="no Groq API key"):
        svc.rank("s", "u")


def test_lenient_parsing_of_nearly_right_output():
    content = json.dumps({"recommendations": [{"id": "r_1", "rank": "1", "extra": "ignored"}]})
    svc, _ = service(reply(content))
    item = svc.rank("s", "u").output.recommendations[0]
    assert (item.id, item.rank, item.explanation, item.match_highlights) == ("r_1", 1, "", [])
