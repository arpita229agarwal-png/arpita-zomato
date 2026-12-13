"""Phase 5 hardening: logging, cache, limits, CORS, robustness (edge cases P5-30 to P5-35)."""

import io
import json
import logging

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings
from app.data.repository import RestaurantRepository
from app.llm.llm_service import LLMResult, LLMUnavailableError
from app.llm.schemas import RankedItem, RankedRecommendations
from app.logging_config import JsonFormatter, TextFormatter, mask_secrets, request_id_var, setup_logging
from app.main import create_app
from app.models.request import Preferences
from app.services.cache import TTLCache
from app.services.recommendation_service import RecommendationService
from tests.helpers import frame, restaurant as r

DF = frame(
    r("Alpha", cuisines=("Italian", "Thai"), rating=4.6, votes=900, cost=1200),
    r("Bravo", cuisines=("Italian", "Chinese"), rating=4.4, votes=500, cost=800),
    r("Charlie", cuisines=("Thai", "Chinese"), rating=4.2, votes=300, cost=600),
)
ID = dict(zip(DF["name"], DF["id"]))
SECRET = "gsk_" + "A1b2C3d4" * 6


class FakeLLM:
    model = "fake-model"
    available = True

    def __init__(self, outcome=None):
        self.outcome = outcome
        self.calls = 0

    def rank(self, system_prompt, user_message):
        self.calls += 1
        logging.getLogger("app.llm.fake").info("fake llm called")
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        output = self.outcome or RankedRecommendations(
            recommendations=[RankedItem(id=ID["Alpha"], rank=1, explanation="Good.")], summary="Fine."
        )
        return LLMResult(output=output, model="fake-model", latency_ms=1, prompt_tokens=100,
                         completion_tokens=20, attempts=1, mode="json_schema")


def service(llm=None, metadata=None, **overrides):
    s = Settings(_env_file=None, groq_api_key=SECRET, **overrides)
    return RecommendationService(RestaurantRepository(DF, metadata or {"built_at": "b1"}), llm=llm or FakeLLM(), settings=s), s


def prefs(**kw):
    return Preferences(**{"location": "Indiranagar", "top_n": 1, **kw})


# --- Structured logging -----------------------------------------------------------


@pytest.fixture
def log_stream():
    stream = io.StringIO()
    setup_logging("INFO", "json")
    handler = next(h for h in logging.getLogger("app").handlers if h.get_name() == "app-structured")
    handler.setStream(stream)
    yield stream
    logging.getLogger("app").propagate = True


def _records(stream):
    return [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]


def test_json_log_has_extra_fields_and_request_id():
    record = logging.LogRecord("app.x", logging.INFO, "f", 1, "hello %s", ("world",), None)
    record.llm_used = True
    token = request_id_var.set("rid-1")
    try:
        entry = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)
    assert entry["msg"] == "hello world" and entry["llm_used"] is True and entry["request_id"] == "rid-1"
    assert "ts" in entry and entry["level"] == "INFO"


def test_text_format_is_readable():
    record = logging.LogRecord("app.x", logging.INFO, "f", 1, "done", (), None)
    record.status = 200
    assert TextFormatter().format(record).endswith("app.x: done | status=200")


def test_secrets_are_masked_in_logs():  # P5-30
    assert mask_secrets(f"key={SECRET}") == "key=gsk_***"
    record = logging.LogRecord("app.x", logging.ERROR, "f", 1, "bad key %s", (SECRET,), None)
    assert SECRET not in JsonFormatter().format(record)


def test_request_logs_are_structured_and_safe(log_stream):  # P5-30, P5-31, P5-34, P5-35
    svc, s = service()
    client = TestClient(create_app(s, repository=RestaurantRepository(DF), service=svc))
    extras = "my phone is 98450 12345, nut allergy"
    resp = client.post("/recommendations", json={"location": "Indiranagar", "extras": extras, "top_n": 1},
                       headers={"X-Request-ID": "trace-42"})
    assert resp.status_code == 200
    out = log_stream.getvalue()
    assert SECRET not in out
    assert "98450" not in out and "allergy" not in out  # free text never logged
    records = _records(log_stream)
    rec = next(x for x in records if x["msg"] == "recommendation")
    assert rec["request_id"] == "trace-42"
    assert rec["extras_chars"] == len(extras)
    for key in ("llm_used", "fallback_reason", "prompt_tokens", "completion_tokens", "latency_ms",
                "relaxations", "dropped_ids", "candidates", "cached"):
        assert key in rec
    # The request ID reaches logs written deep in the service, in the worker thread.
    fake = next(x for x in records if x["msg"] == "fake llm called")
    assert fake["request_id"] == "trace-42"
    access = next(x for x in records if x["msg"] == "request")
    assert access["status"] == 200 and access["path"] == "/recommendations"


def test_settings_repr_hides_key():
    assert SECRET not in repr(Settings(_env_file=None, groq_api_key=SECRET))


def test_health_reports_fallback_rate():  # P5-34
    svc, s = service(llm=FakeLLM(LLMUnavailableError("rate limited")))
    client = TestClient(create_app(s, repository=RestaurantRepository(DF), service=svc))
    client.post("/recommendations", json={"location": "Indiranagar", "top_n": 1})
    client.post("/recommendations", json={"location": "Indiranagar", "top_n": 2})
    stats = client.get("/health").json()["stats"]
    assert stats["requests"] == 2 and stats["fallbacks"] == 2 and stats["fallback_rate"] == 1.0
    assert stats["fallback_reasons"] == {"llm_unavailable": 2}


# --- Response cache ------------------------------------------------------------------


def test_identical_request_is_served_from_cache():
    llm = FakeLLM()
    svc, _ = service(llm)
    first = svc.recommend(prefs())
    second = svc.recommend(prefs())
    assert llm.calls == 1
    assert not first.meta.cached and second.meta.cached
    assert second.recommendations == first.recommendations


def test_equivalent_requests_share_a_cache_entry():  # P5-33
    llm = FakeLLM()
    svc, _ = service(llm)
    svc.recommend(prefs(cuisines=["Chinese", "Thai"], extras="Quiet  place"))
    again = svc.recommend(prefs(location="indiranagar", cuisines=["thai", "CHINESE"], extras="quiet place"))
    assert llm.calls == 1 and again.meta.cached


def test_cached_response_keeps_this_requests_notes():
    llm = FakeLLM()
    svc, _ = service(llm)
    svc.recommend(prefs())
    typo = svc.recommend(prefs(location="Indranagar"))
    assert typo.meta.cached
    assert any("you typed" in n for n in typo.notes)


def test_different_requests_miss_the_cache():
    llm = FakeLLM()
    svc, _ = service(llm)
    svc.recommend(prefs())
    svc.recommend(prefs(top_n=2))
    svc.recommend(prefs(extras="rooftop"))
    assert llm.calls == 3


def test_fallback_is_not_cached():
    llm = FakeLLM(LLMUnavailableError("down"))
    svc, _ = service(llm)
    svc.recommend(prefs())
    llm.outcome = None
    recovered = svc.recommend(prefs())
    assert llm.calls == 2 and recovered.meta.llm_used and not recovered.meta.cached


def test_cache_key_includes_dataset_build():  # P5-32
    svc1, _ = service(metadata={"built_at": "b1"})
    svc2, _ = service(metadata={"built_at": "b2"})
    assert svc1._cache_key(svc1.resolve(prefs())) != svc2._cache_key(svc2.resolve(prefs()))


def test_cache_can_be_disabled():
    llm = FakeLLM()
    svc, _ = service(llm, cache_size=0)
    svc.recommend(prefs())
    svc.recommend(prefs())
    assert llm.calls == 2


def test_ttl_cache_expiry_and_lru():
    now = [0.0]
    cache = TTLCache(max_size=2, ttl_s=10, clock=lambda: now[0])
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1  # "a" is now most recent
    cache.put("c", 3)  # evicts "b"
    assert cache.get("b") is None and cache.get("c") == 3
    now[0] = 11
    assert cache.get("a") is None and len(cache) == 1


def test_cached_response_is_a_copy():
    svc, _ = service()
    first = svc.recommend(prefs())
    first.recommendations[0].name = "Changed by caller"
    assert svc.recommend(prefs()).recommendations[0].name == "Alpha"


# --- Robustness and limits ------------------------------------------------------------


def test_unexpected_llm_exception_falls_back():
    svc, _ = service(FakeLLM(KeyError("sdk changed")))
    resp = svc.recommend(prefs())
    assert not resp.meta.llm_used and resp.meta.fallback_reason == "llm_error"
    assert len(resp.recommendations) == 1


def test_dropped_ids_are_counted():
    output = RankedRecommendations(recommendations=[
        RankedItem(id="r_made_up", rank=1, explanation="x"),
        RankedItem(id=ID["Alpha"], rank=2, explanation="a"),
        RankedItem(id=ID["Alpha"], rank=3, explanation="a again"),
    ])
    svc, _ = service(FakeLLM(output))
    assert svc.recommend(prefs(top_n=2)).meta.dropped_ids == 2


def test_relaxations_reported_in_meta():
    svc, _ = service(FakeLLM(LLMUnavailableError("x")))
    resp = svc.recommend(prefs(cuisines=["Thai"], min_rating=4.5, top_n=3))
    assert "rating" in resp.meta.relaxations


@pytest.mark.parametrize(
    "bad",
    [
        {"location": "x" * 101},
        {"cuisines": [f"c{i}" for i in range(11)]},
        {"extras": "x" * 301},
        {"top_n": 11},
        {"min_rating": float("nan")},
        {"min_rating": -1},
    ],
)
def test_input_limits(bad):
    with pytest.raises(ValidationError):
        Preferences(**{"location": "Indiranagar", **bad})


def test_wildcard_cors_is_refused():
    with pytest.raises(ValidationError, match="CORS_ORIGINS"):
        Settings(_env_file=None, cors_origins="*")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, cors_origins="http://localhost:8501, *")
    assert Settings(_env_file=None, cors_origins="https://a.example/, https://b.example").cors_origin_list == [
        "https://a.example", "https://b.example"]
