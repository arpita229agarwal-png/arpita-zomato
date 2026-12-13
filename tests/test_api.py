"""API endpoints with FastAPI's TestClient; the LLM is faked (edge cases P4-01 to P4-12)."""

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.data.repository import RestaurantRepository
from app.llm.llm_service import LLMResult, LLMUnavailableError
from app.llm.schemas import RankedItem, RankedRecommendations
from app.main import create_app
from app.services.recommendation_service import RecommendationService
from tests.helpers import frame, restaurant as r

DF = frame(
    r("Alpha", cuisines=("Italian",), rating=4.6, votes=900, cost=1200),
    r("Bravo", cuisines=("Italian", "Pizza"), rating=4.4, votes=500, cost=800),
    r("Charlie", cuisines=("Italian",), rating=4.2, votes=300, cost=600),
    r("Delta", cuisines=("Chinese",), rating=None, votes=0, cost=None, is_new=True),
    r("Echo", location="Koramangala", cuisines=("Chinese",), rating=2.5, votes=40, cost=300),
)
ID = dict(zip(DF["name"], DF["id"]))
METADATA = {"city": "Bangalore", "built_at": "2026-12-13T00:00:00+00:00",
            "budget_bands": {"low": [0, 500], "medium": [501, 1500], "high": [1501, None]}}


class FakeLLM:
    model = "fake-model"

    def __init__(self, outcome=None, available=True):
        self.outcome = outcome
        self.available = available
        self.calls = 0

    def rank(self, system_prompt, user_message):
        self.calls += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return LLMResult(output=self.outcome, model="fake-model", latency_ms=5,
                         prompt_tokens=900, completion_tokens=150, attempts=1, mode="json_schema")


def ranked(*names):
    return RankedRecommendations(
        recommendations=[RankedItem(id=ID[n], rank=i, explanation=f"{n} fits ₹ budget.", match_highlights=["Italian"])
                         for i, n in enumerate(names, 1)],
        summary="Charlie leads.",
    )


def settings(**overrides):
    return Settings(_env_file=None, **overrides)


def make_client(outcome=None, *, available=True, service=None, **settings_overrides):
    s = settings(**settings_overrides)
    repo = RestaurantRepository(DF, METADATA)
    llm = FakeLLM(outcome, available=available)
    service = service or RecommendationService(repo, llm=llm, settings=s)
    client = TestClient(create_app(s, repository=repo, service=service))
    client.llm = llm
    return client


BASE = {"location": "Indiranagar", "cuisines": ["Italian"], "top_n": 3}


# --- /health and /meta ---------------------------------------------------------


def test_health_ok():
    body = make_client().get("/health").json()
    assert body["status"] == "ok"
    assert body["dataset_rows"] == len(DF)
    assert body["dataset_built_at"] == METADATA["built_at"]
    assert body["llm_configured"] is True and body["llm_model"] == "fake-model"


def test_meta_lists_vocabulary_and_bands():
    body = make_client().get("/meta").json()
    assert body["locations"] == ["Indiranagar", "Koramangala"]
    assert body["cuisines"] == ["Chinese", "Italian", "Pizza"]
    assert body["budget_bands"] == {"low": [0, 500], "medium": [501, 1500], "high": [1501, None]}
    assert body["city"] == "Bangalore" and body["popular_locations"][0] == "Indiranagar"
    assert (body["max_top_n"], body["extras_max_chars"]) == (10, 300)


def test_meta_falls_back_to_configured_bands_without_metadata():
    s = settings(budget_low_max=400, budget_medium_max=1000)
    repo = RestaurantRepository(DF)
    client = TestClient(create_app(s, repository=repo, service=RecommendationService(repo, llm=FakeLLM(), settings=s)))
    assert client.get("/meta").json()["budget_bands"] == {"low": [0, 400], "medium": [401, 1000], "high": [1001, None]}


def test_missing_dataset_reports_unhealthy(tmp_path):  # P4-01, P4-03
    app = create_app(settings(data_path=tmp_path / "nope.parquet", metadata_path=tmp_path / "nope.json"))
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["status"] == "unhealthy"
        assert "build_dataset" in health.json()["message"]
        assert client.get("/meta").status_code == 503
        rec = client.post("/recommendations", json=BASE)
        assert rec.status_code == 503 and rec.json()["code"] == "dataset_unavailable"


def test_corrupted_dataset_reports_unhealthy(tmp_path):  # P4-02
    bad = tmp_path / "restaurants.parquet"
    bad.write_bytes(b"this is not parquet")
    with TestClient(create_app(settings(data_path=bad, metadata_path=tmp_path / "m.json"))) as client:
        assert client.get("/health").status_code == 503
        assert client.get("/meta").status_code == 503


# --- POST /recommendations -------------------------------------------------------


def test_recommendations_happy_path():
    client = make_client(ranked("Charlie", "Alpha", "Bravo"))
    resp = client.post("/recommendations", json=BASE)
    assert resp.status_code == 200
    body = resp.json()
    assert [x["name"] for x in body["recommendations"]] == ["Charlie", "Alpha", "Bravo"]
    first = body["recommendations"][0]
    for field in ("rank", "id", "name", "cuisines", "rating", "votes", "cost_for_two", "location",
                  "explanation", "match_highlights"):
        assert field in first
    assert first["ai_generated"] is True
    assert body["summary"] == "Charlie leads."
    assert body["meta"]["llm_used"] is True and body["meta"]["model"] == "fake-model"
    assert resp.headers["x-request-id"]


def test_non_ascii_is_utf8():  # P4-09
    resp = make_client(ranked("Charlie")).post("/recommendations", json={**BASE, "top_n": 1})
    assert resp.headers["content-type"].startswith("application/json")
    assert "₹" in resp.content.decode("utf-8")


def test_llm_failure_returns_fallback():
    client = make_client(LLMUnavailableError("rate limited"))
    body = client.post("/recommendations", json=BASE).json()
    assert body["meta"]["llm_used"] is False
    assert body["meta"]["fallback_reason"] == "llm_unavailable"
    assert len(body["recommendations"]) == 3
    assert not any(x["ai_generated"] for x in body["recommendations"])


def test_llm_failure_without_fallback_is_503():
    client = make_client(LLMUnavailableError("down"), enable_fallback=False)
    resp = client.post("/recommendations", json=BASE)
    assert resp.status_code == 503
    assert resp.json()["code"] == "recommendations_unavailable"
    assert "down" not in resp.json()["message"]  # internal reason stays in the logs


def test_no_matches_is_200_with_empty_list_and_no_llm_call():
    client = make_client(ranked("Alpha"))
    resp = client.post("/recommendations", json={"location": "Koramangala", "min_rating": 4.5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["recommendations"] == []
    assert body["notes"]
    assert client.llm.calls == 0


def test_missing_values_serialize_as_null():  # P4-10
    client = make_client(LLMUnavailableError("x"))
    resp = client.post("/recommendations", json={"location": "Indiranagar", "cuisines": ["Chinese"], "top_n": 1})
    assert "NaN" not in resp.text
    delta = resp.json()["recommendations"][0]
    assert delta["name"] == "Delta"
    assert delta["rating"] is None and delta["cost_for_two"] is None and delta["is_new"] is True


def test_unknown_location_is_422_with_suggestions():
    resp = make_client().post("/recommendations", json={**BASE, "location": "Indranagar Koramangala"})
    assert resp.status_code == 422
    body = resp.json()
    assert body["code"] == "invalid_preferences"
    assert body["issues"][0]["field"] == "location"
    assert body["request_id"] == resp.headers["x-request-id"]


def test_typo_is_corrected_with_note():
    body = make_client(ranked("Alpha")).post("/recommendations", json={**BASE, "location": "indranagar"}).json()
    assert any("Indiranagar" in n for n in body["notes"])


@pytest.mark.parametrize(
    "patch, field",
    [
        ({"min_rating": 6}, "min_rating"),
        ({"top_n": 11}, "top_n"),
        ({"top_n": 0}, "top_n"),
        ({"extras": "x" * 301}, "extras"),
        ({"budget": "cheap"}, "budget"),
        ({"location": ""}, "location"),
    ],
)
def test_invalid_input_is_422(patch, field):
    resp = make_client().post("/recommendations", json={**BASE, **patch})
    assert resp.status_code == 422
    body = resp.json()
    assert body["code"] == "invalid_request"
    assert body["issues"][0]["field"] == field


def test_missing_location_is_422():
    resp = make_client().post("/recommendations", json={"cuisines": ["Italian"]})
    assert resp.status_code == 422 and resp.json()["issues"][0]["field"] == "location"


# --- HTTP-level edge cases -----------------------------------------------------------


def test_wrong_method_is_405():  # P4-04
    resp = make_client().get("/recommendations")
    assert resp.status_code == 405 and resp.json()["code"] == "method_not_allowed"


def test_non_json_body_is_422():  # P4-05
    resp = make_client().post("/recommendations", content="location=x", headers={"content-type": "text/plain"})
    assert resp.status_code == 422
    assert "JSON" in resp.json()["message"]


def test_malformed_json_is_422():
    resp = make_client().post("/recommendations", content="{bad", headers={"content-type": "application/json"})
    assert resp.status_code == 422


def test_large_body_is_413():  # P4-06
    resp = make_client().post("/recommendations", json={**BASE, "extras": "x" * 20_000})
    assert resp.status_code == 413 and resp.json()["code"] == "payload_too_large"


def test_large_chunked_body_is_413():  # P4-06, no Content-Length
    def chunks():
        yield b'{"location": "'
        yield b"a" * 20_000
        yield b'"}'

    resp = make_client().post("/recommendations", content=chunks(), headers={"content-type": "application/json"})
    assert resp.status_code == 413


def test_unhandled_error_is_generic_500_with_request_id():  # P4-08
    class Boom(RecommendationService):
        def recommend(self, prefs):
            raise RuntimeError("secret internal detail")

    repo = RestaurantRepository(DF, METADATA)
    client = make_client(service=Boom(repo, llm=FakeLLM(), settings=settings()))
    resp = client.post("/recommendations", json=BASE)
    assert resp.status_code == 500
    body = resp.json()
    assert body["code"] == "internal_error"
    assert "secret" not in resp.text
    assert body["request_id"] and body["request_id"] == resp.headers["x-request-id"]


def test_incoming_request_id_is_reused_if_well_formed():
    client = make_client()
    assert client.get("/health", headers={"X-Request-ID": "abc-123"}).headers["x-request-id"] == "abc-123"
    bad = client.get("/health", headers={"X-Request-ID": "no spaces <allowed>"}).headers["x-request-id"]
    assert bad != "no spaces <allowed>" and len(bad) == 32


def test_cors_allows_only_configured_origin():  # P4-07
    client = make_client(cors_origins="http://localhost:8501")
    preflight = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
    ok = client.options("/recommendations", headers={"Origin": "http://localhost:8501", **preflight})
    assert ok.status_code == 200
    assert ok.headers["access-control-allow-origin"] == "http://localhost:8501"
    bad = client.options("/recommendations", headers={"Origin": "http://evil.example", **preflight})
    assert "access-control-allow-origin" not in bad.headers


def test_same_request_twice_both_succeed():  # P4-11
    client = make_client(ranked("Alpha", "Bravo", "Charlie"))
    first = client.post("/recommendations", json=BASE).json()
    second = client.post("/recommendations", json=BASE).json()
    assert [x["id"] for x in first["recommendations"]] == [x["id"] for x in second["recommendations"]]


def test_openapi_docs_available():
    client = make_client()
    assert client.get("/docs").status_code == 200
    assert "/recommendations" in client.get("/openapi.json").json()["paths"]
