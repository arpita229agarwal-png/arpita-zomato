"""Recommendation orchestration with a mocked LLM (edge cases P3-20 to P3-31)."""

import pytest

from app.config import Settings
from app.data.repository import RestaurantRepository
from app.llm.llm_service import LLMOutputError, LLMResult, LLMUnavailableError
from app.llm.schemas import RankedItem, RankedRecommendations
from app.models.request import PreferenceError, Preferences
from app.services.recommendation_service import RecommendationService, RecommendationUnavailableError
from tests.helpers import frame, restaurant as r


class FakeLLM:
    def __init__(self, outcome=None, available=True):
        self.outcome = outcome
        self.available = available
        self.calls = []

    def rank(self, system_prompt, user_message):
        self.calls.append(user_message)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return LLMResult(
            output=self.outcome, model="fake-model", latency_ms=42,
            prompt_tokens=1000, completion_tokens=200, attempts=1, mode="json_schema",
        )


DF = frame(
    r("Alpha", cuisines=("Italian",), rating=4.6, votes=900, cost=1200),
    r("Bravo", cuisines=("Italian", "Pizza"), rating=4.4, votes=500, cost=800),
    r("Charlie", cuisines=("Italian",), rating=4.2, votes=300, cost=600),
    r("Delta", cuisines=("Chinese",), rating=4.8, votes=2000, cost=700),
)
ID = dict(zip(DF["name"], DF["id"]))


def ranked(*items, summary="A great set."):
    return RankedRecommendations(
        recommendations=[
            RankedItem(id=i, rank=n, explanation=f"Because {i}.", match_highlights=["Italian"])
            for n, i in enumerate(items, 1)
        ],
        summary=summary,
    )


def run(outcome, enable_fallback=True, df=DF, available=True, **prefs):
    llm = FakeLLM(outcome, available=available)
    settings = Settings(_env_file=None, enable_fallback=enable_fallback)
    svc = RecommendationService(RestaurantRepository(df), llm=llm, settings=settings)
    prefs = {"location": "Indiranagar", "cuisines": ["Italian"], "top_n": 3, **prefs}
    return svc.recommend(Preferences(**prefs)), llm


def names(resp):
    return [rec.name for rec in resp.recommendations]


def test_happy_path_uses_llm_order_and_explanations():
    resp, llm = run(ranked(ID["Charlie"], ID["Alpha"], ID["Bravo"]))
    assert names(resp) == ["Charlie", "Alpha", "Bravo"]
    assert [rec.rank for rec in resp.recommendations] == [1, 2, 3]
    assert resp.recommendations[0].explanation == f"Because {ID['Charlie']}."
    assert all(rec.ai_generated for rec in resp.recommendations)
    assert resp.summary == "A great set."
    assert resp.meta.llm_used and resp.meta.model == "fake-model"
    assert (resp.meta.prompt_tokens, resp.meta.completion_tokens) == (1000, 200)
    assert resp.meta.candidates_considered == 3 and resp.meta.fallback_reason is None
    assert len(llm.calls) == 1


def test_facts_come_from_dataset_not_llm():  # P3-27
    lying = RankedRecommendations(
        recommendations=[RankedItem(id=ID["Alpha"], rank=1, explanation="Rated 2.0, costs ₹9,999!")]
    )
    resp, _ = run(lying, top_n=1)
    rec = resp.recommendations[0]
    assert (rec.name, rec.rating, rec.cost_for_two, rec.votes) == ("Alpha", 4.6, 1200, 900)
    assert rec.cuisines == ["Italian"]


def test_made_up_id_dropped():  # P3-20
    resp, _ = run(ranked("r_invented", ID["Bravo"], "McDonald's"), top_n=1)
    assert names(resp) == ["Bravo"]


def test_duplicate_id_removed():  # P3-21
    resp, _ = run(ranked(ID["Alpha"], ID["Alpha"], ID["Bravo"], ID["Charlie"]))
    assert names(resp) == ["Alpha", "Bravo", "Charlie"]


def test_trimmed_to_top_n():  # P3-23
    resp, _ = run(ranked(ID["Alpha"], ID["Bravo"], ID["Charlie"]), top_n=2)
    assert names(resp) == ["Alpha", "Bravo"]


def test_ranks_renumbered_by_list_order():  # P3-24
    output = RankedRecommendations(
        recommendations=[
            RankedItem(id=ID["Bravo"], rank=4, explanation="x"),
            RankedItem(id=ID["Alpha"], rank=1, explanation="y"),
            RankedItem(id=ID["Charlie"], rank=1, explanation="z"),
        ]
    )
    resp, _ = run(output)
    assert [(rec.rank, rec.name) for rec in resp.recommendations] == [(1, "Bravo"), (2, "Alpha"), (3, "Charlie")]


def test_fewer_than_top_n_topped_up_from_prerank():  # P3-22
    resp, _ = run(ranked(ID["Charlie"]))
    assert names(resp) == ["Charlie", "Alpha", "Bravo"]  # then best pre-ranked
    assert [rec.ai_generated for rec in resp.recommendations] == [True, False, False]
    assert resp.recommendations[1].explanation.startswith("Rated 4.6")
    assert resp.meta.llm_used


@pytest.mark.parametrize("output", [ranked(), ranked("r_x", "r_y")])  # P3-25, P3-26
def test_nothing_usable_falls_back(output):
    resp, _ = run(output)
    assert not resp.meta.llm_used
    assert resp.meta.fallback_reason == "llm_error"
    assert names(resp) == ["Alpha", "Bravo", "Charlie"]  # pre-ranked order
    assert resp.summary is None


@pytest.mark.parametrize(
    "error, reason",
    [(LLMUnavailableError("timeout"), "llm_unavailable"), (LLMOutputError("bad json"), "llm_bad_output")],
)
def test_llm_failure_falls_back_with_templates(error, reason):  # P3-10 to P3-15
    resp, _ = run(error)
    assert not resp.meta.llm_used and resp.meta.fallback_reason == reason
    assert resp.meta.model is None and resp.meta.prompt_tokens is None
    assert names(resp) == ["Alpha", "Bravo", "Charlie"]
    first = resp.recommendations[0]
    assert first.explanation == "Rated 4.6 (900 votes), serves Italian, about ₹1,200 for two."
    assert first.match_highlights == ["Italian", "4.6★", "₹1,200 for two", "Online ordering"]
    assert not first.ai_generated


def test_no_api_key_reason():  # P0-01
    resp, _ = run(LLMUnavailableError("no Groq API key found"), available=False)
    assert resp.meta.fallback_reason == "llm_not_configured"


def test_fallback_disabled_raises():
    with pytest.raises(RecommendationUnavailableError):
        run(LLMUnavailableError("down"), enable_fallback=False)


def test_zero_candidates_skips_llm():  # P2-33
    df = frame(r("Elsewhere", location="Whitefield", cuisines=("Italian",)), r("Here", cuisines=("Chinese",), rating=None))
    resp, llm = run(ranked(), df=df, location="Indiranagar", cuisines=["Italian"], min_rating=4.0, budget="low")
    assert resp.recommendations == [] and llm.calls == []
    assert not resp.meta.llm_used and resp.meta.fallback_reason is None
    assert resp.notes and resp.notes[0].startswith("No restaurants in Indiranagar")


def test_empty_explanation_replaced_by_template():  # P3-29
    output = RankedRecommendations(recommendations=[RankedItem(id=ID["Alpha"], rank=1, explanation="   ")])
    resp, _ = run(output, top_n=1)
    rec = resp.recommendations[0]
    assert rec.explanation.startswith("Rated 4.6") and not rec.ai_generated
    assert rec.match_highlights  # filled from data


def test_long_explanation_and_highlights_truncated():  # P3-29
    output = RankedRecommendations(
        recommendations=[
            RankedItem(id=ID["Alpha"], rank=1, explanation="word " * 400, match_highlights=["x" * 100] + ["h"] * 10)
        ]
    )
    rec = run(output, top_n=1)[0].recommendations[0]
    assert len(rec.explanation) <= 600 and rec.explanation.endswith("…")
    assert len(rec.match_highlights) == 5 and len(rec.match_highlights[0]) <= 40


def test_blank_summary_hidden():  # P3-31
    resp, _ = run(ranked(ID["Alpha"], summary="  "), top_n=1)
    assert resp.summary is None


def test_summary_naming_a_dropped_restaurant_is_hidden():
    # The model mistyped Charlie's id, so Charlie is dropped; the summary still mentions it.
    output = RankedRecommendations(
        recommendations=[
            RankedItem(id=ID["Alpha"], rank=1, explanation="a"),
            RankedItem(id=ID["Charlie"][:-1], rank=2, explanation="c"),
        ],
        summary="Alpha leads, and Charlie is a great second choice.",
    )
    resp, _ = run(output, top_n=2)
    assert names(resp) == ["Alpha", "Bravo"]  # Bravo topped up
    assert resp.summary is None


def test_summary_naming_only_shown_restaurants_is_kept():
    resp, _ = run(ranked(ID["Alpha"], ID["Bravo"], summary="Alpha beats Bravo on rating."), top_n=2)
    assert resp.summary == "Alpha beats Bravo on rating."


def test_notes_combine_matching_and_relaxation():
    resp, _ = run(ranked(ID["Alpha"]), location="indranagar", cuisines=["Italian"], min_rating=4.6, top_n=2)
    assert resp.notes[0].startswith("Showing results for Indiranagar")
    assert any("lowered the minimum rating" in n for n in resp.notes)
    assert [rec.exact_match for rec in resp.recommendations] == [True, False]


def test_invalid_preferences_raise_before_llm():
    llm = FakeLLM(ranked())
    svc = RecommendationService(RestaurantRepository(DF), llm=llm, settings=Settings(_env_file=None))
    with pytest.raises(PreferenceError):
        svc.recommend(Preferences(location="Delhi"))
    assert llm.calls == []


def test_prompt_contains_only_candidates():
    _, llm = run(ranked(ID["Alpha"]), top_n=1)
    assert "Delta" not in llm.calls[0]  # Chinese, filtered out before the LLM
    assert "Alpha" in llm.calls[0]
