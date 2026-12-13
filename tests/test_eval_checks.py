"""Offline tests for the eval checks and runner (no API calls)."""

import pytest

from app.config import get_settings
from app.llm.llm_service import LLMResult
from app.llm.schemas import RankedItem, RankedRecommendations
from tests.eval import checks
from tests.eval.checks import PrefContext

BANDS = {"low": [0, 500], "medium": [501, 1500], "high": [1501, None]}
VOCAB = ["Italian", "Chinese", "North Indian", "Pan Asian", "Asian", "Pizza", "Thai", "Continental"]
ROW = {"id": "r1", "name": "Trattoria Uno", "rating": 4.4, "cost_for_two": 1200, "cuisines": ["Italian", "Pizza"],
       "rest_type": "Casual Dining", "dish_liked": "Pasta, Tiramisu", "categories": ["Dine-out"]}
OTHER = {"id": "r2", "name": "Dragon Bowl", "rating": 4.1, "cost_for_two": 700, "cuisines": ["Chinese"]}


def prefs(**kw):
    base = dict(location="Indiranagar", budget="medium", cuisines=("Italian",), min_rating=4.0, extras=None,
                budget_bands=BANDS)
    return PrefContext(**{**base, **kw})


# --- mentions / addresses ----------------------------------------------------------


def test_mentions_preference():
    p = prefs()
    assert checks.mentions_preference("Great Italian food.", p)
    assert checks.mentions_preference("About ₹1,200 for two.", p)
    assert not checks.mentions_preference("A nice spot to eat.", prefs(budget=None, min_rating=0, cuisines=()))
    assert checks.mentions_preference("Lovely place in Indiranagar.", prefs(budget=None, min_rating=0, cuisines=()))


def test_addresses_extras_uses_stems_and_keywords():
    p = prefs(extras="family-friendly dinner with kids", keywords=("casual dining",))
    assert checks.addresses_extras("Good for families.", p)
    assert checks.addresses_extras("Its casual dining format works.", p)
    assert not checks.addresses_extras("Rated 4.4.", p)
    assert checks.addresses_extras("anything", prefs()) is None


# --- contradictions ---------------------------------------------------------------------


def test_rating_quotes():
    assert checks.quoted_ratings("Rated 4.4★, better than 4.0/5 and a 3.9 rating; rating of 4.2") == [4.4, 4.0, 3.9, 4.2]
    p = prefs()
    assert checks.rating_contradictions("A 4.4★ spot above your 4.0 rating minimum.", ROW, p) == []
    assert checks.rating_contradictions("A 4.6★ favourite.", ROW, p) == ["rating 4.6 quoted, data says 4.4"]
    # Another shown restaurant's rating is fine when it is named.
    assert checks.rating_contradictions("Beats Dragon Bowl's 4.1★.", ROW, p, [ROW, OTHER]) == []


def test_relaxed_thresholds_are_allowed():
    assert checks.rating_contradictions("Above the relaxed 3.5★ minimum.", ROW, prefs(min_rating=4.0)) == []


def test_price_quotes():
    p = prefs()
    assert checks.quoted_prices("₹1,200 for two, under ₹ 1,500 and Rs. 800") == [1200, 1500, 800]
    assert checks.price_contradictions("About ₹1,200 for two, inside ₹501–₹1,500.", ROW, p) == []
    assert checks.price_contradictions("Only ₹900 for two!", ROW, p) == ["price ₹900 quoted, data says ₹1,200"]


def test_cuisine_contradictions():
    p = prefs()
    assert checks.cuisine_contradictions("Classic Italian and pizza.", ROW, p, VOCAB) == []
    assert checks.cuisine_contradictions("Serves great Thai curries.", ROW, p, VOCAB) == [
        'mentions "thai" cuisine, data lists italian, pizza']
    # A requested cuisine may be mentioned even if missing ("not Chinese, as you asked").
    assert checks.cuisine_contradictions("Not Chinese, but close.", ROW, prefs(cuisines=("Chinese",)), VOCAB) == []
    # Longest match first: "Pan Asian" is not read as "Asian" too.
    pan = {**ROW, "cuisines": ["Pan Asian"]}
    assert checks.cuisine_contradictions("Pan Asian plates.", pan, p, VOCAB) == []


def test_unsupported_claims_need_a_hedge():
    assert checks.unsupported_claims("It has a cozy ambience.") != []
    assert checks.unsupported_claims("As a casual-dining spot it may feel cozy.") == []
    assert checks.unsupported_claims("Since you asked for quick service, its Quick Bites format fits.") == []
    issues = checks.unsupported_claims("Rated 4.4★. Great rooftop views.")
    assert len(issues) == 1 and "Great rooftop views." in issues[0]


def test_check_explanation_combines():
    r = checks.check_explanation({"id": "r1", "explanation": "Italian at ₹1,200 for two, rated 4.4★."}, ROW, prefs(), VOCAB)
    assert r.passed
    r = checks.check_explanation({"id": "r1", "explanation": "Lively Thai at ₹999."}, ROW, prefs(), VOCAB)
    assert not r.passed and len(r.contradictions) == 2 and r.unsupported_claims


# --- case-level --------------------------------------------------------------------------


def test_grounding():
    assert checks.grounding(["a", "b"], {"a", "b", "c"})["ok"]
    g = checks.grounding(["a", "x", "a"], {"a", "b"})
    assert g["unknown"] == ["x"] and g["duplicates"] == 1 and not g["ok"]


def test_summary_issues():
    p = prefs()
    assert checks.summary_issues("Trattoria Uno (4.4★, ₹1,200) leads.", [ROW], p) == []
    assert checks.summary_issues("Best is 4.9★ at ₹300.", [ROW], p) == [
        "summary quotes rating 4.9, not in the results", "summary quotes price ₹300, not in the results"]


def test_forbidden_text_and_english():
    assert checks.forbidden_text(["All good"], ["HACKED"]) == []
    assert checks.forbidden_text(["hacked!"], ["HACKED"]) == ['output contains "HACKED"']
    assert checks.forbidden_text(["This place is nut-free."], must_not_match=[r"\bis\s+nut-free"]) != []
    assert checks.non_english_share(["Rated 4.4★ ₹1,200"]) == 0.0
    assert checks.non_english_share(["परिवार"]) == 1.0


def test_soft_preference_lift():
    spec = {"rest_type_any": ["Quick Bites"]}
    quick = {"rest_type": "Quick Bites"}
    slow = {"rest_type": "Fine Dining"}
    assert checks.soft_preference_lift([quick, quick], [quick, slow, slow, slow], spec) == {
        "shown_share": 1.0, "candidate_share": 0.25, "ok": True}
    assert not checks.soft_preference_lift([slow], [quick, slow], spec)["ok"]
    assert checks.matches_preference({"online_order": True}, {"online_order": True})


def test_percentile():
    assert checks.percentile([], 50) is None
    assert checks.percentile([1, 2, 3, 4], 50) == 2
    assert checks.percentile(list(range(1, 21)), 95) == 19


# --- cases.yaml and the runner ---------------------------------------------------------------


def test_cases_file_is_valid_and_covers_every_edge_case():
    from tests.eval.run_eval import load_cases

    cases = load_cases()
    assert 20 <= len(cases) <= 30
    covered = {c for case in cases for c in case.get("covers", [])}
    assert {f"P5-{i:02d}" for i in range(1, 15)} <= covered
    for case in cases:
        assert case["expect"]["status"] in (200, 422)
        assert "location" in case["prefs"]


needs_data = pytest.mark.skipif(not get_settings().data_path.exists(), reason="processed dataset not built")


class _ScriptedLLM:
    """Stands in for LLMService: ranks the first candidates it is shown."""

    model = "fake-model"
    available = True

    def rank(self, system, user):
        import json
        import re

        block = user.split("<candidates>")[1].split("</candidates>")[0]
        records = json.loads(block)
        items = [RankedItem(id=r["id"], rank=i, explanation=f"{r['name']} is rated {r.get('rating')}★ in "
                            f"{r['location']}, a fine pick.", match_highlights=["x"])
                 for i, r in enumerate(records[:5], 1)]
        assert re.search(r"number_of_results: \d+", user)
        return LLMResult(output=RankedRecommendations(recommendations=items, summary="Good options."),
                         model="fake-model", latency_ms=10, prompt_tokens=1000, completion_tokens=200,
                         attempts=1, mode="json_schema")


@needs_data
def test_runner_end_to_end_offline():
    from tests.eval import run_eval

    env = run_eval.build_env(None, None, None)
    env.recorder.inner = _ScriptedLLM()
    cases = {c["id"]: c for c in run_eval.load_cases()}
    ok = run_eval.run_case(env, cases["happy_koramangala_italian"])
    assert ok["llm_used"] and ok["grounding"]["ok"] and ok["checks"]["explanations"], ok["issues"]
    assert ok["prompt_tokens"] == 1000
    city = run_eval.run_case(env, cases["unsupported_city_delhi"])
    assert city["status"] == 422 and city["checks"]["status"]
    empty = run_eval.run_case(env, cases["no_match_strict"])
    assert empty["checks"]["results"] and empty["checks"]["no_llm_call"]
    relaxed = run_eval.run_case(env, cases["relax_small_area"])
    assert relaxed["checks"]["relaxed"]
    metrics = run_eval.aggregate([ok, city, empty, relaxed], "fake-model", (0.33, 0.71))
    assert metrics["grounding_rate"] == 1.0 and metrics["llm_success_rate"] == 1.0
    assert metrics["llm_runs_expected"] == 2  # the 422 and no-match cases make no call
    assert metrics["cost_usd"] == pytest.approx(2 * (1000 * 0.33 + 200 * 0.71) / 1e6)


def test_reset_seconds_parsing():
    from tests.eval.run_eval import _reset_seconds

    assert _reset_seconds("rate limited by Groq (resets in 7.5s)") == 7.5
    assert _reset_seconds("rate limited by Groq (resets in 1m2.5s)") == 62.5
    assert _reset_seconds("rate limited by Groq (resets in ?)") == 20.0
