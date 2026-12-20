"""Streamlit UI (edge cases P4-20 to P4-32), driven by AppTest with the API faked."""

from pathlib import Path

import httpx
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from ui import api_client
from ui.api_client import ApiError, Issue
from ui.formatting import budget_label, format_cost, format_cuisines, format_rating, md_escape, query_summary

APP = str(Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py")

META = {
    "city": "Bangalore",
    "locations": ["BTM", "Indiranagar"],
    "popular_locations": ["BTM"],
    "cuisines": ["Chinese", "Italian"],
    "budget_bands": {"low": [0, 500], "medium": [501, 1500], "high": [1501, None]},
    "default_top_n": 5,
    "max_top_n": 10,
    "max_cuisines": 10,
    "extras_max_chars": 300,
}


def rec(rank=1, **overrides):
    base = {
        "rank": rank, "id": f"r_{rank}", "name": f"Place {rank}", "cuisines": ["Italian", "Pizza"],
        "rating": 4.4, "votes": 2310, "is_new": False, "cost_for_two": 1200, "location": "Indiranagar",
        "address": "1 Main Rd", "rest_type": "Casual Dining", "explanation": "Great pasta, fits your budget.",
        "match_highlights": ["Italian", "4.4★"], "ai_generated": True, "exact_match": True,
    }
    return {**base, **overrides}


def response(recs, *, llm_used=True, summary="Place 1 is the best all-rounder.", notes=()):
    return {
        "recommendations": recs, "summary": summary, "notes": list(notes),
        "meta": {"candidates_considered": 12, "total_matches": 12, "llm_used": llm_used,
                 "model": "fake-model" if llm_used else None, "latency_ms": 1500},
    }


@pytest.fixture(autouse=True)
def _clear_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


@pytest.fixture
def fake_api(monkeypatch):
    calls = []
    state = {"meta": META, "reply": response([rec(1), rec(2)])}

    def get_meta():
        if isinstance(state["meta"], Exception):
            raise state["meta"]
        return state["meta"]

    def recommend(prefs):
        calls.append(prefs)
        if isinstance(state["reply"], Exception):
            raise state["reply"]
        return state["reply"]

    monkeypatch.setattr(api_client, "get_meta", get_meta)
    monkeypatch.setattr(api_client, "recommend", recommend)
    state["calls"] = calls
    return state


def start():
    at = AppTest.from_file(APP, default_timeout=10)
    at.run()
    return at


def submit(at):
    at.button(key="submit").click()
    at.run()
    return at


def all_text(at):
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [x.value for x in at.info] + [x.value for x in at.warning] + [x.value for x in at.error]
    return "\n".join(parts)


# --- App behaviour ---------------------------------------------------------------


def test_initial_page_shows_form_and_prompt(fake_api):
    at = start()
    assert not at.exception
    assert at.sidebar.selectbox(key="location").value == "__city__"
    assert "Get recommendations" in at.info[0].value
    assert "Find your next favourite place to eat" in all_text(at)
    assert fake_api["calls"] == []


def test_submit_sends_preferences_and_shows_cards(fake_api):
    at = start()
    at.sidebar.selectbox(key="location").set_value("Indiranagar")
    at.sidebar.radio(key="budget").set_value("medium")
    at.sidebar.multiselect(key="cuisines").set_value(["Italian"])
    at.sidebar.slider(key="min_rating").set_value(4.0)
    at.sidebar.text_area(key="extras").set_value("  family-friendly  ")
    at.sidebar.number_input(key="top_n").set_value(3)
    submit(at)
    assert not at.exception
    assert fake_api["calls"] == [{
        "location": "Indiranagar", "budget": "medium", "cuisines": ["Italian"],
        "min_rating": 4.0, "extras": "family-friendly", "top_n": 3,
    }]
    text = all_text(at)
    # Every field the problem statement requires (P4: name, cuisine, rating, cost, explanation).
    for expected in ("Place 1", "Top 2 picks in Indiranagar", "Italian", "Pizza", "4.4★ (2,310 votes)", "₹1,200 for two",
                     "Great pasta, fits your budget", "AI summary", "best all\\-rounder"):
        assert expected.replace("\\", "") in text.replace("\\", ""), expected


def test_city_wide_option_sends_city_name(fake_api):
    submit(start())
    assert fake_api["calls"][0]["location"] == "Bangalore"
    assert fake_api["calls"][0]["budget"] is None and fake_api["calls"][0]["extras"] is None


def test_api_down_at_start_shows_friendly_error_and_no_form(fake_api):  # P4-20, P4-21
    fake_api["meta"] = ApiError("The recommendation service is unavailable right now.", kind="unreachable")
    at = start()
    assert not at.exception
    assert "Search is unavailable" in all_text(at)
    assert "Can't load locations and cuisines" in md_unescape(at.error[0].value)
    assert len(at.sidebar.selectbox) == 0  # no form, so nothing can be submitted


def test_recommend_failure_shows_message(fake_api):  # P4-20
    fake_api["reply"] = ApiError("The request took too long.", kind="timeout")
    at = submit(start())
    assert not at.exception
    assert "took too long" in at.error[0].value


def test_validation_error_shows_issues_and_suggestions(fake_api):
    fake_api["reply"] = ApiError(
        "bad", kind="invalid", status=422,
        issues=[Issue("location", 'Unknown location "Xyz".', ["BTM", "Indiranagar"])],
    )
    at = submit(start())
    assert "check your preferences" in at.error[0].value
    assert 'Unknown location "Xyz"' in md_unescape(all_text(at))
    labels = [md_unescape(b.label) for b in at.button]
    assert "BTM" in labels and "Indiranagar" in labels


def test_did_you_mean_chip_searches_again_with_that_location(fake_api):
    fake_api["reply"] = ApiError(
        "bad", kind="invalid", status=422,
        issues=[Issue("location", 'Unknown location "Xyz".', ["BTM", "Indiranagar"])],
    )
    at = submit(start())
    fake_api["reply"] = response([rec(1)])
    at.button(key="suggest_0_Indiranagar").click().run()
    assert not at.exception
    assert fake_api["calls"][-1]["location"] == "Indiranagar"
    assert at.sidebar.selectbox(key="location").value == "Indiranagar"
    assert "Place 1" in all_text(at)


def test_retry_after_service_error_repeats_the_search(fake_api):  # design state 5
    fake_api["reply"] = ApiError("The request took too long.", kind="timeout")
    at = start()
    at.sidebar.slider(key="min_rating").set_value(4.0)
    submit(at)
    assert "Couldn't load recommendations" in md_unescape(all_text(at))
    fake_api["reply"] = response([rec(1)])
    next(b for b in at.button if b.label == "Retry").click().run()
    assert len(fake_api["calls"]) == 2 and fake_api["calls"][1] == fake_api["calls"][0]
    assert "Place 1" in all_text(at)


def test_empty_results_show_message_and_notes(fake_api):  # P4-22, P4-24
    fake_api["reply"] = response([], summary=None, llm_used=False, notes=["We lowered the minimum rating to 3.5."])
    at = submit(start())
    assert "lowered the minimum rating" in md_unescape(at.warning[0].value)
    assert "No restaurants match all your filters" in all_text(at)


def test_empty_state_buttons_loosen_filters_and_search_again(fake_api):  # design state 2
    fake_api["reply"] = response([], summary=None, llm_used=False)
    at = start()
    at.sidebar.slider(key="min_rating").set_value(4.0)
    at.sidebar.radio(key="budget").set_value("low")
    submit(at)
    next(b for b in at.button if b.label == "Lower minimum rating").click().run()
    assert fake_api["calls"][-1]["min_rating"] == 3.5 and fake_api["calls"][-1]["budget"] == "low"
    next(b for b in at.button if b.label == "Widen budget").click().run()
    assert fake_api["calls"][-1]["budget"] is None and fake_api["calls"][-1]["min_rating"] == 3.5
    assert len(fake_api["calls"]) == 3


def test_corrections_are_info_and_relaxations_are_warnings(fake_api):
    fake_api["reply"] = response([rec(1)], notes=[
        'Showing results for Indiranagar (you typed "Indranagar").',
        "We lowered the minimum rating from 4.5 to 4.0 to find more options.",
    ])
    at = submit(start())
    assert "you typed" in md_unescape(at.info[0].value)
    assert "lowered the minimum rating" in md_unescape(at.warning[0].value)


def test_fallback_results_are_labelled(fake_api):  # P4-23
    fake_api["reply"] = response([rec(1, ai_generated=False)], llm_used=False, summary=None)
    text = all_text(submit(start()))
    assert "AI ranking is unavailable right now. Showing best matches by rating." in md_unescape(text)
    assert "Standard" in text
    assert "AI summary" not in text


def test_missing_values_show_not_available(fake_api):  # P4-26, X-02
    fake_api["reply"] = response([rec(1, rating=None, votes=0, cost_for_two=None, cuisines=[], is_new=False)])
    text = md_unescape(all_text(submit(start())))
    assert text.count("Not available") >= 3
    for bad in ("None", "nan", "null"):
        assert bad not in text


def test_user_and_llm_text_is_escaped(fake_api):  # P4-27
    fake_api["reply"] = response(
        [rec(1, name="<script>alert(1)</script>", explanation="Costs $5 and *bold*")],
        notes=['Showing results for BTM (you typed "<b>btm</b>").'],
    )
    at = submit(start())
    text = all_text(at)
    assert "<script>" not in text and "\\<script\\>" in text
    assert "\\$5" in text and "\\*bold\\*" in text


def test_relaxed_and_top_up_cards_are_marked(fake_api):
    fake_api["reply"] = response([rec(1), rec(2, exact_match=False, ai_generated=False)])
    text = all_text(submit(start()))
    assert "Close match" in text and "Exact match" in text
    assert "AI explanation unavailable for this pick" in text


def test_results_persist_until_next_search(fake_api):  # P4-31
    at = submit(start())
    at.run()  # an unrelated rerun keeps the results
    assert "Place 1" in all_text(at)
    fake_api["reply"] = response([rec(1, name="Other Place")])
    submit(at)
    text = all_text(at)
    assert "Other Place" in text and "Place 2" not in text


def md_unescape(text):
    return text.replace("\\", "")


# --- Formatting --------------------------------------------------------------------


@pytest.mark.parametrize(
    "rating, votes, is_new, expected",
    [(4.4, 2310, False, "4.4★ (2,310 votes)"), (4.0, 1, False, "4.0★ (1 vote)"), (3.9, 0, False, "3.9★"),
     (None, 0, True, "New, not yet rated"), (None, 0, False, "Not available"), (float("nan"), 0, False, "Not available")],
)
def test_format_rating(rating, votes, is_new, expected):
    assert format_rating(rating, votes, is_new) == expected


def test_format_cost_and_cuisines():
    assert format_cost(1200) == "₹1,200 for two"
    assert format_cost(None) == "Not available"
    assert format_cuisines(["Italian", "Pizza"]) == "Italian, Pizza"
    assert format_cuisines([]) == "Not available" and format_cuisines(None) == "Not available"


def test_budget_labels():
    bands = META["budget_bands"]
    assert budget_label("low", bands) == "Low (up to ₹500)"
    assert budget_label("medium", bands) == "Medium (₹501–₹1,500)"
    assert budget_label("high", bands) == "High (over ₹1,500)"
    assert budget_label("any", bands) == "Any budget"
    assert budget_label("low", None) == "Low"


def test_md_escape():
    assert md_escape("McDonald's *Best* $5 [link](x)") == "McDonald\\'s \\*Best\\* \\$5 \\[link\\]\\(x\\)"
    assert md_escape(None) == ""
    assert md_escape("a\n\nb") == "a b"


def test_query_summary():
    q = {"location": "Indiranagar", "budget": "medium", "cuisines": ["Italian"], "min_rating": 4.0, "extras": "quiet"}
    assert query_summary(q, "Bangalore") == 'Indiranagar · Medium budget · Italian · rated 4.0+ · "quiet"'
    assert query_summary({"location": "Bangalore"}, "Bangalore") == "Bangalore · any cuisine"


# --- API client --------------------------------------------------------------------


def _mock_transport(monkeypatch, handler):
    real = httpx.request

    def fake_request(method, url, **kwargs):
        kwargs.pop("timeout", None)
        with httpx.Client(transport=httpx.MockTransport(handler)) as c:
            return c.request(method, url, **kwargs)

    monkeypatch.setattr(api_client.httpx, "request", fake_request)
    return real


def test_client_maps_422_issues(monkeypatch):
    body = {"code": "invalid_preferences", "message": "Unknown location", "request_id": "rid",
            "issues": [{"field": "location", "message": "Unknown location", "suggestions": ["BTM"]}]}
    _mock_transport(monkeypatch, lambda req: httpx.Response(422, json=body))
    with pytest.raises(ApiError) as e:
        api_client.recommend({"location": "x"})
    assert e.value.kind == "invalid" and e.value.issues[0].suggestions == ["BTM"] and e.value.request_id == "rid"


def test_client_maps_500_to_generic_message(monkeypatch):
    _mock_transport(monkeypatch, lambda req: httpx.Response(500, text="Traceback ..."))
    with pytest.raises(ApiError) as e:
        api_client.get_meta()
    assert "Traceback" not in e.value.message and e.value.status == 500


def test_client_maps_connection_error(monkeypatch):
    def refuse(req):
        raise httpx.ConnectError("refused")

    _mock_transport(monkeypatch, refuse)
    with pytest.raises(ApiError) as e:
        api_client.get_meta()
    assert e.value.kind == "unreachable" and "unavailable" in e.value.message


def test_client_maps_timeout(monkeypatch):
    def slow(req):
        raise httpx.ReadTimeout("slow")

    _mock_transport(monkeypatch, slow)
    with pytest.raises(ApiError) as e:
        api_client.recommend({"location": "x"})
    assert e.value.kind == "timeout"


def test_client_returns_json_on_success(monkeypatch):
    _mock_transport(monkeypatch, lambda req: httpx.Response(200, json=META))
    assert api_client.get_meta()["city"] == "Bangalore"
