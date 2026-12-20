"""Streamlit front end, "Dine AI" (architecture.md §4.9; edge cases P4-20 to P4-32).

Run (with the API already running):
    streamlit run ui/streamlit_app.py

Look and feel follow docs/stitch_dine_ai_restaurant_recommender (1)/code.html:
the colours and fonts live in .streamlit/config.toml, and the states (loading,
empty, validation error, AI unavailable, service error) are drawn below.

Preferences sit in a sidebar form, so nothing is sent until the user presses
"Get recommendations" (or a recovery button such as "Retry" or "Widen budget").
Results are kept in session state together with the search that produced them,
and are replaced on the next search.

Safety: every value from the data, the user or the LLM goes through md_escape
into Streamlit markdown. The only raw HTML is the static style sheet and the
skeleton cards below, which contain no data.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# `streamlit run ui/streamlit_app.py` puts only ui/ on the path; add the project root.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st  # noqa: E402

from ui import api_client  # noqa: E402
from ui.api_client import ApiError  # noqa: E402
from ui.formatting import (  # noqa: E402
    NOT_AVAILABLE,
    badge,
    budget_label,
    format_cost,
    format_rating,
    md_escape,
)

CITY_WIDE = "__city__"
BUDGETS = ["any", "low", "medium", "high"]
RATING_STEP = 0.5

st.set_page_config(page_title="Dine AI", page_icon=":material/restaurant_menu:", layout="wide")

# Static styling only: no user, data or LLM text is ever put in HTML.
_STYLE = """
<style>
[class*="st-key-card"] {
  background: #FFFFFF;
  border-radius: 12px;
  box-shadow: 0 8px 24px rgba(28, 25, 23, 0.06);
}
[class*="st-key-why"] { background: rgba(241, 236, 228, 0.6); border-radius: 8px; }
.stButton button[kind="primary"]:hover,
.stFormSubmitButton button[kind="primaryFormSubmit"]:hover { box-shadow: 0 0 20px rgba(200, 35, 51, 0.30); }
.dine-skeleton {
  background: #FFFFFF; border: 1px solid #DDD5CA; border-radius: 12px;
  padding: 24px; margin-bottom: 16px; animation: dine-pulse 1.5s ease-in-out infinite;
}
.dine-skeleton .row { display: flex; gap: 16px; align-items: flex-start; margin-bottom: 16px; }
.dine-skeleton .bar { background: #F1ECE4; border-radius: 6px; height: 14px; margin-bottom: 10px; }
.dine-skeleton .badge { background: #F1ECE4; border-radius: 8px; width: 40px; height: 40px; flex-shrink: 0; }
.dine-skeleton .pill { background: #F1ECE4; border-radius: 9999px; width: 96px; height: 24px; margin-left: auto; }
@keyframes dine-pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.5; } }
</style>
"""

_SKELETON_CARD = """
<div class="dine-skeleton" aria-busy="true" aria-label="Loading restaurant card">
  <div class="row">
    <div class="badge"></div>
    <div style="flex:1"><div class="bar" style="height:20px;width:176px"></div><div class="bar" style="width:240px"></div></div>
    <div class="pill"></div>
  </div>
  <div class="bar" style="width:100%"></div>
  <div class="bar" style="width:80%;margin-bottom:0"></div>
</div>
"""


@st.cache_data(ttl=600, show_spinner=False)
def load_meta() -> dict[str, Any]:
    return api_client.get_meta()  # errors are raised, so they are never cached


# ---------------------------------------------------------------------------
# Actions (button callbacks run before the script, so they may set widget state)
# ---------------------------------------------------------------------------


def _search_again() -> None:
    st.session_state["search_now"] = True


def _lower_rating() -> None:
    st.session_state["min_rating"] = max(0.0, float(st.session_state.get("min_rating", 0.0)) - RATING_STEP)
    _search_again()


def _widen_budget() -> None:
    st.session_state["budget"] = "any"
    _search_again()


def _pick_location(location: str) -> None:
    st.session_state["location"] = location
    _search_again()


def _retry(query: dict[str, Any]) -> None:
    st.session_state["retry_query"] = query


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_header(city: str) -> None:
    left, right = st.columns([5, 1], vertical_alignment="center")
    left.markdown("### :red[:material/restaurant_menu:] Dine AI")
    with right:
        st.markdown(badge(city, "red", "location_on"), text_alignment="right")


def render_service_error(title: str, message: str, button_label: str, on_click=None, args=()) -> None:
    """Centred card with a retry button (design state 5)."""
    _, middle, _ = st.columns([1, 2, 1])
    with middle, st.container(border=True, key="card_service_error", horizontal_alignment="center"):
        st.markdown("## :red[:material/error:]", text_alignment="center")
        st.markdown(f"#### {md_escape(title)}", text_alignment="center")
        st.error(md_escape(message), icon=":material/cloud_off:")
        st.button(button_label, type="primary", icon=":material/refresh:", on_click=on_click, args=args)


def render_loading(slot) -> None:
    """Skeleton cards while the AI ranks (design state 1)."""
    with slot.container():
        st.markdown(":violet[:material/auto_awesome:] Our AI is tasting the options…")
        st.html(_SKELETON_CARD * 2)


def render_error(error: ApiError, query: dict[str, Any], locations: list[str]) -> None:
    if error.kind == "invalid":  # design state 3: inline message plus "Did you mean" chips
        st.error("Please check your preferences.", icon=":material/edit_note:")
        with st.container(border=True, key="card_validation"):
            for i, issue in enumerate(error.issues or []):
                label = {"location": "Location", "cuisines": "Cuisine"}.get(issue.field, "Preferences")
                st.markdown(f"**{md_escape(label)}**")
                st.markdown(f":red[{md_escape(issue.message)}]")
                if issue.suggestions:
                    cols = st.columns(len(issue.suggestions) + 1, vertical_alignment="center")
                    cols[0].caption("Did you mean:")
                    for col, suggestion in zip(cols[1:], issue.suggestions):
                        if issue.field == "location" and suggestion in locations:
                            col.button(
                                md_escape(suggestion), key=f"suggest_{i}_{suggestion}",
                                on_click=_pick_location, args=(suggestion,),
                            )
                        else:
                            col.markdown(badge(suggestion))
            if not error.issues:
                st.markdown(f":red[{md_escape(error.message)}]")
        return

    render_service_error(
        "Couldn't load recommendations", error.message, "Retry", on_click=_retry, args=(query,)
    )
    if error.request_id:
        st.caption(f"Reference: {md_escape(error.request_id)}", text_alignment="center")


def render_card(rec: dict[str, Any], llm_used: bool) -> None:
    with st.container(border=True, key=f"card_rec_{rec.get('rank', '')}_{rec.get('id', '')}"):
        head, status = st.columns([4, 1])
        rank = md_escape("#" + str(rec.get("rank", "")))
        head.markdown(f"#### :red[{rank}] {md_escape(rec.get('name') or 'Unnamed')}")
        place = []
        if rec.get("rest_type"):
            place.append(md_escape(rec["rest_type"]))
        if rec.get("location"):
            place.append(f":material/location_on: {md_escape(rec['location'])}")
        if place:
            head.markdown(" · ".join(place))
        if rec.get("address"):
            head.caption(md_escape(rec["address"]))

        tags = [badge("Exact match", "green") if rec.get("exact_match", True) else badge("Close match", "orange")]
        if rec.get("is_new"):
            tags.append(badge("New", "blue"))
        status.markdown(" ".join(tags), text_alignment="right")

        cuisines = [c for c in rec.get("cuisines") or [] if c]
        st.markdown(" ".join(badge(c) for c in cuisines) if cuisines else f"Cuisine: {NOT_AVAILABLE}")

        rating = format_rating(rec.get("rating"), rec.get("votes"), bool(rec.get("is_new")))
        stats = st.columns(2)
        stats[0].markdown(f":orange[{md_escape(rating)}]")
        stats[1].markdown(f":material/payments: {md_escape(format_cost(rec.get('cost_for_two')))}")

        with st.container(border=True, key=f"why_{rec.get('rank', '')}_{rec.get('id', '')}"):
            tag = badge("AI", "violet", "auto_awesome") if rec.get("ai_generated") else badge("Standard")
            st.markdown(f"**Why it fits** {tag}")
            st.markdown(md_escape(rec.get("explanation") or "No description available."))
            if llm_used and not rec.get("ai_generated"):
                st.caption("AI explanation unavailable for this pick; showing a standard description.")

        chips = [badge(h, "green", "check") for h in rec.get("match_highlights") or [] if h]
        if chips:
            st.markdown(" ".join(chips))


def render_empty(query: dict[str, Any]) -> None:
    """Design state 2: empty plate, two ways to loosen the search."""
    with st.container(border=True, key="card_empty", horizontal_alignment="center"):
        st.markdown("# :gray[:material/no_meals:]", text_alignment="center")
        st.markdown("#### No restaurants match all your filters", text_alignment="center")
        st.markdown(
            ":gray[Try loosening one constraint to bring more spots into view.]", text_alignment="center"
        )
        with st.container(horizontal=True, horizontal_alignment="center"):
            st.button("Lower minimum rating", on_click=_lower_rating, disabled=not query.get("min_rating"))
            st.button("Widen budget", on_click=_widen_budget, disabled=not query.get("budget"))


def filter_chips(query: dict[str, Any], bands: dict[str, Any]) -> str:
    chips = []
    if query.get("budget"):
        chips.append(badge(budget_label(query["budget"], bands), icon="currency_rupee"))
    chips += [badge(c, icon="restaurant") for c in query.get("cuisines") or []]
    if query.get("min_rating"):
        chips.append(badge(f"{float(query['min_rating']):.1f}+", icon="star"))
    if query.get("extras"):
        chips.append(badge(f'"{query["extras"]}"', icon="chat"))
    return " ".join(chips)


def render_results(response: dict[str, Any], query: dict[str, Any], city: str, bands: dict[str, Any]) -> None:
    recs = response.get("recommendations") or []
    meta = response.get("meta") or {}
    llm_used = bool(meta.get("llm_used"))

    where = query.get("location") or city
    title = f"Top {len(recs)} {'pick' if len(recs) == 1 else 'picks'} in {where}" if recs else f"Results in {where}"
    st.markdown(f"## {md_escape(title)}")
    chips = filter_chips(query, bands)
    if chips:
        st.markdown(chips)

    # Auto-corrections ("Showing results for ... (you typed ...)") are information;
    # everything else (relaxed filters, too few matches) is a warning.
    for note in response.get("notes") or []:
        if note.startswith("Showing"):
            st.info(md_escape(note), icon=":material/info:")
        else:
            st.warning(md_escape(note), icon=":material/tune:")

    if not recs:
        render_empty(query)
        return

    if not llm_used:  # design state 4
        st.warning(
            "AI ranking is unavailable right now. Showing best matches by rating.", icon=":material/warning:"
        )

    summary = response.get("summary")
    if summary:
        with st.container(border=True, key="card_summary"):
            st.markdown(badge("AI summary", "violet", "auto_awesome"))
            st.markdown(md_escape(summary))

    for rec in recs:
        render_card(rec, llm_used)

    total = meta.get("total_matches", meta.get("candidates_considered", 0))
    details = [f"Ranked {'by AI' if llm_used else 'by rating'} from {total} {'match' if total == 1 else 'matches'}"]
    if meta.get("latency_ms") is not None:
        details.append(f"{meta['latency_ms'] / 1000:.1f}s")
    if llm_used and meta.get("model"):
        details.append(str(meta["model"]))
    st.caption(md_escape(" · ".join(details)))


def render_welcome() -> None:
    st.markdown("# Find your next favourite place to eat")
    st.markdown(":gray[Tell us what you're craving. Our AI picks and explains the best matches.]")
    st.info("Choose your preferences in the sidebar and press **Get recommendations**.", icon=":material/tune:")
    tiles = [
        ("database", "Real Zomato data", "Every pick is a real Bangalore restaurant."),
        ("auto_awesome", "AI-ranked", "An AI orders the shortlist for your tastes."),
        ("lightbulb", "Explained picks", "Each pick says why it fits."),
    ]
    for col, (icon, name, text) in zip(st.columns(3), tiles):
        with col, st.container(border=True, key=f"card_tile_{icon}"):
            st.markdown(f":red[:material/{icon}:] **{name}**")
            st.caption(text)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.html(_STYLE)

try:
    meta = load_meta()
except ApiError as e:
    render_header("Bangalore")
    # Any click reruns the script, which retries.
    render_service_error("Search is unavailable right now", f"Can't load locations and cuisines. {e.message}", "Try again")
    st.stop()

city = meta.get("city") or "Bangalore"
render_header(city)

bands = meta.get("budget_bands") or {}
locations = list(meta.get("locations", []))
max_top_n = int(meta.get("max_top_n") or 10)

with st.sidebar:
    st.header("Your preferences")
    with st.form("preferences", border=False):
        location = st.selectbox(
            "Location",
            [CITY_WIDE, *locations],
            format_func=lambda v: f"Anywhere in {city}" if v == CITY_WIDE else v,
            key="location",
        )
        budget = st.radio("Budget for two", BUDGETS, format_func=lambda b: budget_label(b, bands), key="budget")
        cuisines = st.multiselect(
            "Cuisines",
            meta.get("cuisines", []),
            max_selections=int(meta.get("max_cuisines") or 10),
            placeholder="Any cuisine",
            key="cuisines",
        )
        min_rating = st.slider(
            "Minimum rating", 0.0, 5.0, 0.0, RATING_STEP, format="%.1f+ ★", help="0 means any rating.", key="min_rating"
        )
        extras = st.text_area(
            "Anything else?",
            max_chars=int(meta.get("extras_max_chars") or 300),
            placeholder="e.g. family-friendly, quick service, rooftop seating",
            key="extras",
        )
        top_n = st.number_input(
            "Number of results", 1, max_top_n, min(int(meta.get("default_top_n") or 5), max_top_n), 1, key="top_n"
        )
        submitted = st.form_submit_button(
            "Get recommendations", type="primary", icon=":material/auto_awesome:", width="stretch", key="submit"
        )

query: dict[str, Any] | None = None
if submitted or st.session_state.pop("search_now", False):
    query = {
        "location": city if location == CITY_WIDE else location,
        "budget": None if budget == "any" else budget,
        "cuisines": cuisines,
        "min_rating": float(min_rating),
        "extras": extras.strip() or None,
        "top_n": int(top_n),
    }
elif st.session_state.get("retry_query"):
    query = st.session_state.pop("retry_query")

# The page body sits in one slot that is emptied while the AI works, so the
# skeletons (in their own slot above it) never show next to the previous page.
loading = st.empty()
body = st.empty()
if query is not None:
    st.session_state.pop("result", None)  # clear old results before the new search (P4-31)
    body.empty()
    render_loading(loading)
    try:
        st.session_state["result"] = ("ok", api_client.recommend(query), query)
    except ApiError as e:
        st.session_state["result"] = ("error", e, query)
    loading.empty()

result = st.session_state.get("result")
with body.container():
    if result is None:
        render_welcome()
    elif result[0] == "error":
        render_error(result[1], result[2], locations)
    else:
        render_results(result[1], result[2], city, bands)
