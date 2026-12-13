"""Streamlit front end (architecture.md §4.9; edge cases P4-20 to P4-32).

Run (with the API already running):
    streamlit run ui/streamlit_app.py

Preferences sit in a sidebar form, so nothing is sent until the user presses
"Find restaurants". Results are kept in session state together with the search
that produced them, and are replaced on the next search.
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
    badge,
    budget_label,
    format_cost,
    format_cuisines,
    format_rating,
    md_escape,
    query_summary,
)

CITY_WIDE = "__city__"
BUDGETS = ["any", "low", "medium", "high"]

st.set_page_config(page_title="Restaurant Finder", page_icon="🍽️", layout="wide")


@st.cache_data(ttl=600, show_spinner=False)
def load_meta() -> dict[str, Any]:
    return api_client.get_meta()  # errors are raised, so they are never cached


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_error(error: ApiError) -> None:
    if error.kind == "invalid":
        st.error("Please check your preferences.")
        for issue in error.issues or []:
            text = md_escape(issue.message)
            if issue.suggestions and "did you mean" not in issue.message.lower() and "such as" not in issue.message:
                text += "  \nTry: " + ", ".join(md_escape(s) for s in issue.suggestions)
            st.warning(text)
        if not error.issues:
            st.warning(md_escape(error.message))
        return
    st.error(md_escape(error.message))
    if error.request_id:
        st.caption(f"Reference: {md_escape(error.request_id)}")


def render_card(rec: dict[str, Any], llm_used: bool) -> None:
    with st.container(border=True):
        st.markdown(f"#### {md_escape('#' + str(rec.get('rank', '')))} · {md_escape(rec.get('name') or 'Unnamed')}")

        tags = []
        if not rec.get("exact_match", True):
            tags.append(badge("Relaxed match", "orange"))
        if rec.get("is_new"):
            tags.append(badge("New", "blue"))
        place = " · ".join(md_escape(x) for x in (rec.get("location"), rec.get("rest_type")) if x)
        st.markdown(" ".join([*tags, place]).strip() or " ")

        c1, c2, c3 = st.columns([2, 1, 1])
        c1.markdown(f"**Cuisine**  \n{md_escape(format_cuisines(rec.get('cuisines')))}")
        c2.markdown(
            f"**Rating**  \n{md_escape(format_rating(rec.get('rating'), rec.get('votes'), bool(rec.get('is_new'))))}"
        )
        c3.markdown(f"**Estimated cost**  \n{md_escape(format_cost(rec.get('cost_for_two')))}")

        label = "**Why it fits**" if rec.get("ai_generated") else "**About this place**"
        st.markdown(f"{label}  \n{md_escape(rec.get('explanation') or 'No description available.')}")
        if llm_used and not rec.get("ai_generated"):
            st.caption("AI explanation unavailable for this pick; showing a standard description.")

        chips = [badge(h) for h in rec.get("match_highlights") or [] if h]
        if chips:
            st.markdown(" ".join(chips))


def render_results(response: dict[str, Any], query: dict[str, Any], city: str) -> None:
    recs = response.get("recommendations") or []
    meta = response.get("meta") or {}
    llm_used = bool(meta.get("llm_used"))

    st.caption(f"Results for: {md_escape(query_summary(query, city))}")

    for note in response.get("notes") or []:
        st.info(md_escape(note))

    if not recs:
        st.warning(
            "No restaurants matched your preferences.  \n"
            "Try a lower minimum rating, a wider budget, fewer cuisines or another neighbourhood."
        )
        return

    if not llm_used:
        st.caption("AI explanations unavailable; showing top-rated matches.")

    summary = response.get("summary")
    if summary:
        with st.container(border=True):
            st.markdown(f"**AI summary**  \n{md_escape(summary)}")

    for rec in recs:
        render_card(rec, llm_used)

    details = [f"{meta.get('candidates_considered', 0)} candidates considered"]
    if meta.get("latency_ms") is not None:
        details.append(f"{meta['latency_ms'] / 1000:.1f} s")
    if llm_used and meta.get("model"):
        details.append(f"ranked by {meta['model']}")
    st.caption(md_escape(" · ".join(details)))


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.title("🍽️ Restaurant Finder")

try:
    meta = load_meta()
except ApiError as e:
    st.error(
        "Can't load locations and cuisines, so search is unavailable right now.  \n"
        + md_escape(e.message)
    )
    st.button("Try again")  # any click reruns the script, which retries
    st.stop()

city = meta.get("city") or "Bangalore"
st.caption(f"AI-ranked restaurant picks across {md_escape(city)}, from the Zomato dataset.")

bands = meta.get("budget_bands") or {}
max_top_n = int(meta.get("max_top_n") or 10)

with st.sidebar:
    st.header("Your preferences")
    with st.form("preferences"):
        location = st.selectbox(
            "Location",
            [CITY_WIDE, *meta.get("locations", [])],
            format_func=lambda v: f"Anywhere in {city}" if v == CITY_WIDE else v,
            key="location",
        )
        budget = st.radio("Budget (for two)", BUDGETS, format_func=lambda b: budget_label(b, bands), key="budget")
        cuisines = st.multiselect(
            "Cuisine",
            meta.get("cuisines", []),
            max_selections=int(meta.get("max_cuisines") or 10),
            placeholder="Any cuisine",
            key="cuisines",
        )
        min_rating = st.slider(
            "Minimum rating", 0.0, 5.0, 0.0, 0.5, format="%.1f★", help="0 means any rating.", key="min_rating"
        )
        extras = st.text_area(
            "Anything else?",
            max_chars=int(meta.get("extras_max_chars") or 300),
            placeholder="e.g. family-friendly, quick service, rooftop seating",
            key="extras",
        )
        top_n = st.slider(
            "Number of results", 1, max_top_n, min(int(meta.get("default_top_n") or 5), max_top_n), key="top_n"
        )
        submitted = st.form_submit_button("Find restaurants", type="primary", width="stretch")

if submitted:
    query = {
        "location": city if location == CITY_WIDE else location,
        "budget": None if budget == "any" else budget,
        "cuisines": cuisines,
        "min_rating": float(min_rating),
        "extras": extras.strip() or None,
        "top_n": int(top_n),
    }
    st.session_state.pop("result", None)  # clear old results before the new search (P4-31)
    with st.spinner("Finding restaurants… the AI is ranking your shortlist."):
        try:
            st.session_state["result"] = ("ok", api_client.recommend(query), query)
        except ApiError as e:
            st.session_state["result"] = ("error", e, query)

result = st.session_state.get("result")
if result is None:
    st.info("Choose your preferences in the sidebar and press **Find restaurants**.")
elif result[0] == "error":
    render_error(result[1])
else:
    render_results(result[1], result[2], city)
