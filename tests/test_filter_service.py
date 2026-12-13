"""Filtering, pre-ranking and relaxation on small synthetic data (edge cases P2-30 to P2-57)."""

import pandas as pd
import pytest

from app.services.filter_service import (
    Criteria,
    match_mask,
    prerank_score,
    rank,
    select_candidates,
)
from tests.helpers import frame, resolve, restaurant as r


def names(result) -> list[str]:
    return result.candidates["name"].tolist()


def select(df, k=25, **prefs):
    return select_candidates(df, resolve(df, **prefs), candidate_k=k)


# --- Hard filters ----------------------------------------------------------


@pytest.fixture
def mixed():
    return frame(
        r("Pasta Place", cuisines=("Italian",), cost=1200, rating=4.4),
        r("Dragon Wok", cuisines=("Chinese",), cost=400, rating=4.1),
        r("Fusion Hub", cuisines=("Chinese", "Italian"), cost=900, rating=3.6),
        r("Curry House", cuisines=("North Indian",), cost=300, rating=4.6),
        r("Brand New", cuisines=("Italian",), cost=1000, rating=None, is_new=True),
        r("No Price", cuisines=("Italian",), cost=None, rating=4.2),
        r("Far Away", location="Whitefield", cuisines=("Italian",), cost=1200, rating=4.9),
    )


def test_location_filter(mixed):
    result = select(mixed, location="Whitefield", top_n=1)
    assert names(result) == ["Far Away"]


def test_budget_filter_excludes_missing_cost(mixed):  # P2-37
    result = select(mixed, location="Indiranagar", budget="medium", top_n=1)
    assert set(names(result)) == {"Pasta Place", "Fusion Hub", "Brand New"}


def test_cuisine_any_of(mixed):  # P2-34
    result = select(mixed, location="Indiranagar", cuisines=["Chinese"], top_n=1)
    assert set(names(result)) == {"Dragon Wok", "Fusion Hub"}


def test_min_rating_excludes_unrated_and_new(mixed):  # P2-36, P2-38
    result = select(mixed, location="Indiranagar", min_rating=4.0, top_n=1)
    assert "Brand New" not in names(result)
    assert set(names(result)) == {"Pasta Place", "Dragon Wok", "Curry House", "No Price"}


def test_min_rating_zero_includes_unrated(mixed):  # P2-16
    result = select(mixed, location="Indiranagar", top_n=1)
    assert "Brand New" in names(result)
    assert names(result)[-1] == "Brand New"  # unrated sorts last


def test_rating_boundary_is_inclusive():  # P2-39
    df = frame(r("Exactly Four", rating=4.0), r("Just Below", rating=3.9))
    mask = match_mask(df, Criteria(None, None, None, 4.0))
    assert mask.tolist() == [True, False]


def test_all_filters_combined(mixed):
    result = select(mixed, location="Indiranagar", budget="medium", cuisines=["Italian"], min_rating=4.0, top_n=1)
    assert names(result) == ["Pasta Place"]
    assert not result.relaxed


# --- Pre-ranking -----------------------------------------------------------


def test_top_k_by_score():  # P2-30
    df = frame(*[r(f"R{i}", rating=3.0 + i * 0.1, votes=100) for i in range(15)])
    result = select(df, k=5, location="Indiranagar", top_n=3)
    assert result.total_matches == 15
    assert names(result) == ["R14", "R13", "R12", "R11", "R10"]


def test_k_larger_than_matches_returns_all():  # P2-44
    df = frame(r("A"), r("B"), r("C"))
    assert len(select(df, k=25, location="Indiranagar", top_n=3).candidates) == 3


def test_few_votes_do_not_beat_many_votes():  # P2-41
    df = frame(r("Hyped", rating=5.0, votes=3), r("Proven", rating=4.5, votes=10_000))
    assert names(select(df, location="Indiranagar", top_n=2)) == ["Proven", "Hyped"]


def test_zero_votes_falls_back_to_rating():  # P2-42
    df = frame(r("Low", rating=3.5, votes=0), r("High", rating=4.5, votes=0))
    scores = prerank_score(df)
    assert scores.notna().all()
    assert names(select(df, location="Indiranagar", top_n=2)) == ["High", "Low"]


def test_identical_ratings_no_nan():  # P2-43
    df = frame(r("A", rating=4.0, votes=10), r("B", rating=4.0, votes=500))
    assert prerank_score(df).notna().all()
    assert names(select(df, location="Indiranagar", top_n=2)) == ["B", "A"]


def test_ties_broken_by_votes_then_name():  # P2-40
    df = frame(r("Zeta", rating=4.0, votes=50), r("Alpha", rating=4.0, votes=50), r("Mid", rating=4.0, votes=50))
    first = names(select(df, location="Indiranagar", top_n=3))
    assert first == ["Alpha", "Mid", "Zeta"]
    # Same result regardless of input order.
    shuffled = df.sample(frac=1, random_state=7).reset_index(drop=True)
    assert names(select(shuffled, location="Indiranagar", top_n=3)) == first


def test_score_independent_of_other_rows():
    a = frame(r("A", rating=4.2, votes=300))
    b = frame(r("A", rating=4.2, votes=300), r("B", rating=2.0, votes=1))
    assert prerank_score(a).iloc[0] == pytest.approx(prerank_score(b).iloc[0])


# --- Relaxation ------------------------------------------------------------


def test_exactly_top_n_matches_no_relaxation():  # P2-31
    df = frame(r("A", rating=4.5), r("B", rating=4.5), r("C", rating=3.2))
    result = select(df, location="Indiranagar", min_rating=4.5, top_n=2)
    assert not result.relaxed and result.notes == []
    assert names(result) == ["A", "B"]


def test_rating_step_alone_is_enough():  # P2-50
    df = frame(r("A", rating=4.5), r("B", rating=4.1), r("C", rating=3.2))
    result = select(df, location="Indiranagar", min_rating=4.5, top_n=2)
    assert [x.code for x in result.relaxations] == ["rating"]
    assert result.criteria.min_rating == 4.0
    assert result.notes == ["We lowered the minimum rating from 4.5 to 4.0 to find more options."]
    assert names(result) == ["A", "B"]


def test_rating_not_lowered_below_floor():
    df = frame(r("A", rating=3.0), r("B", rating=2.5))
    result = select(df, location="Indiranagar", min_rating=3.3, top_n=2)
    assert result.criteria.min_rating == 3.0
    assert names(result) == ["A"]


def test_rating_step_skipped_at_or_below_floor():  # P2-51
    df = frame(r("A", rating=2.9), r("B", rating=3.5, cuisines=("Chinese",)))
    result = select(df, location="Indiranagar", min_rating=3.0, cuisines=["Chinese"], top_n=2)
    assert "rating" not in [x.code for x in result.relaxations]


def test_cuisine_step_skipped_when_no_cuisine():  # P2-52
    df = frame(r("A", rating=4.5, cost=300), r("B", rating=4.5, cost=1000))
    result = select(df, location="Indiranagar", min_rating=3.0, budget="low", top_n=2)
    assert [x.code for x in result.relaxations] == ["budget"]


def test_budget_step_skipped_when_no_budget():  # P2-53
    df = frame(r("A", rating=4.5, cuisines=("Chinese",)))
    result = select(df, location="Indiranagar", cuisines=["Chinese"], top_n=3)
    assert [x.code for x in result.relaxations] == ["cuisine"]


def test_steps_run_in_order_and_accumulate():
    df = frame(
        r("Exact", cuisines=("Italian",), cost=1000, rating=4.6),
        r("Rating Relaxed", cuisines=("Italian",), cost=1000, rating=4.2),
        r("Cuisine Relaxed", cuisines=("Chinese",), cost=1000, rating=4.3),
        r("Budget Relaxed", cuisines=("Chinese",), cost=2000, rating=4.8),
    )
    result = select(df, location="Indiranagar", budget="medium", cuisines=["Italian"], min_rating=4.5, top_n=4)
    assert [x.code for x in result.relaxations] == ["rating", "cuisine", "budget"]
    # Exact matches first, then each relaxation tier in order (P2-57),
    # even though "Budget Relaxed" has the highest rating.
    assert names(result) == ["Exact", "Rating Relaxed", "Cuisine Relaxed", "Budget Relaxed"]
    assert result.candidates["match_tier"].tolist() == [0, 1, 2, 3]
    assert len(result.notes) == 3


def test_no_note_for_a_step_no_candidate_relies_on():
    # Lowering the rating to 4.0 adds nothing (no 4.0-4.4 Italian), so only
    # the cuisine step changes results, and only its note appears.
    df = frame(
        r("Exact", cuisines=("Italian",), rating=4.6),
        r("Other Cuisine", cuisines=("Chinese",), rating=4.7),
    )
    result = select(df, location="Indiranagar", cuisines=["Italian"], min_rating=4.5, top_n=2)
    assert [x.code for x in result.relaxations] == ["rating", "cuisine"]
    assert result.notes == ["Not enough Italian restaurants matched, so we also included other cuisines."]


@pytest.mark.parametrize(
    "budget, included",
    [
        ("low", {"low", "medium"}),
        ("medium", {"low", "medium", "high"}),
        ("high", {"medium", "high"}),
    ],
)
def test_budget_widening(budget, included):  # P2-54
    df = frame(r("L", cost=300), r("M", cost=1000), r("H", cost=2000))
    result = select(df, location="Indiranagar", budget=budget, top_n=3)
    assert set(result.candidates["budget_band"]) == included


def test_location_never_relaxed():  # P2-56
    df = frame(r("Here", rating=3.1), *[r(f"There {i}", location="Whitefield", rating=4.9) for i in range(5)])
    result = select(df, location="Indiranagar", min_rating=4.5, cuisines=["North Indian"], budget="high", top_n=5)
    assert set(result.candidates["location"]) <= {"Indiranagar"}
    assert result.criteria.location_norm == "indiranagar"


def test_fewer_than_top_n_returns_what_exists_with_note():  # P2-32
    df = frame(r("Only One", rating=4.5))
    result = select(df, location="Indiranagar", top_n=3)
    assert names(result) == ["Only One"]
    assert result.notes[-1] == "Only 1 restaurant in Indiranagar match your preferences."


def test_zero_matches_after_all_steps():  # P2-33, P2-55
    df = frame(r("Elsewhere", location="Whitefield", cuisines=("Italian",)), r("Here", cuisines=("Chinese",)))
    df.loc[df["name"] == "Here", ["rating", "cost_for_two", "budget_band"]] = [None, None, None]
    result = select(df, location="Indiranagar", min_rating=4.5, cuisines=["Chinese"], budget="low", top_n=3)
    assert result.is_empty and result.total_matches == 0
    assert [x.code for x in result.relaxations] == ["rating", "cuisine", "budget"]
    assert result.notes == [
        "No restaurants in Indiranagar match your preferences, even after lowering the minimum "
        "rating to 4.0, including other cuisines and widening the budget. Try fewer filters."
    ]


def test_zero_matches_with_nothing_to_relax():
    df = frame(r("Unrated", rating=None))
    result = select(df, location="Indiranagar", min_rating=2.0, top_n=1)
    assert result.is_empty
    assert result.notes == ["No restaurants in Indiranagar match your preferences. Try fewer filters."]


def test_whole_city_search():  # P2-05
    df = frame(r("A", location="Indiranagar"), r("B", location="Whitefield"))
    result = select_candidates(
        df,
        resolve(df, location="Bangalore"),
        candidate_k=25,
    )
    assert set(names(result)) == {"A", "B"}


def test_input_frame_not_modified(mixed):
    before = mixed.copy(deep=True)
    select(mixed, location="Indiranagar", min_rating=4.5, cuisines=["Italian"], top_n=5)
    pd.testing.assert_frame_equal(mixed, before)


def test_rank_adds_columns_and_sorts():
    df = frame(r("B", rating=3.0), r("A", rating=4.0))
    ranked = rank(df)
    assert ranked["name"].tolist() == ["A", "B"]
    assert {"score", "match_tier"} <= set(ranked.columns)
