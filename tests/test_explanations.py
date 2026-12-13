"""Templated fallback explanations (edge cases P2-60, P2-61)."""

import numpy as np
import pandas as pd
import pytest

from app.services.explanations import fallback_explanation, format_rupees
from tests.helpers import frame, restaurant


def row(**kwargs) -> pd.Series:
    return frame(restaurant("X", **kwargs)).iloc[0]


def test_full_sentence():
    text = fallback_explanation(row(rating=4.4, votes=2310, cuisines=("Italian",), cost=1200), ["italian"])
    assert text == "Rated 4.4 (2,310 votes), serves Italian, about ₹1,200 for two."


def test_requested_cuisines_mentioned_first():
    text = fallback_explanation(row(cuisines=("Chinese", "Thai", "Italian")), ["Italian"])
    assert "serves Italian," in text


def test_without_requested_cuisine_shows_first_three():
    text = fallback_explanation(row(cuisines=("A", "B", "C", "D")))
    assert "serves A, B and C," in text


def test_missing_cost_dropped():  # P2-60
    text = fallback_explanation(row(cost=None))
    assert "₹" not in text and "nan" not in text.lower() and "None" not in text
    assert text.endswith("serves North Indian.")


def test_zero_votes_dropped():  # P2-60
    assert fallback_explanation(row(rating=4.0, votes=0)).startswith("Rated 4.0, ")


def test_single_vote_singular():
    assert fallback_explanation(row(rating=4.0, votes=1)).startswith("Rated 4.0 (1 vote), ")


@pytest.mark.parametrize("is_new, expected", [(True, "New, not yet rated"), (False, "Not yet rated")])
def test_unrated(is_new, expected):
    text = fallback_explanation(row(rating=None, is_new=is_new))
    assert text.startswith(expected + ", ")
    assert "votes" not in text


def test_no_cuisines():
    text = fallback_explanation(row(cuisines=()))
    assert "serves" not in text and ", ," not in text


def test_everything_missing_is_still_a_sentence():
    text = fallback_explanation({"rating": np.nan, "votes": None, "cuisines": None, "cost_for_two": pd.NA})
    assert text == "Not yet rated."


def test_works_with_plain_dict():
    data = {"rating": 3.9, "votes": 12, "cuisines": ["Cafe"], "cost_for_two": 450, "is_new": False}
    assert fallback_explanation(data) == "Rated 3.9 (12 votes), serves Cafe, about ₹450 for two."


@pytest.mark.parametrize("amount, expected", [(450, "₹450"), (1200, "₹1,200"), (12500, "₹12,500"), (999.6, "₹1,000")])
def test_rupee_format(amount, expected):  # P2-61
    assert format_rupees(amount) == expected
