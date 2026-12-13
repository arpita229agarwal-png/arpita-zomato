"""Unit tests for ingestion/cleaning.py. IDs in comments refer to edge-case.md."""

import math

import pytest

from ingestion import cleaning as c

NAN = float("nan")


# ---------------------------------------------------------------- rating (P1-10..18)
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("4.1/5", (4.1, False)),        # P1-10
        ("4.1 /5", (4.1, False)),       # P1-11
        (" 4.1/5 ", (4.1, False)),      # P1-11
        ("NEW", (None, True)),          # P1-12
        ("new", (None, True)),          # P1-12
        ("-", (None, False)),           # P1-13
        ("", (None, False)),            # P1-13
        (None, (None, False)),          # P1-13
        (NAN, (None, False)),           # P1-13
        ("4", (4.0, False)),            # P1-14
        ("4/5", (4.0, False)),          # P1-14
        ("6.2/5", (None, False)),       # P1-15
        ("-1/5", (None, False)),        # P1-15
        ("4,1/5", (4.1, False)),        # P1-16
        (4.1, (4.1, False)),            # P1-17
        (4, (4.0, False)),              # P1-17
        ("abc", (None, False)),         # P1-18
        ("0/5", (0.0, False)),
        ("5/5", (5.0, False)),
        ("3.9999/5", (4.0, False)),     # P2-39: rounded at ingestion
    ],
)
def test_parse_rating(raw, expected):
    assert c.parse_rating(raw) == expected


# ---------------------------------------------------------------- cost (P1-20..26)
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("1,200", 1200),        # P1-20
        ("800", 800),           # P1-21
        ("", None),             # P1-22
        (None, None),           # P1-22
        (NAN, None),            # P1-22
        ("₹1,200", 1200),       # P1-23
        ("Rs. 1200", 1200),     # P1-23
        ("0", None),            # P1-24
        ("-300", None),         # P1-24
        ("60,000", 60000),      # P1-25: kept
        ("1200.0", 1200),       # P1-26
        (450, 450),
        ("abc", None),
    ],
)
def test_parse_cost(raw, expected):
    assert c.parse_cost(raw) == expected


# ---------------------------------------------------------------- budget band (P1-30..35)
@pytest.mark.parametrize(
    "cost, band",
    [(1, "low"), (500, "low"), (501, "medium"), (1500, "medium"), (1501, "high"), (None, None)],
)
def test_budget_band_boundaries(cost, band):
    assert c.budget_band(cost, 500, 1500) == band


def test_budget_band_follows_thresholds():  # P1-35
    assert c.budget_band(500, 400, 1000) == "medium"
    assert c.budget_band(1001, 400, 1000) == "high"


# ---------------------------------------------------------------- lists (P1-40..43)
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("North Indian, Chinese", ["North Indian", "Chinese"]),  # P1-40
        ("Chinese, , Thai,", ["Chinese", "Thai"]),                # P1-41
        ("Chinese, chinese", ["Chinese"]),                        # P1-42
        ("  Chinese  ,   Thai ", ["Chinese", "Thai"]),
        (None, []),                                               # P1-43
        (NAN, []),
        ("", []),
    ],
)
def test_split_list(raw, expected):
    assert c.split_list(raw) == expected


# ---------------------------------------------------------------- text & encoding (P1-45, P1-46)
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("CafÃ©", "Café"),                                                       # one level
        ("CafÃ\x83Â\x83Ã\x82Â\x83Ã\x83Â\x82Ã\x82Â©", "Café"),                     # many levels (real data)
        ("near McDonald\x92s", "near McDonald’s"),                               # Windows-1252 quote
        ("Café Mondegar", "Café Mondegar"),                                      # already fine: unchanged
        ("₹ Rs", "₹ Rs"),
        ("Truffles", "Truffles"),
    ],
)
def test_fix_encoding(raw, expected):
    assert c.fix_encoding(raw) == expected


def test_fix_encoding_non_string_passthrough():
    assert c.fix_encoding(None) is None
    assert c.fix_encoding(5) == 5


@pytest.mark.parametrize(
    "raw, expected",
    [("  Jalsa  ", "Jalsa"), ("BTM   Layout", "BTM Layout"), ("", None), ("   ", None), (None, None), (NAN, None)],
)
def test_clean_text(raw, expected):
    assert c.clean_text(raw) == expected


def test_clean_text_keeps_display_casing():
    # Title-casing would break these, so display values are only trimmed.
    for s in ("BTM", "HSR", "JP Nagar", "McDonald's"):
        assert c.clean_text(s) == s


# ---------------------------------------------------------------- yes/no, votes (P1-62, P1-63)
@pytest.mark.parametrize(
    "raw, expected",
    [("Yes", True), ("yes", True), (" YES ", True), ("No", False), (None, False), (NAN, False), (True, True)],
)
def test_parse_yes_no(raw, expected):
    assert c.parse_yes_no(raw) is expected


@pytest.mark.parametrize(
    "raw, expected", [(775, 775), ("1,203", 1203), (None, 0), (NAN, 0), ("abc", 0), (-5, 0), (12.0, 12)]
)
def test_parse_votes(raw, expected):
    assert c.parse_votes(raw) == expected


# ---------------------------------------------------------------- truncation (P1-64)
def test_truncate_words_short_text_unchanged():
    assert c.truncate_words("Pasta, Pizza", 50) == "Pasta, Pizza"


def test_truncate_words_cuts_at_boundary():
    text = "Pasta, Lunch Buffet, Masala Papad, Paneer Lajawab, Tomato Shorba"
    out = c.truncate_words(text, 30)
    assert out.endswith("…")
    assert len(out) <= 31
    assert not out[:-1].endswith((",", " "))
    assert text.startswith(out[:-1])


def test_truncate_words_missing():
    assert c.truncate_words(None, 10) is None


# ---------------------------------------------------------------- ids (P1-47, P1-48)
def test_make_id_stable_and_normalized():
    a = c.make_id("Jalsa", "942, 21st Main Road, Banashankari")
    b = c.make_id("  jalsa ", "942,  21st Main Road, BANASHANKARI")
    assert a == b
    assert a.startswith("r_") and len(a) == 14


def test_make_id_differs_for_chain_branches():
    assert c.make_id("Domino's", "Koramangala") != c.make_id("Domino's", "Indiranagar")


def test_is_missing():
    assert c.is_missing(None) and c.is_missing(NAN)
    assert not c.is_missing("") and not c.is_missing(0)
    assert math.isnan(NAN)
