"""Preferences validation and matching (edge cases P2-01 to P2-27)."""

import pytest
from pydantic import ValidationError

from app.models.request import (
    EXTRAS_MAX_CHARS,
    MAX_CUISINES,
    PreferenceError,
    Preferences,
    resolve_preferences,
)

LOCATIONS = [
    "BTM", "HBR Layout", "HSR", "Indiranagar", "JP Nagar", "Jayanagar", "Koramangala",
    "Koramangala 4th Block", "Koramangala 5th Block", "St. Marks Road", "Whitefield",
]
CUISINES = [
    "Afghan", "Afghani", "Chinese", "Fast Food", "Italian", "Modern Indian", "North Indian",
    "Pizza", "South Indian", "Street Food",
]


def resolve(**kwargs):
    return resolve_preferences(
        Preferences(**kwargs),
        locations=LOCATIONS,
        cuisines=CUISINES,
        city="Bangalore",
        popular_locations=["Whitefield", "BTM", "HSR"],
    )


def issue(exc_info):
    return exc_info.value.issues[0]


# --- Step 1: shape and ranges ---------------------------------------------


def test_minimal_request_uses_defaults():
    p = Preferences(location="Indiranagar")
    assert (p.budget, p.cuisines, p.min_rating, p.extras, p.top_n) == (None, [], 0.0, None, 5)


@pytest.mark.parametrize("location", [None, "", "   "])
def test_location_required(location):  # P2-01
    with pytest.raises(ValidationError):
        Preferences(location=location)


def test_location_whitespace_trimmed_and_collapsed():  # P2-06
    assert Preferences(location="  Koramangala   5th  Block ").location == "Koramangala 5th Block"


@pytest.mark.parametrize("raw, expected", [("LOW", "low"), (" Medium ", "medium"), ("", None), (None, None)])
def test_budget_case_insensitive(raw, expected):  # P2-08, P2-09
    assert Preferences(location="x", budget=raw).budget == expected


@pytest.mark.parametrize("raw", ["cheap", 800, "very high"])
def test_budget_invalid_rejected(raw):  # P2-09, P2-10
    with pytest.raises(ValidationError):
        Preferences(location="x", budget=raw)


def test_cuisines_deduplicated_and_blanks_dropped():  # P2-14
    p = Preferences(location="x", cuisines=["Italian", " italian ", "", "Chinese"])
    assert p.cuisines == ["Italian", "Chinese"]


def test_cuisines_accepts_comma_string():
    assert Preferences(location="x", cuisines="Italian, Chinese").cuisines == ["Italian", "Chinese"]


def test_too_many_cuisines_rejected():  # P2-15
    with pytest.raises(ValidationError):
        Preferences(location="x", cuisines=[f"c{i}" for i in range(MAX_CUISINES + 1)])


@pytest.mark.parametrize("rating", [-0.1, 5.1, "abc", float("nan")])
def test_min_rating_out_of_range_rejected(rating):  # P2-18
    with pytest.raises(ValidationError):
        Preferences(location="x", min_rating=rating)


def test_min_rating_string_coerced():  # P2-19
    assert Preferences(location="x", min_rating="4").min_rating == 4.0


@pytest.mark.parametrize("top_n", [0, -1, 11])
def test_top_n_out_of_range_rejected(top_n):  # P2-20
    with pytest.raises(ValidationError):
        Preferences(location="x", top_n=top_n)


@pytest.mark.parametrize("extras", ["", "   ", None])
def test_blank_extras_is_none(extras):  # P2-21
    assert Preferences(location="x", extras=extras).extras is None


def test_extras_too_long_rejected():  # P2-22
    with pytest.raises(ValidationError):
        Preferences(location="x", extras="a" * (EXTRAS_MAX_CHARS + 1))
    assert len(Preferences(location="x", extras="a" * EXTRAS_MAX_CHARS).extras) == EXTRAS_MAX_CHARS


@pytest.mark.parametrize("extras", ["family-friendly 👨‍👩‍👧", "ಮನೆ ಊಟ, घर जैसा खाना", "<script>alert(1)</script>"])
def test_extras_any_text_passed_through(extras):  # P2-23, P2-24 (escaping happens at display)
    assert Preferences(location="x", extras=extras).extras == extras


def test_unknown_fields_ignored():  # P2-26
    p = Preferences.model_validate({"location": "x", "colour": "blue"})
    assert not hasattr(p, "colour")


# --- Step 2: location matching --------------------------------------------


def test_exact_location_any_case():  # P2-02
    r = resolve(location="indiranagar")
    assert r.location == "Indiranagar" and r.notes == ()


def test_location_typo_corrected_with_note():  # P2-03
    r = resolve(location="Indranagar")
    assert r.location == "Indiranagar"
    assert "Indranagar" in r.notes[0]


def test_location_with_filler_word_matched():
    assert resolve(location="HSR Layout").location == "HSR"
    assert resolve(location="St Marks Road").location == "St. Marks Road"


def test_one_letter_different_location_is_not_confused():
    # "HSR Layout" must not be "corrected" to the real, different "HBR Layout".
    assert resolve(location="HBR Layout").location == "HBR Layout"
    assert resolve(location="hsr layout").location == "HSR"


def test_location_unknown_gives_suggestions():  # P2-03
    with pytest.raises(PreferenceError) as e:
        resolve(location="Indiranagr West Zone")
    assert issue(e).field == "location"
    assert "Indiranagar" in issue(e).suggestions


def test_other_city_rejected_with_supported_areas():  # P2-04
    with pytest.raises(PreferenceError) as e:
        resolve(location="Delhi")
    assert "only cover Bangalore" in issue(e).message
    assert issue(e).suggestions == ("Whitefield", "BTM", "HSR")


@pytest.mark.parametrize("city", ["Bangalore", "bengaluru", "BLR"])
def test_city_name_means_anywhere(city):  # P2-05
    r = resolve(location=city)
    assert r.location is None and r.location_norm is None
    assert r.place_label == "Bangalore"
    assert "all over Bangalore" in r.notes[0]


def test_ambiguous_location_not_guessed():  # P2-07
    with pytest.raises(PreferenceError) as e:
        resolve(location="Koramangala 9th Block")
    assert set(issue(e).suggestions) == {"Koramangala 4th Block", "Koramangala 5th Block"}


# --- Step 2: cuisine matching ---------------------------------------------


def test_no_cuisines_means_any():  # P2-11
    assert resolve(location="BTM").cuisines == ()


def test_cuisine_exact_any_case():
    assert resolve(location="BTM", cuisines=["italian"]).cuisines == ("Italian",)


def test_unknown_cuisine_rejected_with_suggestions():  # P2-12
    with pytest.raises(PreferenceError) as e:
        resolve(location="BTM", cuisines=["Martian"])
    assert issue(e).field == "cuisines"


def test_cuisine_typo_corrected():  # P2-13
    r = resolve(location="BTM", cuisines=["Chineese", "pizzas"])
    assert r.cuisines == ("Chinese", "Pizza")
    assert len(r.notes) == 2


def test_partial_word_expands_to_all_matching_cuisines():  # P2-35
    r = resolve(location="BTM", cuisines=["Indian"])
    assert set(r.cuisines) == {"Modern Indian", "North Indian", "South Indian"}
    assert '"Indian" includes' in r.notes[0]


def test_cuisine_with_filler_word():
    assert resolve(location="BTM", cuisines=["Chinese food"]).cuisines == ("Chinese",)


def test_close_but_distinct_cuisines():
    assert resolve(location="BTM", cuisines=["Afghani"]).cuisines == ("Afghani",)
    assert resolve(location="BTM", cuisines=["afgan"]).cuisines == ("Afghan",)


def test_expanded_cuisines_not_duplicated():
    r = resolve(location="BTM", cuisines=["Indian", "North Indian"])
    assert sorted(r.cuisines) == ["Modern Indian", "North Indian", "South Indian"]


def test_all_problems_reported_together():
    with pytest.raises(PreferenceError) as e:
        resolve(location="Atlantis", cuisines=["Martian", "Italian", "Plutonian"])
    assert [i.field for i in e.value.issues] == ["location", "cuisines", "cuisines"]
