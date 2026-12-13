"""User preferences: request model and matching against the dataset (architecture.md §4.3).

Two steps:

1. `Preferences` checks shape and ranges (Pydantic). Failures raise
   `pydantic.ValidationError`, which the API maps to 422.
2. `resolve_preferences()` matches location and cuisines against the values
   that exist in the data: case-insensitive, with typo correction. Failures
   raise `PreferenceError` carrying suggestions, also mapped to 422. On success
   it returns `ResolvedPreferences` plus user-facing notes about any correction.

Matching rules (edge cases P2-02 to P2-15):
- Location: exact (ignoring case and extra spaces) → the city's own name means
  "anywhere in the city" → another known city is rejected ("we only cover
  Bangalore") → a query containing a known location's words is matched to it
  ("HSR Layout" → HSR) → a close typo is corrected ("Indranagar" →
  Indiranagar) → otherwise rejected with suggestions. Two equally good matches
  are rejected rather than guessed.
- Cuisine: exact → a word that appears in several cuisines expands to all of
  them ("Indian" → North Indian, South Indian, Modern Indian) → a query
  containing a cuisine's words is matched to it ("Chinese food" → Chinese) →
  a close typo is corrected → otherwise rejected with suggestions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from rapidfuzz import fuzz, process

from app.config import get_settings

Budget = Literal["low", "medium", "high"]

MAX_CUISINES = 10
EXTRAS_MAX_CHARS = 300

FUZZY_ACCEPT_SCORE = 85  # fuzz.ratio (0-100) needed to auto-correct a typo
FUZZY_AMBIGUOUS_GAP = 3  # two accepted matches closer than this → ask, don't guess
SUGGESTION_CUTOFF = 60  # minimum score for a "did you mean" suggestion
MAX_SUGGESTIONS = 3

# Names for the whole covered city: no location filter (edge case P2-05).
CITY_ALIASES = frozenset({"bangalore", "bengaluru", "blr", "bangalore city", "bengaluru city"})

# Other cities users are likely to type; rejected with a clear message (P2-04).
OTHER_CITIES = frozenset(
    {
        "delhi", "new delhi", "ncr", "mumbai", "bombay", "chennai", "madras", "kolkata",
        "calcutta", "hyderabad", "pune", "ahmedabad", "jaipur", "gurgaon", "gurugram",
        "noida", "kochi", "cochin", "goa", "chandigarh", "lucknow", "mysore", "mysuru",
        "indore", "bhopal", "surat", "nagpur", "coimbatore", "mangalore", "mangaluru",
        "vizag", "visakhapatnam", "thiruvananthapuram", "trivandrum",
    }
)


# Words that can be ignored when a query contains a known value plus a bit more:
# "HSR Layout" → HSR, "Chinese food" → Chinese.
FILLER_WORDS = frozenset(
    {
        "layout", "road", "rd", "main", "area", "near", "in", "at", "the", "bangalore",
        "bengaluru", "food", "foods", "cuisine", "cuisines", "restaurant", "restaurants", "style",
    }
)


def normalize_text(value: str) -> str:
    """Lowercase and collapse whitespace, for matching."""
    return " ".join(value.split()).casefold()


# ---------------------------------------------------------------------------
# Step 1: request shape
# ---------------------------------------------------------------------------


class Preferences(BaseModel):
    """What the user asks for (architecture.md §4.3, §7)."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    location: str = Field(min_length=1, max_length=100)
    budget: Budget | None = None
    cuisines: list[str] = Field(default_factory=list)
    min_rating: float = Field(0.0, ge=0, le=5, allow_inf_nan=False)
    extras: str | None = Field(None, max_length=EXTRAS_MAX_CHARS)
    top_n: int = Field(default_factory=lambda: get_settings().default_top_n, ge=1, le=10)

    @field_validator("location")
    @classmethod
    def _collapse_spaces(cls, v: str) -> str:
        return " ".join(v.split())

    @field_validator("budget", mode="before")
    @classmethod
    def _budget_case_insensitive(cls, v: object) -> object:
        # "LOW" → "low"; "" → no budget. Numbers fall through and are rejected (P2-10).
        if isinstance(v, str):
            v = v.strip().lower()
            return v or None
        return v

    @field_validator("cuisines", mode="before")
    @classmethod
    def _cuisines_accept_string(cls, v: object) -> object:
        # Allow "Italian" or "Italian, Chinese" as well as a list.
        if isinstance(v, str):
            return v.split(",")
        return v

    @field_validator("cuisines")
    @classmethod
    def _clean_cuisines(cls, v: list[str]) -> list[str]:
        seen: set[str] = set()
        cleaned: list[str] = []
        for item in v:
            item = " ".join(item.split())
            key = item.casefold()
            if item and key not in seen:  # drop blanks and duplicates (P2-14)
                seen.add(key)
                cleaned.append(item)
        if len(cleaned) > MAX_CUISINES:
            raise ValueError(f"choose at most {MAX_CUISINES} cuisines")
        return cleaned

    @field_validator("extras")
    @classmethod
    def _blank_extras_is_none(cls, v: str | None) -> str | None:
        return v or None  # already stripped; whitespace-only → None (P2-21)


# ---------------------------------------------------------------------------
# Step 2: matching against the data
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreferenceIssue:
    field: str
    message: str
    suggestions: tuple[str, ...] = ()


class PreferenceError(ValueError):
    """One or more preferences don't match the data. Maps to HTTP 422."""

    def __init__(self, issues: Sequence[PreferenceIssue]) -> None:
        self.issues = tuple(issues)
        super().__init__("; ".join(issue.message for issue in self.issues))


@dataclass(frozen=True)
class ResolvedPreferences:
    """Preferences after matching: values are exactly as they appear in the data."""

    location: str | None  # display form; None = anywhere in the city
    budget: Budget | None
    cuisines: tuple[str, ...]  # display form, after expansion and correction
    min_rating: float
    extras: str | None
    top_n: int
    city: str
    notes: tuple[str, ...] = field(default=())

    @property
    def location_norm(self) -> str | None:
        return normalize_text(self.location) if self.location else None

    @property
    def cuisines_norm(self) -> frozenset[str]:
        return frozenset(normalize_text(c) for c in self.cuisines)

    @property
    def place_label(self) -> str:
        """For messages: "Indiranagar" or "Bangalore"."""
        return self.location or self.city


def resolve_preferences(
    prefs: Preferences,
    *,
    locations: Sequence[str],
    cuisines: Sequence[str],
    city: str = "Bangalore",
    popular_locations: Sequence[str] = (),
) -> ResolvedPreferences:
    """Match `prefs` against the data's locations and cuisines.

    Raises `PreferenceError` listing every problem found, so the user can fix
    them all at once.
    """
    issues: list[PreferenceIssue] = []
    notes: list[str] = []

    location: str | None = None
    try:
        location, note = _match_location(prefs.location, locations, city, popular_locations)
        if note:
            notes.append(note)
    except _Issue as e:
        issues.append(e.issue)

    resolved_cuisines: list[str] = []
    for term in prefs.cuisines:
        try:
            matched, note = _match_cuisine(term, cuisines)
        except _Issue as e:
            issues.append(e.issue)
            continue
        if note:
            notes.append(note)
        resolved_cuisines.extend(c for c in matched if c not in resolved_cuisines)

    if issues:
        raise PreferenceError(issues)

    return ResolvedPreferences(
        location=location,
        budget=prefs.budget,
        cuisines=tuple(resolved_cuisines),
        min_rating=prefs.min_rating,
        extras=prefs.extras,
        top_n=prefs.top_n,
        city=city,
        notes=tuple(notes),
    )


class _Issue(Exception):
    def __init__(self, issue: PreferenceIssue) -> None:
        self.issue = issue


def _join_or(items: Sequence[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " or " + items[-1]


def _join_and(items: Sequence[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _closest(query: str, by_norm: dict[str, str]) -> tuple[str | None, list[str]]:
    """Return (accepted match or None, ambiguous candidates) for a typo'd value."""
    scored = process.extract(query, list(by_norm), scorer=fuzz.ratio, limit=2)
    accepted = [(choice, score) for choice, score, _ in scored if score >= FUZZY_ACCEPT_SCORE]
    if not accepted:
        return None, []
    if len(accepted) == 2 and accepted[0][1] - accepted[1][1] < FUZZY_AMBIGUOUS_GAP:
        return None, [by_norm[accepted[0][0]], by_norm[accepted[1][0]]]
    return by_norm[accepted[0][0]], []


def _contained_in_query(query: str, by_norm: dict[str, str]) -> tuple[str | None, list[str]]:
    """Known values whose words all appear in the query: "HSR Layout" → HSR.

    Checked before typo correction, which would otherwise turn "HSR Layout"
    into the one-letter-different "HBR Layout". The leftover words must be
    filler ("layout", "food"...), so "Koramangala 9th Block" is not quietly
    read as "Koramangala". Prefers the longest such value; a tie between
    equally long values is ambiguous.
    """
    words = set(query.split())
    found = [
        (norm, len(norm.split()))
        for norm in by_norm
        if set(norm.split()) <= words and words - set(norm.split()) <= FILLER_WORDS
    ]
    if not found:
        return None, []
    longest = max(n for _, n in found)
    best = sorted(norm for norm, n in found if n == longest)
    if len(best) == 1:
        return by_norm[best[0]], []
    return None, [by_norm[n] for n in best]


def _suggestions(query: str, by_norm: dict[str, str]) -> tuple[str, ...]:
    scored = process.extract(
        query, list(by_norm), scorer=fuzz.WRatio, limit=MAX_SUGGESTIONS, score_cutoff=SUGGESTION_CUTOFF
    )
    return tuple(by_norm[choice] for choice, _, _ in scored)


def _match_location(
    raw: str, locations: Sequence[str], city: str, popular: Sequence[str]
) -> tuple[str | None, str | None]:
    query = normalize_text(raw)
    by_norm = {normalize_text(loc): loc for loc in locations}

    if query in by_norm:
        return by_norm[query], None

    if query in CITY_ALIASES or query == normalize_text(city):
        return None, f"Showing restaurants from all over {city}."

    if query in OTHER_CITIES:
        examples = list(popular[:MAX_SUGGESTIONS])
        hint = f" Choose a {city} neighbourhood, such as {_join_or(examples)}." if examples else ""
        raise _Issue(
            PreferenceIssue("location", f'We currently only cover {city}, not "{raw}".{hint}', tuple(examples))
        )

    match, ambiguous = _contained_in_query(query, by_norm)
    if not match and not ambiguous:
        match, ambiguous = _closest(query, by_norm)
    if match:
        return match, f'Showing results for {match} (you typed "{raw}").'
    if ambiguous:
        raise _Issue(
            PreferenceIssue(
                "location", f'"{raw}" could mean {_join_or(ambiguous)}. Please pick one.', tuple(ambiguous)
            )
        )
    suggestions = _suggestions(query, by_norm)
    hint = f" Did you mean {_join_or(suggestions)}?" if suggestions else ""
    raise _Issue(
        PreferenceIssue("location", f'Unknown location "{raw}". We cover {city} neighbourhoods only.{hint}', suggestions)
    )


def _match_cuisine(raw: str, cuisines: Sequence[str]) -> tuple[list[str], str | None]:
    query = normalize_text(raw)
    by_norm = {normalize_text(c): c for c in cuisines}

    if query in by_norm:
        return [by_norm[query]], None

    # A word (or words) that appears in several cuisines: "Indian" → all Indian ones (P2-35).
    words = set(query.split())
    group = [display for norm, display in by_norm.items() if words <= set(norm.split())]
    if len(group) == 1:
        return group, f'Showing {group[0]} for "{raw}".'
    if group:
        return group, f'"{raw}" includes {_join_and(group)}.'

    match, ambiguous = _contained_in_query(query, by_norm)  # "Chinese food" → Chinese
    if not match and not ambiguous:
        match, ambiguous = _closest(query, by_norm)
    if match:
        return [match], f'Showing {match} (you typed "{raw}").'
    if ambiguous:
        raise _Issue(
            PreferenceIssue(
                "cuisines", f'"{raw}" could mean {_join_or(ambiguous)}. Please pick one.', tuple(ambiguous)
            )
        )
    suggestions = _suggestions(query, by_norm)
    hint = f" Did you mean {_join_or(suggestions)}?" if suggestions else ""
    raise _Issue(PreferenceIssue("cuisines", f'Unknown cuisine "{raw}".{hint}', suggestions))
