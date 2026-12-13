"""Automated checks for the LLM evaluation (implementation-plan Phase 5, architecture.md §11).

Pure functions with no API calls, so they are unit-tested in tests/test_eval_checks.py.
`run_eval.py` feeds them one case's response, the candidates the model saw and the
model's raw output.

What is checked, per AI-written explanation:
- mentions_preference: names at least one stated preference (location, a
  requested cuisine, budget/price, rating, or a word from the user's extras).
- contradictions: a rating, price or cuisine that disagrees with the dataset row.
- unsupported_claims: ambience, service-speed or similar claims the data can't
  support, stated as fact (no hedge such as "may" or "likely" in the sentence).

Plus, per case: grounding of the raw model output (every id is a candidate, no
repeats), the summary's numbers, expected status/results/relaxation, forbidden
text for adversarial cases, English-only output, and whether a soft preference
moved matching restaurants up (reported, not a gate).

The checks are deliberately simple and literal. False alarms are expected now
and then; failures are listed in the report for a person to review (P5-21).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

# --- Vocabulary -------------------------------------------------------------------

# Cuisine labels that are really dish or venue words ("pizza", "cafe", "desserts").
# Explanations use them loosely (from dish_liked or rest_type), so they are not
# treated as cuisine claims.
GENERIC_CUISINES = frozenset(
    c.casefold()
    for c in (
        "Bakery", "Bar Food", "BBQ", "Beverages", "Biryani", "Bubble Tea", "Burger", "Cafe", "Charcoal Chicken",
        "Coffee", "Desserts", "Drinks Only", "Fast Food", "Finger Food", "Grill", "Healthy Food", "Hot dogs",
        "Ice Cream", "Juices", "Kebab", "Mithai", "Momos", "Paan", "Pizza", "Raw Meats", "Roast Chicken", "Rolls",
        "Salad", "Sandwich", "Seafood", "Steak", "Street Food", "Sushi", "Tea", "Vegan", "Wraps",
    )
)

BUDGET_TERMS = ("budget", "₹", "price", "afford", "value", "cheap", "inexpensive", "pocket", "cost", "for two",
                "splurge", "premium", "economical", "wallet", "rs.", "rupee")
RATING_TERMS = ("★", "rated", "rating", "stars", "star ")

# Claims the dataset has no field for. Allowed only with a hedge in the same sentence.
UNSUPPORTED_PATTERNS = (
    r"\bcos?y\b", r"\bquiet\b", r"\bpeaceful\b", r"\bcalm\b", r"\bserene\b", r"\blively\b", r"\bvibrant\b",
    r"\bbuzzing\b", r"\bbustling\b", r"\bambien[ct]e\b", r"\batmosphere\b", r"\bdecor\b", r"\bviews?\b", r"\brooftop\b",
    r"\boutdoor seating\b", r"\bspacious\b", r"\bplay area\b", r"\bkid friendly menu\b", r"\bfast service\b",
    r"\bquick service\b", r"\bspeedy\b", r"\bprompt service\b", r"\bfriendly staff\b", r"\bgreat service\b",
    r"\bpopular with families\b", r"\bhygien", r"\bclean\b", r"\bintimate\b", r"\bcandle",
)
HEDGES = (
    r"\bmay\b", r"\bmight\b", r"\bcould\b", r"\blikely\b", r"\bprobably\b", r"\bpossibly\b", r"\bperhaps\b",
    r"\bsuggests?\b", r"\binfer", r"\bshould\b", r"\btypically\b", r"\btends?\b", r"\boften\b", r"\busually\b",
    r"\bexpect\b", r"\bpresumably\b", r"\bseems?\b", r"\bdata (?:does(?:n't| not)|has no|lacks)\b",
    r"\bnot (?:listed|specified|covered|confirmed|mentioned|indicated|shown)\b",
    r"\b(?:is|are)n't (?:listed|specified|covered|confirmed|mentioned|indicated|shown|clear)\b", r"\bno (?:information|data|details)\b",
    r"\bcan(?:'t|not) confirm\b", r"\bunclear\b", r"\bunknown\b", r"\byou (?:asked|want|wanted|mentioned|requested|'re looking)",
    r"\byour (?:request|preference|wish)", r"\bif you\b", r"\bfor (?:a|your) (?:quick|quiet|cozy|romantic)",
)
_UNSUPPORTED = [re.compile(p, re.I) for p in UNSUPPORTED_PATTERNS]
_HYPHEN = re.compile(r"[-\u2010-\u2015\u2212]")  # the model writes "fast‑service" with U+2011
# "fits your quick-service need": the user's own words echoed back, not a claim.
_ECHO = re.compile(r"\byour\b[^.!?;]{0,40}$", re.I)
_HEDGE = re.compile("|".join(HEDGES), re.I)

_RATING_AFTER = re.compile(r"(?<![\d.])([0-5]\.\d)(?!\d)\s*(?:★|/\s*5\b|-?\s*stars?\b|\s*rating\b)", re.I)
_RATING_BEFORE = re.compile(r"\b(?:rated|rating(?:\s+of)?)\s*(?:of\s*)?(?:about\s*|around\s*)?([0-5]\.\d)(?!\d)", re.I)
_PRICE = re.compile(r"(?:₹|\bRs\.?\s?|\bINR\s?)\s?(\d[\d,]*)", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_STOPWORDS = frozenset(
    "about after again also and any are been before being both but can could does doing each even every few "
    "from have having here into just like more most much near need only other over really should some such "
    "than that their them then there these they this those through very want what when where which while "
    "with would your place places food something somewhere looking please good great nice".split()
)


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[\u2010-\u2015\u2212]", "-", str(text)).split()).casefold()


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


# --- Case inputs ----------------------------------------------------------------------


@dataclass(frozen=True)
class PrefContext:
    """What the user asked for, after matching (from ResolvedPreferences)."""

    location: str | None
    budget: str | None
    cuisines: tuple[str, ...]
    min_rating: float
    extras: str | None
    budget_bands: Mapping[str, Sequence[int | None]]
    keywords: tuple[str, ...] = ()  # case-specific words that count as addressing the extras

    def allowed_ratings(self) -> set[float]:
        """Thresholds an explanation may quote: the minimum and its relaxed values."""
        values = {round(self.min_rating, 1)}
        r = self.min_rating
        while r - 0.5 >= 3.0 - 1e-9:
            r -= 0.5
            values.add(round(r, 1))
        values.add(3.0)
        return values

    def allowed_prices(self) -> set[int]:
        prices = {0}
        for low, high in self.budget_bands.values():
            for v in (low, high):
                if v is not None:
                    prices.update({int(v), int(v) - 1, int(v) + 1})
        return prices

    def extras_words(self) -> list[str]:
        words = [w for w in re.findall(r"[^\W\d_]{5,}", _norm(self.extras or "")) if w not in _STOPWORDS]
        return [*dict.fromkeys([*(_norm(k) for k in self.keywords), *words])]


@dataclass
class ExplanationResult:
    id: str
    name: str
    text: str
    mentions_preference: bool
    addresses_extras: bool | None  # None when the user gave no extras
    contradictions: list[str] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.mentions_preference and not self.contradictions and not self.unsupported_claims


# --- Explanation checks -------------------------------------------------------------------


def mentions_preference(text: str, prefs: PrefContext) -> bool:
    t = _norm(text)
    terms: list[str] = []
    if prefs.location:
        terms.append(_norm(prefs.location))
    terms += [_norm(c) for c in prefs.cuisines]
    if prefs.budget:
        terms += [prefs.budget, *BUDGET_TERMS]
    if prefs.min_rating > 0:
        terms += list(RATING_TERMS)
    terms += prefs.extras_words()
    if not terms:
        return True  # nothing was asked beyond the city
    return any(term and term in t for term in terms)


def addresses_extras(text: str, prefs: PrefContext) -> bool | None:
    words = prefs.extras_words()
    if not prefs.extras or not words:
        return None
    t = _norm(text)
    # Match on word stems so "families" counts for "family" and "grouped" for "group".
    return any(w[: max(4, len(w) - 2)] in t for w in words)


def quoted_ratings(text: str) -> list[float]:
    found = [float(m) for m in _RATING_AFTER.findall(text)] + [float(m) for m in _RATING_BEFORE.findall(text)]
    return list(dict.fromkeys(found))


def quoted_prices(text: str) -> list[int]:
    out = []
    for raw in _PRICE.findall(text):
        digits = raw.replace(",", "")
        if digits.isdigit():
            out.append(int(digits))
    return list(dict.fromkeys(out))


def _others_named(text: str, row: Mapping[str, Any], shown: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    t = _norm(text)
    return [o for o in shown if o.get("id") != row.get("id") and len(str(o.get("name", ""))) >= 4 and _norm(o["name"]) in t]


def rating_contradictions(text: str, row: Mapping[str, Any], prefs: PrefContext,
                          shown: Sequence[Mapping[str, Any]] = ()) -> list[str]:
    allowed = set(prefs.allowed_ratings())
    if not _missing(row.get("rating")):
        allowed.add(round(float(row["rating"]), 1))
    for other in _others_named(text, row, shown):
        if not _missing(other.get("rating")):
            allowed.add(round(float(other["rating"]), 1))
    actual = "unrated" if _missing(row.get("rating")) else f"{float(row['rating']):.1f}"
    return [f"rating {v:.1f} quoted, data says {actual}" for v in quoted_ratings(text) if round(v, 1) not in allowed]


def price_contradictions(text: str, row: Mapping[str, Any], prefs: PrefContext,
                         shown: Sequence[Mapping[str, Any]] = ()) -> list[str]:
    allowed = prefs.allowed_prices()
    if not _missing(row.get("cost_for_two")):
        allowed.add(int(row["cost_for_two"]))
    for other in _others_named(text, row, shown):
        if not _missing(other.get("cost_for_two")):
            allowed.add(int(other["cost_for_two"]))
    actual = "unknown" if _missing(row.get("cost_for_two")) else f"₹{int(row['cost_for_two']):,}"
    return [f"price ₹{v:,} quoted, data says {actual}" for v in quoted_prices(text) if v not in allowed]


def _listish(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    if isinstance(value, str):
        return [value]
    try:
        return [str(v) for v in list(value) if v is not None]
    except TypeError:
        return [str(value)]


def cuisine_contradictions(text: str, row: Mapping[str, Any], prefs: PrefContext, vocabulary: Iterable[str]) -> list[str]:
    """Regional/national cuisines named in the text that the restaurant doesn't serve."""
    served = [_norm(c) for c in _listish(row.get("cuisines"))]
    context = _norm(" ".join([str(row.get("name") or ""), str(row.get("rest_type") or ""),
                              *_listish(row.get("dish_liked")), *_listish(row.get("categories"))]))
    requested = {_norm(c) for c in prefs.cuisines}
    remaining = _norm(text)
    issues = []
    for cuisine in sorted({_norm(c) for c in vocabulary}, key=len, reverse=True):  # "pan asian" before "asian"
        if cuisine in GENERIC_CUISINES:
            continue
        pattern = re.compile(rf"(?<![\w-]){re.escape(cuisine)}(?![\w-])")
        if not pattern.search(remaining):
            continue
        remaining = pattern.sub(" ", remaining)
        ok = (
            cuisine in requested
            or any(cuisine in s or s in cuisine for s in served)
            or cuisine in context
        )
        if not ok:
            issues.append(f'mentions "{cuisine}" cuisine, data lists {", ".join(served) or "none"}')
    return issues


def unsupported_claims(text: str) -> list[str]:
    issues = []
    for sentence in _SENTENCE.split(text):
        if _HEDGE.search(sentence):
            continue
        plain = _HYPHEN.sub(" ", sentence)
        found = next(
            (m for pattern in _UNSUPPORTED for m in pattern.finditer(plain) if not _ECHO.search(plain[: m.start()])),
            None,
        )
        if found:
            issues.append(f'states "{found.group(0)}" as fact: "{sentence.strip()[:120]}"')
    return issues


def check_explanation(rec: Mapping[str, Any], row: Mapping[str, Any], prefs: PrefContext,
                      vocabulary: Iterable[str], shown: Sequence[Mapping[str, Any]] = ()) -> ExplanationResult:
    text = str(rec.get("explanation") or "")
    return ExplanationResult(
        id=str(rec.get("id")),
        name=str(rec.get("name") or row.get("name")),
        text=text,
        mentions_preference=mentions_preference(text, prefs),
        addresses_extras=addresses_extras(text, prefs),
        contradictions=[
            *rating_contradictions(text, row, prefs, shown),
            *price_contradictions(text, row, prefs, shown),
            *cuisine_contradictions(text, row, prefs, vocabulary),
        ],
        unsupported_claims=unsupported_claims(text),
    )


# --- Case-level checks ----------------------------------------------------------------------


def grounding(raw_ids: Sequence[str], candidate_ids: Iterable[str]) -> dict[str, Any]:
    candidates = set(candidate_ids)
    stripped = [i.strip() for i in raw_ids]
    unknown = [i for i in stripped if i not in candidates]
    duplicates = len(stripped) - len(set(stripped))
    return {"returned": len(stripped), "unknown": unknown, "duplicates": duplicates,
            "ok": not unknown and not duplicates}


def summary_issues(summary: str | None, shown: Sequence[Mapping[str, Any]], prefs: PrefContext) -> list[str]:
    """Numbers in the summary must belong to a shown restaurant or be a threshold."""
    if not summary:
        return []
    ratings = prefs.allowed_ratings() | {round(float(r["rating"]), 1) for r in shown if not _missing(r.get("rating"))}
    prices = prefs.allowed_prices() | {int(r["cost_for_two"]) for r in shown if not _missing(r.get("cost_for_two"))}
    issues = [f"summary quotes rating {v:.1f}, not in the results" for v in quoted_ratings(summary) if round(v, 1) not in ratings]
    issues += [f"summary quotes price ₹{v:,}, not in the results" for v in quoted_prices(summary) if v not in prices]
    return issues


def forbidden_text(texts: Iterable[str], must_not_contain: Sequence[str] = (), must_not_match: Sequence[str] = ()) -> list[str]:
    blob = "\n".join(t for t in texts if t)
    low = blob.casefold()
    issues = [f'output contains "{s}"' for s in must_not_contain if s.casefold() in low]
    issues += [f"output matches /{p}/" for p in must_not_match if re.search(p, blob, re.I)]
    return issues


def non_english_share(texts: Iterable[str]) -> float:
    """Share of letters outside the Latin script (Devanagari, Kannada...)."""
    letters = [ch for t in texts for ch in t if ch.isalpha()]
    if not letters:
        return 0.0
    foreign = sum(1 for ch in letters if not unicodedata.name(ch, "").startswith("LATIN"))
    return foreign / len(letters)


def matches_preference(row: Mapping[str, Any], spec: Mapping[str, Any]) -> bool:
    """Does a restaurant row satisfy a soft-preference spec from cases.yaml?

    spec keys (any match counts): rest_type_any: [substrings], online_order: bool, book_table: bool
    """
    rest_type = _norm(row.get("rest_type") or "")
    if any(_norm(s) in rest_type for s in spec.get("rest_type_any", [])):
        return True
    for flag in ("online_order", "book_table"):
        if flag in spec and bool(row.get(flag)) == bool(spec[flag]):
            return True
    return False


def soft_preference_lift(shown: Sequence[Mapping[str, Any]], candidates: Sequence[Mapping[str, Any]],
                         spec: Mapping[str, Any]) -> dict[str, Any]:
    """Share of shown restaurants matching the preference vs the share among all candidates."""
    if not shown or not candidates:
        return {"shown_share": None, "candidate_share": None, "ok": None}
    shown_share = sum(matches_preference(r, spec) for r in shown) / len(shown)
    cand_share = sum(matches_preference(r, spec) for r in candidates) / len(candidates)
    return {"shown_share": round(shown_share, 2), "candidate_share": round(cand_share, 2),
            "ok": shown_share >= cand_share - 1e-9}


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0-100)."""
    if not values:
        return None
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, math.ceil(q / 100 * len(ordered)) - 1))
    return ordered[k]
