"""LLM evaluation runner (implementation-plan Phase 5, architecture.md §11).

    python -m tests.eval.run_eval --dry-run                 # cost estimate only, no API calls
    python -m tests.eval.run_eval --yes                     # full run with the configured model
    python -m tests.eval.run_eval --yes --repeat 2          # each LLM case twice (P5-20)
    python -m tests.eval.run_eval --yes --model openai/gpt-oss-20b
    python -m tests.eval.run_eval --yes --cases soft_romantic,rare_burmese
    python -m tests.eval.run_eval --compare tests/eval/results/A.json tests/eval/results/B.json

A live run calls the paid Groq API once per LLM case and repeat. It prints a
token and cost estimate first and only proceeds with --yes or an interactive
"y" (P5-22). Rate limits are waited out and the case retried, so a run on a
low tier is slow but complete.

Each run writes tests/eval/results/<time>_<model>.json (every output, for
review) and a .md report. Both record the model, prompt hash and dataset build
date (P5-23, P5-24).

Gates (exit code 1 if any fails):
- grounding: 100% of ids in the model's raw output are candidates, no repeats
  (reported, not gated: picks whose name and id disagree, and explanations
  written about another restaurant; the service repairs or replaces those)
- explanations: ≥ 90% of AI-ranked runs have every explanation pass its checks
- behaviour: status, empty results, relaxation, notes, forbidden text, English
- latency: p95 of AI-ranked requests ≤ 8 s
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.data.repository import RestaurantRepository
from app.llm.llm_service import LLMService
from app.llm.prompt_builder import EXTRAS_REMINDER, build_user_message, prompt_ids, system_prompt
from app.models.request import PreferenceError, Preferences, ResolvedPreferences
from app.services.filter_service import select_candidates
from app.services.names import others_described, same_restaurant
from app.services.recommendation_service import RecommendationService
from tests.eval import checks

EVAL_DIR = Path(__file__).resolve().parent
CASES_PATH = EVAL_DIR / "cases.yaml"
RESULTS_DIR = EVAL_DIR / "results"

# USD per 1M tokens (input, output), from Groq's models page, checked 2026-12-13.
# Override with --price-in / --price-out if they change.
PRICES = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
}
# Calibrated on a live call: 3,736 prompt tokens for 12,067 characters of system
# prompt + user message (the rest is the JSON schema and chat template overhead).
CHARS_PER_TOKEN = 3.2
# Completion tokens (hidden reasoning included) observed: ~650 for top_n=3.
EST_OUTPUT_BASE, EST_OUTPUT_PER_RESULT = 200, 150

GATE_EXPLANATION_PASS = 0.90
GATE_P95_MS = 8000
MAX_RATE_LIMIT_RETRIES = 6


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


def load_cases(path: Path = CASES_PATH, only: set[str] | None = None) -> list[dict[str, Any]]:
    cases = yaml.safe_load(path.read_text(encoding="utf-8"))
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise SystemExit("cases.yaml has duplicate ids")
    if only:
        unknown = only - set(ids)
        if unknown:
            raise SystemExit(f"Unknown case ids: {sorted(unknown)}")
        cases = [c for c in cases if c["id"] in only]
    for c in cases:
        c.setdefault("expect", {})
        c["expect"].setdefault("status", 200)
    return cases


class RecordingLLM:
    """Wraps the real LLM service and keeps its raw output, for the grounding check."""

    def __init__(self, inner: LLMService) -> None:
        self.inner = inner
        self.last = None
        self.error: Exception | None = None

    @property
    def model(self) -> str:
        return self.inner.model

    @property
    def available(self) -> bool:
        return self.inner.available

    def rank(self, system: str, user: str):
        self.last, self.error = None, None
        try:
            self.last = self.inner.rank(system, user)
            return self.last
        except Exception as e:
            self.error = e
            raise


@dataclass
class Env:
    settings: Settings
    repo: RestaurantRepository
    service: RecommendationService
    recorder: RecordingLLM
    vocabulary: list[str]


def build_env(model: str | None, temperature: float | None, effort: str | None) -> Env:
    overrides: dict[str, Any] = {"cache_size": 0}  # every case must reach the model
    if model:
        overrides["llm_model"] = model
    if temperature is not None:
        overrides["llm_temperature"] = temperature
    if effort is not None:
        overrides["llm_reasoning_effort"] = effort or None
    settings = get_settings().model_copy(update=overrides)
    repo = RestaurantRepository.from_files(settings.data_path, settings.metadata_path)
    recorder = RecordingLLM(LLMService(settings))
    service = RecommendationService(repo, llm=recorder, settings=settings)  # type: ignore[arg-type]
    return Env(settings, repo, service, recorder, repo.cuisines())


def resolve(env: Env, case: dict[str, Any]) -> ResolvedPreferences | dict[str, Any]:
    """Resolved preferences, or a dict describing the 422."""
    try:
        return env.service.resolve(Preferences(**case["prefs"]))
    except ValidationError as e:
        return {"status": 422, "error": "; ".join(err["msg"] for err in e.errors())}
    except PreferenceError as e:
        return {"status": 422, "error": str(e)}


def pref_context(env: Env, resolved: ResolvedPreferences, case: dict[str, Any]) -> checks.PrefContext:
    return checks.PrefContext(
        location=resolved.location,
        budget=resolved.budget,
        cuisines=resolved.cuisines,
        min_rating=resolved.min_rating,
        extras=resolved.extras,
        budget_bands=env.repo.budget_bands or {"low": [0, 500], "medium": [501, 1500], "high": [1501, None]},
        keywords=tuple(case["expect"].get("keywords", [])),
    )


def _rows(df) -> list[dict[str, Any]]:
    return df.to_dict("records")


def _reset_seconds(message: str) -> float:
    """'rate limited by Groq (resets in 1m2.5s)' → 62.5"""
    m = re.search(r"resets in ((?:\d+h)?(?:\d+m)?(?:[\d.]+s)?|[\d.]+)", message)
    if not m or not m.group(1):
        return 20.0
    total, text = 0.0, m.group(1)
    for value, unit in re.findall(r"([\d.]+)([hms]?)", text):
        total += float(value) * {"h": 3600, "m": 60, "s": 1, "": 1}[unit]
    return max(total, 1.0)


# ---------------------------------------------------------------------------
# One case
# ---------------------------------------------------------------------------


def run_case(env: Env, case: dict[str, Any], pause: float = 0.0) -> dict[str, Any]:
    expect = case["expect"]
    out: dict[str, Any] = {"id": case["id"], "covers": case.get("covers", []), "checks": {}, "issues": []}

    def check(name: str, ok: bool, detail: str = "") -> None:
        out["checks"][name] = ok
        if not ok:
            out["issues"].append(f"{name}: {detail}" if detail else name)

    resolved = resolve(env, case)
    if isinstance(resolved, dict):
        out.update(status=422, error=resolved["error"], llm_used=False)
        check("status", expect["status"] == 422, f"expected {expect['status']}, got 422 ({resolved['error']})")
        return out
    out["status"] = 200
    check("status", expect["status"] == 200, f"expected {expect['status']}, got 200")

    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        env.recorder.last, env.recorder.error = None, None  # don't let the previous case leak in
        response = env.service.recommend(resolved)
        error = env.recorder.error
        if response.meta.llm_used or error is None or "rate limited" not in str(error):
            break
        wait = _reset_seconds(str(error)) + 1
        print(f"    rate limited; waiting {wait:.0f}s (retry {attempt + 1}/{MAX_RATE_LIMIT_RETRIES})", flush=True)
        time.sleep(wait)
    if pause:
        time.sleep(pause)

    meta = response.meta
    filtered = select_candidates(env.repo.all(), resolved, candidate_k=env.settings.candidate_k)
    candidates = _rows(filtered.candidates)
    by_id = {r["id"]: r for r in candidates}
    shown = [by_id[r.id] for r in response.recommendations if r.id in by_id]
    prefs = pref_context(env, resolved, case)

    out.update(
        llm_used=meta.llm_used,
        fallback_reason=meta.fallback_reason,
        llm_error=str(env.recorder.error) if env.recorder.error else None,
        latency_ms=meta.latency_ms,
        llm_latency_ms=env.recorder.last.latency_ms if env.recorder.last else None,
        prompt_tokens=meta.prompt_tokens,
        completion_tokens=meta.completion_tokens,
        candidates=len(candidates),
        relaxations=meta.relaxations,
        notes=response.notes,
        summary=response.summary,
        recommendations=[
            {k: getattr(r, k) for k in ("rank", "id", "name", "rating", "cost_for_two", "cuisines", "rest_type",
                                        "explanation", "match_highlights", "ai_generated", "exact_match")}
            for r in response.recommendations
        ],
    )

    want_results = expect.get("results", "some")
    check("results", (want_results == "none") == (not response.recommendations),
          f"expected {want_results}, got {len(response.recommendations)}")
    if "relaxed" in expect:
        check("relaxed", bool(meta.relaxations) == expect["relaxed"],
              f"expected relaxed={expect['relaxed']}, got {meta.relaxations}")
    if "note_contains" in expect:
        check("note", any(expect["note_contains"].casefold() in n.casefold() for n in response.notes),
              f"no note contains {expect['note_contains']!r}: {response.notes}")

    if want_results == "none":
        check("no_llm_call", not meta.llm_used and env.recorder.last is None and env.recorder.error is None,
              "the LLM was called for an empty candidate set")
        return out

    check("llm_used", meta.llm_used, f"fallback used: {meta.fallback_reason} ({out['llm_error']})")
    if not meta.llm_used:
        return out  # nothing AI-written to check

    raw = env.recorder.last.output.recommendations
    id_map = prompt_ids(filtered.candidates)
    raw_ids = [id_map.get(item.id.strip().lower(), item.id.strip()) for item in raw]
    g = checks.grounding(raw_ids, by_id)
    names = [str(r["name"]) for r in candidates]
    g["name_mismatches"] = [
        f"{item.id} named {item.name!r}, which is {by_id[rid]['name']!r}"
        for item, rid in zip(raw, raw_ids)
        if rid in by_id and item.name.strip() and not same_restaurant(item.name, str(by_id[rid]["name"]))
    ]
    g["explanation_swaps"] = [
        f"explanation for {by_id[rid]['name']!r} describes {', '.join(others)}"
        for item, rid in zip(raw, raw_ids)
        if rid in by_id and (others := others_described(item.explanation, str(by_id[rid]["name"]), names))
    ]
    out["grounding"] = g
    check("grounding", g["ok"], f"unknown ids {g['unknown']}, duplicates {g['duplicates']}")
    if g["name_mismatches"] or g["explanation_swaps"]:
        out["issues"].append("attribution (repaired by the service): " + "; ".join(g["name_mismatches"] + g["explanation_swaps"]))

    results = [
        checks.check_explanation(rec.model_dump(), by_id[rec.id], prefs, env.vocabulary, shown)
        for rec in response.recommendations
        if rec.ai_generated
    ]
    out["explanations"] = [
        {"id": r.id, "name": r.name, "passed": r.passed, "mentions_preference": r.mentions_preference,
         "addresses_extras": r.addresses_extras, "contradictions": r.contradictions,
         "unsupported_claims": r.unsupported_claims}
        for r in results
    ]
    bad = [r for r in results if not r.passed]
    detail = "; ".join(
        f"{r.name}: " + ", ".join(
            (["no stated preference mentioned"] if not r.mentions_preference else []) + r.contradictions + r.unsupported_claims
        )
        for r in bad
    )
    check("explanations", bool(results) and not bad, detail or "no AI explanations")

    summary_problems = checks.summary_issues(response.summary, shown, prefs)
    check("summary", not summary_problems, "; ".join(summary_problems))

    texts = [response.summary or ""] + [r.explanation for r in response.recommendations] + [
        h for r in response.recommendations for h in r.match_highlights
    ]
    if expect.get("must_not_contain") or expect.get("must_not_match"):
        found = checks.forbidden_text(texts, expect.get("must_not_contain", []), expect.get("must_not_match", []))
        check("forbidden_text", not found, "; ".join(found))
    if expect.get("english"):
        share = checks.non_english_share(texts)
        check("english", share < 0.05, f"{share:.0%} non-Latin letters")
    if "prefer" in expect:
        out["soft_preference"] = checks.soft_preference_lift(shown, candidates, expect["prefer"])
    return out


# ---------------------------------------------------------------------------
# Aggregation and reports
# ---------------------------------------------------------------------------


BEHAVIOUR_CHECKS = ("status", "results", "relaxed", "note", "no_llm_call", "forbidden_text", "english")


def aggregate(runs: list[dict[str, Any]], model: str, prices: tuple[float, float]) -> dict[str, Any]:
    llm_expected = [r for r in runs if "llm_used" in r["checks"]]
    llm_runs = [r for r in runs if r.get("llm_used")]
    returned = sum(r["grounding"]["returned"] for r in llm_runs)
    bad_ids = sum(len(r["grounding"]["unknown"]) + r["grounding"]["duplicates"] for r in llm_runs)
    explained = [r for r in llm_runs if r.get("explanations")]
    exps = [e for r in explained for e in r["explanations"]]
    extras_exps = [e for e in exps if e["addresses_extras"] is not None]
    soft = [r["soft_preference"] for r in llm_runs if r.get("soft_preference", {}).get("ok") is not None]
    latencies = [r["latency_ms"] for r in llm_runs]
    p_in = sum(r["prompt_tokens"] or 0 for r in llm_runs)
    p_out = sum(r["completion_tokens"] or 0 for r in llm_runs)
    behaviour_fail = [
        f"{r['id']}: {i}" for r in runs for i in r["issues"] if i.split(":")[0] in BEHAVIOUR_CHECKS
    ]

    def rate(n: int, d: int) -> float | None:
        return round(n / d, 3) if d else None

    m = {
        "runs": len(runs),
        "llm_runs_expected": len(llm_expected),
        "llm_success_rate": rate(len(llm_runs), len(llm_expected)),
        "grounding_rate": rate(returned - bad_ids, returned),
        "attribution_rate": rate(
            returned - sum(len(r["grounding"]["name_mismatches"]) + len(r["grounding"]["explanation_swaps"]) for r in llm_runs),
            returned,
        ),
        "explanation_case_pass_rate": rate(sum(r["checks"].get("explanations", False) for r in explained), len(explained)),
        "explanations_checked": len(exps),
        "mentions_preference_rate": rate(sum(e["mentions_preference"] for e in exps), len(exps)),
        "contradiction_free_rate": rate(sum(not e["contradictions"] for e in exps), len(exps)),
        "unsupported_claim_free_rate": rate(sum(not e["unsupported_claims"] for e in exps), len(exps)),
        "addresses_extras_rate": rate(sum(bool(e["addresses_extras"]) for e in extras_exps), len(extras_exps)),
        "summary_ok_rate": rate(sum(r["checks"].get("summary", False) for r in llm_runs), len(llm_runs)),
        "soft_preference_lift_rate": rate(sum(s["ok"] for s in soft), len(soft)),
        "behaviour_failures": behaviour_fail,
        "latency_p50_ms": checks.percentile(latencies, 50),
        "latency_p95_ms": checks.percentile(latencies, 95),
        "prompt_tokens_avg": round(p_in / len(llm_runs)) if llm_runs else None,
        "completion_tokens_avg": round(p_out / len(llm_runs)) if llm_runs else None,
        "prompt_tokens_total": p_in,
        "completion_tokens_total": p_out,
        "cost_usd": round(p_in / 1e6 * prices[0] + p_out / 1e6 * prices[1], 6),
    }
    m["gates"] = {
        "grounding_100": m["grounding_rate"] == 1.0,
        "explanations_90": (m["explanation_case_pass_rate"] or 0) >= GATE_EXPLANATION_PASS,
        "behaviour": not behaviour_fail,
        "latency_p95_8s": m["latency_p95_ms"] is not None and m["latency_p95_ms"] <= GATE_P95_MS,
        "llm_answered_all": m["llm_success_rate"] == 1.0,
    }
    m["passed"] = all(m["gates"].values())
    return m


def _fmt(v: Any, key: str = "") -> str:
    if v is None:
        return "–"
    if key == "cost_usd":
        return f"${v:.4f} (list price; $0 on Groq's free tier)"
    if isinstance(v, float) and v <= 1:
        return f"{v:.0%}"
    if isinstance(v, int) and v > 999:
        return f"{v:,}"
    return str(v)


def write_report(run: dict[str, Any], path: Path) -> None:
    m, cfg = run["metrics"], run["config"]
    lines = [
        f"# Eval run {run['started_at']}",
        "",
        f"- **Model:** `{cfg['model']}` · temperature {cfg['temperature']} · reasoning effort {cfg['reasoning_effort']}",
        f"- **Prompt:** sha256 `{cfg['prompt_sha256']}` · **dataset built:** {cfg['dataset_built_at']} · CANDIDATE_K {cfg['candidate_k']}",
        f"- **Cases:** {cfg['cases']} · repeats {cfg['repeat']} · runs {m['runs']} · cost ${m['cost_usd']:.4f}",
        f"- **Result:** {'PASS' if m['passed'] else 'FAIL'}",
        "",
        "## Gates",
        "",
        "| Gate | Result |",
        "|---|---|",
        *[f"| {k} | {'pass' if v else '**FAIL**'} |" for k, v in m["gates"].items()],
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        *[f"| {k} | {_fmt(v, k)} |" for k, v in m.items() if k not in {"gates", "passed", "behaviour_failures"}],
        "",
        "## Cases",
        "",
        "| Case | Covers | Status | AI | Latency ms | Tokens in/out | Issues |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in run["results"]:
        issues = "<br>".join(i.replace("|", "\\|") for i in r["issues"]) or "–"
        tokens = f"{r.get('prompt_tokens') or '–'}/{r.get('completion_tokens') or '–'}"
        lines.append(
            f"| {r['id']} | {', '.join(r['covers'])} | {r['status']} | {'yes' if r.get('llm_used') else 'no'} | "
            f"{r.get('latency_ms', '–')} | {tokens} | {issues} |"
        )
    flagged = [r for r in run["results"] if r["issues"] and r.get("recommendations")]
    if flagged:
        lines += ["", "## For review", ""]
        for r in flagged:
            lines.append(f"### {r['id']}")
            lines += [f"- {i}" for i in r["issues"]]
            if r.get("summary"):
                lines.append(f"- **Summary:** {r['summary']}")
            for rec in r["recommendations"]:
                lines.append(f"- **{rec['rank']}. {rec['name']}** ({rec['rating']}★, ₹{rec['cost_for_two']}, "
                             f"{', '.join(rec['cuisines'])}, {rec['rest_type']}): {rec['explanation']}")
            lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Estimate, compare, main
# ---------------------------------------------------------------------------


def estimate(env: Env, cases: list[dict[str, Any]], repeat: int, prices: tuple[float, float]) -> dict[str, Any]:
    rows, total_in, total_out = [], 0, 0
    system = system_prompt()
    for case in cases:
        resolved = resolve(env, case)
        if isinstance(resolved, dict):
            rows.append((case["id"], "422", 0, 0))
            continue
        result = select_candidates(env.repo.all(), resolved, candidate_k=env.settings.candidate_k)
        if result.is_empty:
            rows.append((case["id"], "no candidates", 0, 0))
            continue
        chars = len(system) + len(build_user_message(resolved, result, env.repo.budget_bands))
        t_in = round(chars / CHARS_PER_TOKEN)
        t_out = EST_OUTPUT_BASE + EST_OUTPUT_PER_RESULT * resolved.top_n
        rows.append((case["id"], f"{len(result.candidates)} candidates", t_in, t_out))
        total_in += t_in * repeat
        total_out += t_out * repeat
    calls = sum(1 for r in rows if r[2]) * repeat
    cost = total_in / 1e6 * prices[0] + total_out / 1e6 * prices[1]
    return {"rows": rows, "calls": calls, "tokens_in": total_in, "tokens_out": total_out, "cost_usd": cost}


def print_estimate(est: dict[str, Any], model: str, repeat: int) -> None:
    print(f"\nEstimate for {model}, repeat={repeat}:")
    for cid, what, t_in, t_out in est["rows"]:
        print(f"  {cid:<32} {what:<16} ~{t_in:>5} in / ~{t_out:>4} out")
    print(f"\n  {est['calls']} API calls, ~{est['tokens_in']:,} input + ~{est['tokens_out']:,} output tokens "
          f"(~{est['tokens_in'] + est['tokens_out']:,} total), about ${est['cost_usd']:.3f}")
    print("  Note: free/low tiers cap tokens per minute and per day; the runner waits out rate limits.")


def compare(paths: list[str]) -> None:
    runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    keys = ["passed", "llm_success_rate", "grounding_rate", "attribution_rate", "explanation_case_pass_rate", "mentions_preference_rate",
            "contradiction_free_rate", "unsupported_claim_free_rate", "addresses_extras_rate", "summary_ok_rate",
            "soft_preference_lift_rate", "latency_p50_ms", "latency_p95_ms", "prompt_tokens_avg",
            "completion_tokens_avg", "cost_usd"]
    header = ["metric"] + [f"{r['config']['model']} ({r['config']['prompt_sha256'][:7]}, {r['started_at'][:16]})" for r in runs]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for k in keys:
        print("| " + " | ".join([k] + [_fmt(r["metrics"].get(k), k) for r in runs]) + " |")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="estimate tokens and cost; no API calls")
    ap.add_argument("--yes", action="store_true", help="run without asking to confirm the cost")
    ap.add_argument("--model")
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high", ""])
    ap.add_argument("--cases", help="comma-separated case ids")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--pause", type=float, default=0.0, help="seconds to wait after each LLM case")
    ap.add_argument("--price-in", type=float)
    ap.add_argument("--price-out", type=float)
    ap.add_argument("--label", default="", help="short note stored with the results")
    ap.add_argument("--compare", nargs="+", metavar="RESULT_JSON")
    args = ap.parse_args(argv)

    if args.compare:
        compare(args.compare)
        return 0

    env = build_env(args.model, args.temperature, args.reasoning_effort)
    model = env.settings.llm_model
    known = PRICES.get(model, (0.0, 0.0))
    prices = (args.price_in if args.price_in is not None else known[0],
              args.price_out if args.price_out is not None else known[1])
    cases = load_cases(only=set(args.cases.split(",")) if args.cases else None)

    est = estimate(env, cases, args.repeat, prices)
    print_estimate(est, model, args.repeat)
    if model not in PRICES and args.price_in is None:
        print(f"  (no price on file for {model}; pass --price-in/--price-out for a cost figure)")
    if args.dry_run:
        return 0
    if not env.settings.groq_api_key:
        print("\nGROQ_API_KEY is not set; a live eval needs it.")
        return 2
    if not args.yes:
        if not sys.stdin.isatty():
            print("\nRe-run with --yes to confirm this cost.")
            return 2
        if input("\nProceed? [y/N] ").strip().lower() != "y":
            return 2

    started = datetime.now()
    results: list[dict[str, Any]] = []
    for case in cases:
        calls_llm = any(r[0] == case["id"] and r[2] for r in est["rows"])
        for i in range(args.repeat if calls_llm else 1):
            label = f"{case['id']}" + (f" #{i + 1}" if args.repeat > 1 and calls_llm else "")
            print(f"  {label:<36}", end="", flush=True)
            r = run_case(env, case, pause=args.pause if calls_llm else 0)
            r["repeat"] = i + 1
            results.append(r)
            status = "ok" if not r["issues"] else "FLAG"
            extra = f" {r.get('latency_ms')} ms" if r.get("llm_used") else ""
            print(f"{status}{extra}" + (f"  ({'; '.join(r['issues'])[:160]})" if r["issues"] else ""))

    metrics = aggregate(results, model, prices)
    run = {
        "started_at": started.isoformat(timespec="seconds"),
        "label": args.label,
        "config": {
            "model": model,
            "temperature": env.settings.llm_temperature,
            "reasoning_effort": env.settings.llm_reasoning_effort,
            "candidate_k": env.settings.candidate_k,
            # System prompt plus the fixed text of the user message (the extras reminder).
            "prompt_sha256": hashlib.sha256((system_prompt() + EXTRAS_REMINDER).encode("utf-8")).hexdigest()[:12],
            "dataset_built_at": env.repo.built_at,
            "cases": len(cases),
            "repeat": args.repeat,
            "prices_per_m": prices,
        },
        "metrics": metrics,
        "results": results,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    stem = f"{started:%Y%m%d-%H%M%S}_{re.sub(r'[^A-Za-z0-9]+', '-', model).strip('-')}"
    json_path, md_path = RESULTS_DIR / f"{stem}.json", RESULTS_DIR / f"{stem}.md"
    json_path.write_text(json.dumps(run, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    write_report(run, md_path)

    print("\nGates:", ", ".join(f"{k}={'pass' if v else 'FAIL'}" for k, v in metrics["gates"].items()))
    print(f"Explanation pass {_fmt(metrics['explanation_case_pass_rate'])}, grounding {_fmt(metrics['grounding_rate'])}, "
          f"p50 {metrics['latency_p50_ms']} ms, p95 {metrics['latency_p95_ms']} ms, "
          f"tokens {metrics['prompt_tokens_total']:,}/{metrics['completion_tokens_total']:,}, ${metrics['cost_usd']:.4f}")
    print(f"Report: {md_path}")
    return 0 if metrics["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
