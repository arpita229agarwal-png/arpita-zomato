# Prompt changelog

One entry per prompt version, with the eval runs that measured it. Full outputs
and per-case reports are in [results/](results/). All runs: `openai/gpt-oss-120b`,
temperature 0.2, reasoning effort low, `CANDIDATE_K` 25, Groq free tier ($0).

"Prompt hash" is the first 12 characters of the SHA-256 the runner records. Up to
v2 it covered only `system.txt`; from v3 it also covers the reminder added to the
user message, so run 3 still shows the v2 hash.

| Version | Prompt hash | Run | Cases | Grounding | Attribution | Explanation pass | Unsupported-claim free | p50 / p95 ms | Tokens in / out (avg) |
|---|---|---|---|---|---|---|---|---|---|
| v1 | `c18fe6406729` | 2026-12-13 18:24 | all 29 | 97% | not measured (3 swaps seen) | 58% | 88% | 2,247 / 4,258 | 3,509 / 680 |
| v2 | `ed5b501e5986` | 2026-12-13 18:41 | 14 hardest | **100%** | **100%** | 57% | 82% | 3,052 / 4,671 | 3,739 / 784 |
| v3 | `578077c7d335` | 2026-12-13 18:50 | 5 still failing | 100% | 100% | 80% | 95% | 3,548 / 4,410 | 3,971 / 838 |

Subset runs are not comparable with full runs: v2 was run on the 12 cases v1
failed plus 2 it passed, and v3 on the 5 cases v2 still failed. The checks also
changed between runs (see below). **A full run of v3 is still needed** before
the Phase 5 exit criteria can be signed off; it didn't fit in the free tier's
daily token limit (about 200k tokens/day) on 2026-12-13.

## v3: reminder next to the user's free text

- When the user gives additional preferences, the user message gets a
  `<reminder>`: the data can't confirm ambience, vibe, space, family appeal or
  service speed; say "may"/"likely", never state them as fact.
- Why: in v2 the system-prompt rule was still ignored in exactly the cases where
  the user asked for a vibe or for speed (6 of 14 cases).
- Result: 4 of those 5 cases now pass. Remaining: "a convenient quick-service
  choice for families" (Belgian Waffle Factory, `soft_multiple`).

## v2: short ids, name echo, stricter claims rule

- Candidates are shown as `c1`...`c25` instead of hash ids, and each pick returns
  `name` before `id`. The service maps ids back, trusts the name when the two
  disagree, and replaces an explanation that describes another restaurant with
  the templated one.
- System prompt: copy name and id from the same candidate; one restaurant per
  explanation; explicit list of banned vibe/speed words; "rest_type is a
  category, not proof of a vibe"; ratings copied without rounding; a final
  self-check before replying.
- Why (v1 run): two invented ids (`r_biergarten`, `r_krazzyfolds_placeholder`),
  three explanations shown on the wrong restaurant's card (Tipsy Bull's card
  described Burma Burma), one wrong rating (4.9 quoted, 4.7 in the data).
- Result: grounding and attribution 100%, no rating or price contradictions.
  Vibe and speed claims remained.

## v1: baseline (Phase 3 prompt)

## Changes to the checks

- After v1: Unicode hyphens (the model writes "fast‑service" with U+2011) are
  treated as ordinary hyphens; "bustling" added; a phrase that echoes the user
  ("fits your quick-service need") is not a claim. v1's 88% would be lower under
  these checks.
- After v2: removed a bare "vibe" pattern added after v1 ("microbrewery vibe"
  restates the rest_type); negations ("quick service isn't indicated") count as
  hedges.
- Known limitation: a hedge anywhere in a sentence excuses the whole sentence, so
  "It offers a lively bar setting ... so it may also have craft beer" passes.
  Flagged cases are reviewed by hand; borderline passes are not.
