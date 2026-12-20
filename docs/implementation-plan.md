# Implementation Plan: AI-Powered Restaurant Recommendation System

> Built from [problemStatement.md](problemStatement.md) and [architecture.md](architecture.md). Section references like "§4.4" point to architecture.md.

---

## Summary

| Phase | Name | Goal | Est. effort | Depends on |
|---|---|---|---|---|
| 0 | Setup | Repo, environment, credentials, skeleton | 0.5 day | — |
| 1 | Data | Clean, queryable restaurant dataset | 1–1.5 days | 0 |
| 2 | Core logic | Filtering, relaxation, deterministic ranking (no LLM) | 1 day | 1 |
| 3 | LLM integration | Ranked, explained recommendations from an LLM via Groq | 1.5 days | 2 |
| 4 | API + UI | End-to-end usable app in the browser | 1.5 days | 3 |
| 5 | Quality | Evaluation, prompt tuning, logging, error states | 1–1.5 days | 4 |
| 6 | Ship | Containerize, deploy, document | 0.5–1 day | 5 |

**Total:** ~7–9 working days for one developer. Phases 2 and the UI shell of Phase 4 can overlap if two people work in parallel.

**Milestones**
- **M1 (end of Phase 2):** given preferences, the system returns correct matching restaurants from real data, with no LLM.
- **M2 (end of Phase 4):** full demo: browser → preferences → AI-ranked cards with explanations.
- **M3 (end of Phase 6):** deployed, tested, documented.

---

## Phase 0: Project Setup

**Goal:** a working skeleton anyone can clone and run.

### Tasks
- [ ] Create the folder layout from §8 (`ingestion/`, `app/`, `ui/`, `tests/`, `data/`).
- [ ] Set up Python 3.11+ virtual environment (`uv` or `venv`).
- [ ] Add dependencies: `datasets`, `pandas`, `pyarrow`, `fastapi`, `uvicorn`, `pydantic`, `pydantic-settings`, `groq`, `streamlit`, `httpx`, `rapidfuzz`, `pytest`.
- [ ] Create `app/config.py` with the settings from §9 (including `LLM_MODEL`) and an `.env.example`.
- [ ] Set up Groq credentials: create an API key in the Groq console and set `GROQ_API_KEY` in `.env`.
- [ ] Add `.gitignore` (`.env`, `data/raw/`, `__pycache__/`, `.venv/`).
- [ ] Initialize git; add a minimal `README.md` with run instructions.
- [ ] Add a smoke test (`tests/test_smoke.py`) so `pytest` runs green.

### Deliverables
`pyproject.toml`/`requirements.txt`, `app/config.py`, `.env.example`, `.gitignore`, `README.md`. *(Built; the checkboxes above were not ticked at the time. The git repository is initialized but has no commits yet.)*

### Exit criteria
- `pytest` passes.
- A one-line script that calls the Groq API returns a response (confirms credentials).

---

## Phase 1: Data Ingestion & Preprocessing

**Goal:** turn the raw Hugging Face dataset into a clean Parquet file plus metadata (§4.1, §5.1).

### Tasks
1. **Explore first** (notebook or script):
   - [x] Load `ManikaSaini/zomato-restaurant-recommendation`; print columns, row count, sample rows.
   - [x] **Confirm which cities are covered** (expected: Bangalore only). Record the finding in the README; it decides the location UX.
   - [x] Check value formats for `rate`, `approx_cost(for two people)`, `cuisines`, duplicates across `listed_in(type)`.
2. **Cleaning functions** (`ingestion/cleaning.py`):
   - [x] `parse_rating("4.1/5") -> 4.1`; `"NEW"`, `"-"`, empty → `None` (+ `is_new` flag).
   - [x] `parse_cost("1,200") -> 1200`.
   - [x] `split_cuisines("North Indian, Chinese") -> ["north indian", "chinese"]`.
   - [x] `budget_band(cost)` using configurable thresholds (≤500 / 501–1500 / >1500).
   - [x] Text normalization (trim, repair garbled encoding, lowercase match values). Display values are not title-cased, since that would break names like "BTM", "JP Nagar" and "McDonald's".
3. **Pipeline** (`ingestion/build_dataset.py`):
   - [x] Select & rename columns to the clean schema (`ingestion/schema.py`).
   - [x] De-duplicate by (`name`, `address`); merge `listed_in(type)` into `categories`.
   - [x] Truncate `dish_liked`; drop `reviews_list`, `menu_item`, `phone`, `url`.
   - [x] Generate stable `id` (hash of name + address).
   - [x] Write `data/processed/restaurants.parquet` and `metadata.json` (locations, cuisines, row count, build date).
4. **Tests**:
   - [x] `tests/test_cleaning.py`: edge cases for every parser.
   - [x] `tests/test_build_dataset.py`: pipeline on synthetic data (de-duplication, schema errors, offline fallback, safe writes).

### Deliverables
`ingestion/` package, `restaurants.parquet`, `metadata.json`, cleaning tests.

### Exit criteria
- `python -m ingestion.build_dataset` runs end to end and can be re-run safely.
- No duplicate (`name`, `address`) rows; ratings within 0–5 or null; costs are integers or null.
- Location and cuisine lists in `metadata.json` look sensible on manual review.

### Risks
| Risk | Mitigation |
|---|---|
| Dataset is Bangalore-only, unlike the "Delhi" example | Location dropdown built from real data; flag in README; more cities listed as a future step |
| Messy cuisine/location spellings | Normalization + fuzzy matching in Phase 2 |
| Large download size | Cache raw data under `data/raw/` (git-ignored) |

---

## Phase 2: Core Logic (No LLM)

**Goal:** reliable deterministic recommendations, the foundation the LLM builds on (§4.2–§4.4). **→ Milestone M1**

### Tasks
- [x] **Repository** (`app/data/repository.py`): load Parquet once; `all()`, `locations()`, `cuisines()`.
- [x] **Request model** (`app/models/request.py`): `Preferences` with validation (§4.3).
  - [x] Case-insensitive + fuzzy matching of location/cuisine (`rapidfuzz`), returning suggestions for unknown values.
  - [x] `extras` max 300 characters; `top_n` 1–10; `min_rating` 0–5.
- [x] **Filter service** (`app/services/filter_service.py`):
  - [x] Hard filters: location → budget → cuisine (any-of) → min rating.
  - [x] Pre-ranking score: weighted rating + log(votes); keep top `CANDIDATE_K` (default 25).
  - [x] Relaxation steps when fewer than `top_n` matches: rating −0.5 (floor 3.0) → drop cuisine → widen budget one band; record a user-facing note for each step.
- [x] **Deterministic explanation template** for the fallback path, e.g. "Rated 4.4 (2,310 votes), serves Italian, about ₹1,200 for two." (`app/services/explanations.py`)
- [x] **Tests** (`tests/test_filter_service.py`) on small synthetic DataFrames: each filter, combinations, each relaxation step, empty result. Also `test_request.py`, `test_repository.py`, `test_explanations.py`.

### Deliverables
Repository, `Preferences` model, filter service, fallback explanation, tests. Exit check script: `python -m scripts.try_filters`.

### Decisions made during implementation
- **Location matching:** exact → city name ("Bangalore") means anywhere in the city → other cities rejected ("we only cover Bangalore") → query containing a known location plus filler words ("HSR Layout" → HSR) → typo correction ("Indranagar" → Indiranagar) → otherwise 422 with suggestions. Equally close matches are rejected, never guessed. The filler-word rule exists because typo correction alone turned "HSR Layout" into the different neighbourhood "HBR Layout".
- **Cuisine matching:** unknown cuisines are rejected (422), not ignored. A word shared by several cuisines expands to all of them ("Indian" → North, South and Modern Indian).
- **Area fallback (§4.4 step 1) not needed:** all 30 listing areas are also locations, so a location match already covers them.
- **Pre-ranking uses fixed scales:** `0.7 × rating/5 + 0.3 × min(1, log(1+votes)/log(10,001))`, so a restaurant's score doesn't depend on which others matched.
- **Relaxed results rank after exact ones** (`match_tier` column), and a relaxation note is shown only if some candidate actually depends on that step.
- **Budget widening:** low → low+medium, medium → all three, high → medium+high.

### Exit criteria
- [x] For 5 hand-picked preference sets, the candidate lists are correct when checked by hand against the data. *(All 5 matched an independent plain-pandas check, restaurant for restaurant, including relaxation steps.)*
- [x] Relaxation notes appear exactly when relaxation happens.
- [x] Filtering a request takes well under 100 ms. *(8–14 ms on the full 12,459-row dataset.)*

---

## Phase 3: LLM Integration

**Goal:** an LLM served by Groq ranks the candidates and explains each pick, with output that is always tied to real rows (§4.5–§4.7, §6).

### Tasks
1. **Output schema** (`app/llm/schemas.py`): `RankedItem` (`id`, `rank`, `explanation`, `match_highlights`) and `RankedRecommendations` (`recommendations`, `summary`).
2. **Prompts**:
   - [x] `app/llm/prompts/system.txt`: system prompt from §6.2 (keep it byte-stable, with no timestamps). Include the expected JSON shape and the instruction to reply with JSON only.
   - [x] `app/llm/prompt_builder.py`: render the user message from §6.3; serialize candidates as compact JSON with only the needed fields (§4.5).
3. **LLM service** (`app/llm/llm_service.py`), using **Groq**:
   - [x] Official `groq` Python SDK (`from groq import Groq`); API key from `GROQ_API_KEY`.
   - [x] Model set in config (`LLM_MODEL`), not hard-coded; start with a large instruction-following model from Groq's current list (e.g. `llama-3.3-70b-versatile` or `openai/gpt-oss-120b`), and keep a smaller, faster model as the latency fallback.
   - [x] Call `client.chat.completions.create(model=..., messages=[system, user], temperature=0.2, max_tokens=...)`.
   - [x] Structured output: use `response_format={"type": "json_schema", ...}` built from `RankedRecommendations` where the chosen model supports it, otherwise JSON mode (`{"type": "json_object"}`). Always validate the reply with `RankedRecommendations.model_validate_json(...)`; a parse or validation failure triggers one retry, then the fallback.
   - [x] Check `choices[0].finish_reason == "stop"` before reading output (`"length"` means truncated JSON, so treat it as a failure).
   - [x] Timeout from config as a total budget; retries done by the service, not the SDK (see decisions below); catch typed errors (`groq.RateLimitError`, `groq.APIConnectionError`, `groq.APITimeoutError`, `groq.APIStatusError`) specifically.
   - [x] Record `response.usage` (`prompt_tokens`, `completion_tokens`) and latency.
   - [x] Check model names, structured-output support and rate limits against current Groq docs before coding.
4. **Recommendation service** (`app/services/recommendation_service.py`):
   - [x] Orchestrate: filter → build prompt → call LLM.
   - [x] **Grounding:** drop IDs not in the candidate set, remove duplicates, re-number ranks, trim to `top_n`.
   - [x] **Join** LLM output to dataset rows so the displayed facts come from the data.
   - [x] **Fallback:** on LLM error or empty output, return the pre-ranked list with templated explanations and `llm_used=false`.
   - [x] Skip the LLM call entirely when there are zero candidates.
5. **Tests**:
   - [x] `test_prompt_builder.py`: snapshot of the rendered prompt.
   - [x] `test_recommendation_service.py` with a **mocked** LLM: made-up ID dropped, duplicate ID removed, fallback on exception, facts come from the dataset not the LLM.
   - [x] One manual live run script (`scripts/try_llm.py`) for quick iteration.

### Deliverables
Schemas, prompts, LLM service, recommendation service, tests. Response models (`app/models/response.py`) were added here, since the service returns them; Phase 4 serves them as-is. Live check script: `python -m scripts.try_llm`.

### Exit criteria
- [x] Live run on 3 preference sets returns ranked results with specific, accurate explanations. *(All ids valid after grounding; explanations cite real ratings, prices, table booking and dishes. Some still describe ambience the data lacks, e.g. "cozy": left for Phase 5 prompt tuning.)*
- [x] Mocked tests prove grounding and fallback behaviour.
- [x] Typical request: one LLM call, a few seconds, a few thousand input tokens. *(3.6–4.4 s; 1,300–4,100 input and 470–680 output tokens with `reasoning_effort=low`.)*

### Decisions made during implementation
- **Strict `json_schema` mode** for `openai/gpt-oss-120b` (Groq lists it as supporting strict mode); automatic switch to JSON object mode if a model rejects it. Replies are always validated with Pydantic.
- **Groq free-tier limit is the main constraint:** this account allows **8,000 tokens per minute** for `gpt-oss-120b`, and a request uses about 2,000–5,000 tokens, so only 1–3 requests fit per minute. On a 429 the SDK waited for the limit to reset (one test request took 38 s). So the SDK's retries are off; the service retries connection errors and 5xx within the `LLM_TIMEOUT_S` budget and sends 429s straight to the fallback. A public demo needs a paid tier, a model with higher limits, or fewer tokens per request (Phase 5/6).
- **`reasoning_effort=low`** (`LLM_REASONING_EFFORT`) cut output tokens by about half with no visible quality loss in the live runs.
- **Top-up rather than return fewer:** if the model returns fewer usable items than `top_n`, the rest come from the pre-ranked list with templated explanations (`ai_generated=false`).
- **Summary hidden if it names a restaurant that isn't shown** (seen live: the model mistyped one id; the item was dropped, but the summary still mentioned it).
- **Replies in English** (edge case P3-32), and no allergen/diet safety claims (P3-45), both set in the system prompt.

### Risks
| Risk | Mitigation |
|---|---|
| LLM invents restaurants or facts | Grounding by ID + facts joined from the dataset (§4.7) |
| Prompt injection through `extras` | Tagged as user data in prompt + grounding (§6.4) |
| Latency too high | Switch to a smaller Groq model, reduce `CANDIDATE_K`, stream later |
| API outage or rate limit (Groq free-tier limits are tight) | Deterministic fallback path; small request cache; paid tier for the deployed demo if needed |
| Model returns invalid or partial JSON | Schema/JSON mode + Pydantic validation + one retry, then fallback |

---

## Phase 4: API + UI

**Goal:** a complete app usable from the browser (§4.8, §4.9, §7). **→ Milestone M2**

### Tasks
1. **API** (`app/main.py`, `app/api/routes.py`, `app/models/response.py`):
   - [x] Load the repository at startup.
   - [x] `GET /health`: status, dataset row count, build date.
   - [x] `GET /meta`: locations, cuisines, budget bands.
   - [x] `POST /recommendations`: request/response exactly as in §7.
   - [x] Error mapping: 422 with suggestions; 200 + empty list + note for no matches; 503 only when the fallback is disabled.
   - [x] CORS for the UI origin; request ID middleware.
   - [x] `tests/test_api.py` with FastAPI `TestClient` (LLM mocked).
2. **UI** (`ui/streamlit_app.py`):
   - [x] Inputs: location dropdown (from `/meta`), budget radio, cuisine multi-select, rating slider, additional preferences text box, results count.
   - [x] Output cards with **Restaurant Name, Cuisine, Rating, Estimated Cost, AI explanation** (the fields the problem statement requires), plus rank badge and highlight chips.
   - [x] AI summary box and relaxation notes above the cards.
   - [x] Loading spinner; friendly empty and error states; label when fallback results are shown.
   - [x] `tests/test_ui.py`: Streamlit `AppTest` with the API faked, plus formatting and client tests.

### Decisions made during implementation
- **Missing or broken dataset:** the API still starts. `/health` answers 503 with the reason, and `/meta` and `/recommendations` answer 503. This makes the problem visible in a deployment instead of a crash loop.
- **One error shape** for every error: `{"code", "message", "issues", "request_id"}`. Pydantic validation errors and preference-matching errors both become `issues` with `field`, `message` and `suggestions`.
- **Request plumbing in one plain-ASGI middleware** (`app/api/middleware.py`): request ID (a well-formed incoming `X-Request-ID` is reused), a body size limit (`MAX_REQUEST_BYTES`, 16 KB; also enforced for chunked bodies), and a generic 500 that carries the request ID, with the details kept in the logs.
- **`/recommendations` is a sync endpoint**, so the blocking LLM call runs in FastAPI's thread pool and doesn't stall other requests.
- **Free-text `extras` is not logged**, only whether it was given (§10.3).
- **The UI only talks to the API** (`ui/api_client.py`, configured by `API_URL`), so the two can be deployed separately. "Anywhere in Bangalore" is the first location option and sends the city name.
- **All displayed text is markdown-escaped**: restaurant names, LLM explanations and notes that echo user input. This stops `*`, `_` and `$` (which Streamlit renders as maths) from being interpreted, and HTML is never enabled.
- **Preferences are in a sidebar form**, so nothing is sent until "Get recommendations" is pressed. Old results are cleared when a new search starts.

### Deliverables
Running API with OpenAPI docs at `/docs`; Streamlit UI.

### Exit criteria
- [x] From a fresh clone: build dataset → start API → start UI → get recommendations in the browser. *(Checked in headless Edge against the live Groq model: 5 AI-ranked cards in 3.2 s.)*
- [x] Every required output field from the problem statement is visible on each card.
- [x] API tests pass. *(30 API tests and 27 UI tests; 333 in total.)*

---

## Phase 5: Quality, Evaluation & Hardening

**Goal:** show that the recommendations are good, and make failures visible and handled (§10, §11).

### Tasks
1. **Evaluation set** (`tests/eval/cases.yaml`): 29 preference sets, each tagged with the edge cases it covers (P5-01 to P5-14):
   - [x] Each budget band, popular and rare cuisines, high min ratings.
   - [x] Soft preferences ("family-friendly", "quick service", "romantic", "good for groups").
   - [x] Edge cases: no matches, typo'd location, very long or adversarial `extras`.
2. **Eval runner** (`tests/eval/run_eval.py`, checks in `tests/eval/checks.py`) using the real model, with automated checks:
   - [x] Grounding: 100% of IDs exist in candidates (checked on the model's raw output, before grounding removes anything).
   - [x] Each explanation references at least one stated preference.
   - [x] No price, rating or cuisine in explanations that contradicts the dataset; ambience/service claims the data can't support are flagged unless hedged.
   - [x] Records latency p50/p95 and tokens per case.
   - [x] Get agreement on the cost of each run before running it repeatedly: `--dry-run` prints a token and cost estimate; a live run needs `--yes` or a typed "y". *(Full set: 26 API calls, ~112k tokens, about $0.05 on `gpt-oss-120b`.)*
3. **Prompt iteration:** adjust the system prompt based on eval failures; re-run; keep a short changelog of prompt versions and scores.
   - [x] Three versions so far, logged with scores in [`tests/eval/prompt-changelog.md`](../tests/eval/prompt-changelog.md). v2: short candidate ids (`c1`...), the model returns name + id, stricter no-vibe/no-speed rule. v3: a reminder next to the user's free text.
   - [ ] Full 29-case run of v3 (the subset runs fit the free tier's ~200k tokens/day; the full re-run didn't on 2026-12-13).
4. **Model/latency tuning:** compare the large and small Groq models (and temperature) on the eval set; pick the fastest that holds quality.
   - [ ] Not started: run the full set with `--model openai/gpt-oss-20b` (and `--temperature`, `--reasoning-effort` variants) after the v3 full run. Each full run is ~110k tokens, so on the free tier one run per day.
5. **Observability:** structured JSON logs per request (§10.3); no secrets logged.
   - [x] `app/logging_config.py`: JSON (default) or text lines (`LOG_FORMAT`); the request ID is attached to every line, including service and LLM-client lines.
   - [x] One `recommendation` line per request: filters, counts, relaxations, `llm_used`, fallback reason, tokens, latency. `extras` is logged only as a character count.
   - [x] Anything that looks like a Groq key (`gsk_...`) is masked in every log line, as a last safeguard.
   - [x] `/health` reports running totals: requests, fallback rate and reasons, cache hits, tokens (P5-34, P5-35).
6. **Hardening:**
   - [x] Input limits verified: `extras` > 300 characters → 422; body > `MAX_REQUEST_BYTES` → 413 (`tests/test_hardening.py`, and by hand).
   - [x] CORS locked down: exact origins only, `"*"` refused at startup; preflight from an unknown origin → 400.
   - [x] Fallback manually tested by disabling credentials: with no key and with an invalid key, the API returns dataset-ranked results with templated explanations (`llm_used=false`), and the key never appears in the logs.
7. **Optional:** LRU cache for identical normalized requests.
   - [x] `app/services/cache.py`: thread-safe LRU with a time limit (`CACHE_SIZE`, `CACHE_TTL_S`). The key is built from the normalized preferences (cuisines sorted and lowercased) plus the dataset build date. Fallback answers are not cached.

### Decisions made during implementation
- **Two kinds of check:** *gates* decide pass/fail (grounding 100%, explanation pass rate ≥ 90%, expected behaviour per case, p95 ≤ 8 s, every LLM case answered by the model). Addressing the user's extras and soft-preference lift are only *reported*: they measure quality, but a literal keyword check can't decide them reliably (P5-21).
- **Checks are literal on purpose**, with keyword lists per case for synonyms, and every flagged case is printed in full in the report for a person to review.
- **Rate limits are waited out** in the runner (it reads the reset time from Groq's error and retries the case), so a run on the free tier is slow but complete rather than full of fallbacks.
- **Each run writes** `tests/eval/results/<time>_<model>.json` (all outputs) and a `.md` report, both recording model, temperature, prompt hash and dataset build date (P5-23, P5-24).
- **The response cache is off in eval runs**, so every case reaches the model.
- **Eval runs on Groq's free tier** (confirmed from the rate-limit headers: 8,000 tokens/min, 1,000 requests/day), so they cost nothing; the runner's dollar figure is the list price for reference.
- **Short ids instead of hash ids in the prompt** (found by the first run): the model invented ids and put explanations on the wrong card. Now the model sees `c1`...`c25` and returns each pick's name before its id; the service maps ids back, trusts the name when name and id disagree, and replaces an explanation that describes a different restaurant with the template. Grounding and attribution went to 100%.
- **Attribution is reported, not gated:** picks whose name and id disagree, and explanations about another restaurant, are counted from the raw model output (`attribution_rate`), since the service repairs both before anything is shown.

### Deliverables
Eval set and runner, eval results report, tuned prompt, logging.

### Exit criteria
- [ ] Grounding 100% on the eval set; explanation checks pass on ≥90% of cases, with failures reviewed. *(Grounding 100% since v2. Explanation pass: 58% on the full v1 run; v3 fixed 4 of the 5 cases still failing, but needs a full run to confirm ≥90%. All failures so far were reviewed: unhedged vibe/speed claims, plus the v1 id mix-ups.)*
- [x] p95 latency acceptable for a demo (target: under ~8 s). *(p95 4.3–4.7 s, p50 2.2–3.5 s across all runs.)*
- [x] Fallback path verified manually. *(No key and invalid key, against the running API.)*

---

## Phase 6: Packaging & Deployment

**Goal:** a reachable demo and clear docs. **→ Milestone M3**

### Tasks
- [x] Dockerfile(s) for API and UI (or a single image); bake in the processed Parquet or build it on startup.
  - One image (`Dockerfile`) runs either service through `docker/start.sh api|ui`. The dataset is baked in at build time; see decisions below.
- [x] `docker-compose.yml` for running locally with one command (`docker compose up --build`), with health checks; the UI waits for a healthy API.
- [ ] Deploy to a host (Render / Railway / Fly.io / small VM; Streamlit Community Cloud for a UI-only variant).
  - [x] `render.yaml` Blueprint for two Render web services (API + UI), steps in the README "Deploy" section.
  - [ ] Create the services in a Render account and record the URL (needs the project owner's account; the repository also needs a first commit and a remote).
- [ ] Store `GROQ_API_KEY` in the host's secret manager. *(The Blueprint marks it `sync: false`, so Render asks for it at setup and it is never in the repo; done when the deploy happens.)*
- [x] Final `README.md`: overview, architecture diagram link, setup, run, test, eval, known limitations (Bangalore-only data), future work.
- [x] Record a short demo (screenshots or GIF) for the README: `docs/demo/01-preferences.png`, `docs/demo/02-results.png` (captured in headless Edge against the live Groq model).

### Decisions made during implementation
- **One image, two commands** rather than two Dockerfiles: the API and UI share all dependencies, and one build serves both Compose services and both Render services.
- **Dataset baked in at build time, not built on startup:** a container never downloads from Hugging Face at run time, and starts in seconds. If `data/processed/` has a build it is copied; otherwise the build stage installs `datasets` and builds it. Either way the build loads the dataset with the app's own repository and fails if it can't, so a broken dataset never ships.
- **Lean runtime image:** `requirements-runtime.txt` leaves out `datasets` (only the dataset builder needs it) and the test tools; `requirements.txt` includes it with `-r`. `constraints.txt` pins the direct dependencies to the versions the 385 tests passed with. Python 3.14 in the image, the same as local development.
- **Container hygiene:** runs as a non-root user; `.dockerignore` keeps `.env`, `.git`, `.venv`, `data/raw`, tests and docs out of the build context; settings come only from environment variables. `.gitattributes` keeps `start.sh` on LF line endings, and the Dockerfile also strips CRLF in case.
- **`$PORT` honoured** (Render, Railway and Fly.io set it); defaults 8000 (API) and 8501 (UI). Streamlit runs headless with usage stats off and the developer toolbar hidden (`--client.toolbarMode minimal`).
- **UI → API over the public URL on Render:** the UI calls the API from its server, so no CORS entry is needed. The URL is set by hand after the API's first deploy, because free Render instances can't receive private-network traffic. UI timeouts are raised (`UI_REQUEST_TIMEOUT_S=90`, `META_TIMEOUT_S=60`) to cover free instances waking up.
- **Streamlit Community Cloud not used:** the UI needs the API, and running both on one host keeps the architecture's split (§4.8–§4.9).

### Deliverables
Docker setup, deployed URL, final README, demo assets.

### Exit criteria
- [ ] A new user can run the app locally from the README alone. *(Local, non-Docker path re-checked: `docker/start.sh api` and `ui` started both services and the browser got 5 AI-ranked cards. The Docker build itself is untested: Docker isn't installed on the development machine, so `docker compose up --build` still needs a first run.)*
- [ ] The deployed demo returns recommendations end to end. *(Waiting on the Render deploy.)*

---

## Traceability: Problem Statement → Plan

| Requirement (problemStatement.md) | Phase | Architecture ref |
|---|---|---|
| Load & preprocess Zomato dataset from Hugging Face | 1 | §4.1 |
| Extract name, location, cuisine, cost, rating | 1 | §4.1, §5.1 |
| Collect location, budget, cuisine, min rating, extras | 2, 4 | §4.3, §4.9 |
| Filter & prepare data based on user input | 2 | §4.4 |
| Pass structured results into an LLM prompt | 3 | §4.5, §6 |
| Prompt that helps the LLM reason and rank | 3, 5 | §6 |
| LLM ranks restaurants | 3 | §4.6 |
| LLM explains why each fits | 3 | §4.6, §6.2 |
| LLM summarizes choices (optional) | 3 | §4.6 (`summary`) |
| Display name, cuisine, rating, cost, AI explanation | 4 | §4.9, §7 |

---

## Definition of Done (whole project)

- [ ] All problem-statement requirements covered (table above).
- [ ] Unit, service and API tests pass; eval run documented.
- [ ] No recommendation ever shows a restaurant missing from the dataset.
- [ ] App works when the LLM fails (fallback results).
- [ ] No secrets in the repository.
- [ ] README lets a new developer run, test and deploy the project.
