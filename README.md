# AI-Powered Restaurant Recommendation System

Suggests restaurants from the Zomato dataset based on a user's location, budget, cuisine, minimum rating and free-text preferences. Code filters the data; an LLM served by Groq ranks the shortlist and explains each pick. Every restaurant shown is a real row from the dataset, and the app still answers, with plain templated explanations, when the LLM is unavailable.

![Results for Indiranagar, medium budget, Italian, "family-friendly, good for groups"](docs/demo/02-results.png)

- Problem statement: [problemStatement.md](docs/problemStatement.md)
- Architecture: [architecture.md](docs/architecture.md) (diagrams in §2)
- Implementation plan: [implementation-plan.md](docs/implementation-plan.md)
- Edge cases: [edge-case.md](docs/edge-case.md)

**Status:** Phases 0–6 built. Open items: a full eval run of prompt v3 and the model comparison (Phase 5), and the hosted deployment itself (Phase 6), which needs a Render account (see [Deploy](#deploy)).

## How it works

```mermaid
flowchart LR
    UI[Streamlit UI] -->|POST /recommendations| API[FastAPI]
    API --> F[Filter + relax<br/>pandas, no LLM]
    F -->|top 25 candidates| L[Groq LLM<br/>rank + explain]
    L -->|ids + explanations| G[Grounding:<br/>drop unknown ids,<br/>join facts from data]
    F -. LLM fails .-> FB[Fallback:<br/>pre-ranked list,<br/>templated text]
    G --> API
    FB --> API
```

1. **Filter** (`app/services/filter_service.py`): location, budget, cuisine and rating filters on the cleaned dataset; if too few match, rules are relaxed one step at a time and the UI says which.
2. **Rank and explain** (`app/llm/`): the top 25 candidates go to the LLM as compact JSON; it returns a ranked list with an explanation per pick.
3. **Ground** (`app/services/recommendation_service.py`): ids the model made up are dropped, and the name, rating, cost and cuisine on each card come from the dataset, never from the model.

## Quick start with Docker

Needs Docker with Compose v2.24 or later.

```bash
cp .env.example .env        # optional: add GROQ_API_KEY for AI explanations
docker compose up --build
```

Open the UI at <http://localhost:8501>. The API is at <http://localhost:8000> (interactive docs at `/docs`).

The image contains the processed dataset. If `data/processed/` already holds a build, it is copied in; otherwise the build step downloads the data from Hugging Face and builds it, which needs network access and adds a few minutes. The build fails early if the dataset can't be loaded.

One image runs either service:

```bash
docker build -t restaurant-recommender .
docker run -p 8000:8000 --env-file .env restaurant-recommender                          # API
docker run -p 8501:8501 -e API_URL=http://host.docker.internal:8000 restaurant-recommender ui   # UI
docker run --env-file .env restaurant-recommender python -m scripts.check_llm            # check the Groq key
```

Settings come only from environment variables (or `--env-file`); `.env` is never copied into the image.

## Local setup (without Docker)

Requires Python 3.11+ (tested on 3.14).

```bash
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# Windows (Git Bash):    source .venv/Scripts/activate
# macOS / Linux:         source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

`requirements.txt` installs everything: runtime, dataset builder and test tools. `requirements-runtime.txt` is the runtime subset the Docker image uses, and `constraints.txt` pins the versions the tests last passed with.

### Groq API key

Create a key at <https://console.groq.com/keys> and set `GROQ_API_KEY` in `.env`. Without a key the app still runs, but shows fallback (non-AI) results.

Check that the key works:

```bash
python -m scripts.check_llm
```

If the check succeeds but takes ~20 s, IPv6 is probably broken on your network: set `LLM_FORCE_IPV4=true` in `.env`.

### Build the dataset

```bash
python -m ingestion.build_dataset            # uses data/raw/zomato_raw.parquet if it exists
python -m ingestion.build_dataset --refresh  # re-download from Hugging Face first
```

This downloads [ManikaSaini/zomato-restaurant-recommendation](https://huggingface.co/datasets/ManikaSaini/zomato-restaurant-recommendation), cleans it, and writes:

- `data/processed/restaurants.parquet`: one row per restaurant (schema in [ingestion/schema.py](ingestion/schema.py))
- `data/processed/metadata.json`: locations, cuisines, budget bands, counts and a build report

Re-running gives identical output. If a download fails, the cached raw snapshot is used. The build stops with an error if required columns are missing or too few rows survive.

**What cleaning does:** parses ratings (`"4.1 /5"`, `"NEW"`, `"-"`) and costs (`"1,200"`), repairs garbled names (`CafÃÂ…©` → `Café`), fills missing locations from the listing area, groups costs into low (≤ ₹500), medium (₹501–1,500) and high (> ₹1,500) bands, and merges duplicates. The raw data repeats each restaurant once per listing category and area; we keep the copy with the most votes and merge the categories and areas.

Latest build: 51,717 raw rows → **12,459 restaurants**, 93 locations, 106 cuisines.

### Run the app

Build the dataset first, then start the API and the UI in two terminals:

```bash
uvicorn app.main:app --reload            # API on http://localhost:8000 (docs at /docs)
streamlit run ui/streamlit_app.py        # UI on http://localhost:8501
```

The UI finds the API through `API_URL` (default `http://localhost:8000`).

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status, dataset row count, build date and running totals (requests, fallback rate, tokens). Answers **503** with the reason if the dataset is missing or unreadable |
| `GET /meta` | Locations, cuisines and budget bands for the UI |
| `POST /recommendations` | Preferences in, ranked recommendations out ([architecture.md §7](docs/architecture.md)) |

```bash
curl -X POST http://localhost:8000/recommendations -H "content-type: application/json" \
  -d '{"location": "Indiranagar", "budget": "medium", "cuisines": ["Italian"], "min_rating": 4, "extras": "family-friendly", "top_n": 5}'
```

All errors share one shape: `{"code", "message", "issues", "request_id"}`. Unknown locations or cuisines give **422** with suggestions; no matches give **200** with an empty list and a note; **413** means the request body is too large; **503** means the dataset is not loaded, or the LLM failed while `ENABLE_FALLBACK=false`. Every response carries an `X-Request-ID` header that matches the server logs.

## Deploy

[render.yaml](render.yaml) is a Render Blueprint that deploys two web services from the same Dockerfile: `restaurant-api` and `restaurant-ui`.

1. Push the repository to GitHub or GitLab. Commit `data/processed/` too, so the image uses that exact dataset build instead of rebuilding it from Hugging Face.
2. In Render: **New → Blueprint**, pick the repository.
3. When asked, set `GROQ_API_KEY` on `restaurant-api`. It is stored in Render's secret store, not in the repository.
4. After the API's first deploy, copy its public URL (e.g. `https://restaurant-api-xxxx.onrender.com`) into `API_URL` on `restaurant-ui`, and redeploy the UI.
5. Open the UI's URL. `https://<api>/health` should show `"status": "ok"` and `"llm_configured": true`.

Things to know:

- **The UI calls the API from its own server**, not from the browser, so the API needs no CORS entry for the UI.
- **Free instances sleep when idle.** The first request after a sleep can take about a minute; the blueprint raises the UI's timeouts to cover it.
- **Groq's free tier allows about 8,000 tokens per minute** for `openai/gpt-oss-120b`, and one request uses 2,000–5,000, so only 1–3 AI answers fit per minute. Beyond that, users get fallback results (still correct, without AI explanations). For a demo with more traffic, use a paid Groq tier or a model with higher limits (`LLM_MODEL`). The response cache (`CACHE_SIZE`, `CACHE_TTL_S`) helps with repeated searches.
- **Other hosts:** the image works on any container host. It listens on `$PORT` (default 8000 for the API, 8501 for the UI); start the UI with the argument `ui`. Health checks: `/health` (API), `/_stcore/health` (UI).

## Tests

```bash
pytest
```

Unit, service, API and UI tests run offline: the LLM is mocked and nothing calls Groq.

## LLM evaluation

`tests/eval/` holds 29 preference sets and a runner that calls the real model and checks grounding, explanation accuracy, unsupported claims and latency.

```bash
python -m tests.eval.run_eval --dry-run                 # token and cost estimate, no API calls
python -m tests.eval.run_eval --yes                     # full run
python -m tests.eval.run_eval --cases soft_romantic,rare_burmese --yes   # a subset
python -m tests.eval.run_eval --model openai/gpt-oss-20b --yes
```

Each run writes a JSON file with every output and a Markdown report to `tests/eval/results/`. Prompt versions and their scores are in [prompt-changelog.md](tests/eval/prompt-changelog.md). So far: grounding 100% since prompt v2; p95 latency 4.3–4.7 s. The explanation pass rate still needs a full run of v3 to confirm it reaches the 90% target.

## Configuration

All settings live in [app/config.py](app/config.py) and can be overridden with environment variables or `.env`; see [.env.example](.env.example). Invalid values stop the app at startup with a message naming the setting.

## Project layout

```
app/          FastAPI backend (config, api, models, data, services, llm)
ingestion/    Dataset download and cleaning
ui/           Streamlit front end; talks to the API only (api_client.py)
scripts/      Credential check and manual try-out scripts
tests/        Unit/API/UI tests; tests/eval for LLM evaluation
docker/       Container start script (api | ui)
data/raw/     Cached raw dataset (git-ignored)
data/processed/  Clean Parquet + metadata (rebuilt by ingestion; baked into the image)
docs/         Problem statement, architecture, plan, edge cases, demo screenshots
```

## Known limitations

- **Bangalore only.** Every restaurant in the dataset is in Bangalore, so searches for other cities (e.g. Delhi) have no data. Locations are Bangalore neighbourhoods such as Indiranagar or Koramangala 5th Block.
- **Budget skew.** With the default bands, 72% of restaurants are "low", 25% "medium" and only 2% "high" (287 restaurants). Bands can be changed with `BUDGET_LOW_MAX` / `BUDGET_MEDIUM_MAX`.
- **Snapshot data.** Ratings, costs and restaurants reflect an old Zomato export, not live data.
- **No ambience or service data.** The dataset can't confirm "romantic", "quiet" or "quick service"; the model is told to hedge such claims ("may", "likely"), and the eval flags unhedged ones.
- **Groq free-tier rate limits** (see [Deploy](#deploy)): under load, users see fallback results.
- 3,002 restaurants have no rating (648 marked "NEW"), 66 have no cost and 20 have no cuisine. They are kept but excluded when a matching filter is used.
- Similar cuisines are not merged (e.g. "Afghan" and "Afghani").

## Future work

- **More cities:** add data sources mapped to the same clean schema.
- **Semantic matching:** embed dishes, restaurant type and review snippets so soft preferences ("rooftop", "cozy") are matched from data, not guessed.
- **Review-aware explanations:** summarize reviews offline into short per-restaurant highlights.
- **Conversational refinement:** follow-ups such as "show cheaper ones".
- **Streaming** the LLM answer to the UI to cut perceived latency.
