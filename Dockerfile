# syntax=docker/dockerfile:1
#
# One image for both services:
#   docker run -p 8000:8000 --env-file .env restaurant-recommender        # API
#   docker run -p 8501:8501 -e API_URL=... restaurant-recommender ui      # UI
#
# The processed dataset is baked in. If data/processed/ holds a built dataset it is
# copied; otherwise it is built here from Hugging Face (needs network at build time).

ARG PYTHON_VERSION=3.14

# --- base: runtime dependencies only -------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv
COPY requirements-runtime.txt constraints.txt ./
RUN pip install -r requirements-runtime.txt -c constraints.txt

# --- data: use the local dataset, or build it, then check it loads -------------
FROM base AS data
COPY app ./app
COPY ingestion ./ingestion
COPY data/processed ./data/processed
RUN if [ ! -f data/processed/restaurants.parquet ] || [ ! -f data/processed/metadata.json ]; then \
        echo "No processed dataset in the build context: building it from Hugging Face" \
        && pip install "datasets>=3.0" -c constraints.txt \
        && python -m ingestion.build_dataset; \
    fi \
    && python -c "from app.config import get_settings; from app.data.repository import RestaurantRepository as R; s = get_settings(); r = R.from_files(s.data_path, s.metadata_path); print(f'dataset ok: {len(r)} restaurants, built {r.built_at}')"

# --- runtime ---------------------------------------------------------------------
FROM base AS runtime
RUN useradd --create-home --uid 10001 appuser
COPY app ./app
COPY ui ./ui
COPY .streamlit ./.streamlit
COPY scripts ./scripts
COPY docker/start.sh ./docker/start.sh
# Strip Windows line endings in case the repo was checked out with CRLF.
RUN sed -i 's/\r$//' docker/start.sh
COPY --from=data /srv/data/processed ./data/processed

USER appuser
# Settings come from the environment (the host's secret manager or --env-file);
# no .env file is copied into the image.
ENV LOG_FORMAT=json
EXPOSE 8000 8501
ENTRYPOINT ["sh", "/srv/docker/start.sh"]
CMD ["api"]
