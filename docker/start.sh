#!/bin/sh
# Starts one service from the image: `api` (default) or `ui`.
# PORT is set by most hosts (Render, Railway, Fly.io); the defaults suit docker compose.
set -eu

service="${1:-api}"

case "$service" in
  api)
    exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}" --no-server-header
    ;;
  ui)
    exec streamlit run ui/streamlit_app.py \
      --server.address 0.0.0.0 \
      --server.port "${PORT:-8501}" \
      --server.headless true \
      --client.toolbarMode minimal \
      --browser.gatherUsageStats false
    ;;
  *)
    # Anything else runs as a command, e.g. `docker run IMAGE python -m scripts.check_llm`.
    exec "$@"
    ;;
esac
