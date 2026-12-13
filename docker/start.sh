#!/bin/bash
# Run the API (inside the container only) and the web app (public). If either one stops,
# the container stops too, so the host restarts it instead of serving a broken page.
set -u

uvicorn sql_analyst.api.main:app --host 127.0.0.1 --port 8000 &
api=$!

# The API loads the embedding model first; don't show a page that can't answer yet.
until python -c "import httpx; httpx.get('http://127.0.0.1:8000/health').raise_for_status()" 2>/dev/null; do
    kill -0 "$api" 2>/dev/null || { echo "The API failed to start." >&2; exit 1; }
    sleep 1
done

ANALYST_API_URL=http://127.0.0.1:8000 streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port "${PORT:-7860}" \
    --server.headless true &

wait -n
exit 1
