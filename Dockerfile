# One image with the API and the web app. Build data/olist.db first (scripts/build_db.py):
#
#   docker build -t sql-analyst .
#   docker run --rm -p 7860:7860 --env-file .env sql-analyst
#
# API keys are passed when it runs, never stored in the image.
FROM python:3.12-slim

# Hugging Face Spaces runs containers as user 1000; a non-root user is good practice anyway.
RUN useradd -m -u 1000 user
WORKDIR /app

# Slow, rarely changing layers first, so code changes rebuild in seconds.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
RUN mkdir -p src/sql_analyst && touch README.md src/sql_analyst/__init__.py \
    && pip install --no-cache-dir -e ".[app,embeddings]"

# Download the embedding model now, so starting up needs no network for it.
ENV HF_HOME=/app/.cache/huggingface HF_HUB_DISABLE_TELEMETRY=1
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')" \
    && chown -R user /app/.cache
ENV HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

COPY data/olist.db data/olist.db
COPY .streamlit .streamlit
COPY docker docker
COPY src src
COPY app app

USER user
EXPOSE 7860
HEALTHCHECK --start-period=60s CMD python -c "import os, httpx; httpx.get('http://127.0.0.1:' + os.getenv('PORT', '7860') + '/_stcore/health').raise_for_status()"
CMD ["bash", "docker/start.sh"]
