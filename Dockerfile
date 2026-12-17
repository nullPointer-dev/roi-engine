# Backend image: the engine, the API, the CLI and the ML extra (CPU-only PyTorch).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/app/.venv PYTHONUNBUFFERED=1 \
    UV_HTTP_TIMEOUT=120 UV_CONCURRENT_DOWNLOADS=4
WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra api --extra cli --extra ml --no-install-project

COPY src ./src
COPY configs ./configs
COPY alembic.ini ./
COPY alembic ./alembic
COPY scripts ./scripts
COPY models ./models
RUN uv sync --frozen --no-dev --extra api --extra cli --extra ml

ENV PATH="/app/.venv/bin:$PATH" HF_HOME=/app/.cache/huggingface
# Bake the MiniLM model into the image, so the first start needs no download.
RUN python -c "from roi_engine.loops.embedding import load_similarity as l; assert l().name == 'embedding'"
RUN useradd --create-home app && mkdir -p /app/data && chown -R app /app/data /app/.cache
USER app
EXPOSE 8000
CMD ["uvicorn", "roi_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
