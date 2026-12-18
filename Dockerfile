# Backend image: the engine, the API, the CLI and the ML extra.
# Embeddings run on ONNX Runtime (fastembed), so there is no PyTorch in the image.
# Three stages:
#   build    uv resolves everything and bakes the MiniLM model in
#   runtime  the virtualenv, the code and the baked model (docker compose uses this,
#            with Postgres, seeding at start)
#   deploy   the last stage, which Render builds: runtime plus a SQLite demo database
#            seeded and pre-computed at build time, with no network, so a 0.1 CPU,
#            512 MB server starts in seconds

FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_HTTP_TIMEOUT=120 UV_PYTHON_DOWNLOADS=never
WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra api --extra cli --extra ml --no-install-project

COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra api --extra cli --extra ml

# Bake the MiniLM ONNX model in, so the first start needs no download.
ENV FASTEMBED_CACHE_PATH=/app/.cache/fastembed
RUN /app/.venv/bin/python -c "from roi_engine.loops.embedding import load_similarity as l; assert l().name == 'embedding'"


FROM python:3.12-slim AS runtime
ENV PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH" FASTEMBED_CACHE_PATH=/app/.cache/fastembed
WORKDIR /app
RUN useradd --create-home app

COPY --from=build /app/.venv ./.venv
COPY --from=build --chown=app /app/.cache ./.cache
COPY --from=build /app/src ./src
COPY configs ./configs
COPY alembic.ini ./
COPY alembic ./alembic
COPY scripts ./scripts
COPY models ./models
RUN mkdir -p /app/data && chown app /app/data

USER app
EXPOSE 8000
CMD ["uvicorn", "roi_api.main:app", "--host", "0.0.0.0", "--port", "8000"]


FROM runtime AS deploy
# The demo database is part of the image. Render's filesystem is ephemeral, so any
# change made in the demo is gone when the server restarts or sleeps, by design.
ENV DATABASE_URL=sqlite:////app/data/demo.db \
    SEED_SCALE=0.25 \
    DEMO_END_DATE=2026-12-15 \
    HF_HUB_OFFLINE=1 \
    WARM_MODELS=0 \
    LIVE_RATE=0.1 \
    OMP_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2
# LIVE_RATE: Live mode's transactions per second per industry, measured on this image
# under the free limits (docs/measurements/live-deploy.txt): 0.1 keeps up with one viewer
# per industry with CPU to spare; 0.2 saturates the 0.1 CPU.
RUN roi db upgrade && roi seed && roi precompute
# One worker: a 512 MB instance holds one copy of everything. PORT is Render's (10000).
CMD ["sh", "-c", "exec uvicorn roi_api.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
