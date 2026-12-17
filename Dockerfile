# Backend image: the engine, the API, the CLI and the ML extra.
# Embeddings run on ONNX Runtime (fastembed), so there is no PyTorch in the image.
# Two stages: the builder has uv and resolves everything; the runtime stage gets only
# the virtualenv, the code and the baked model.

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


FROM python:3.12-slim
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
