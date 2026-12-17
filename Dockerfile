# Backend image: the engine, the API and the CLI. Phase 2 adds the database and seeding.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/app/.venv PYTHONUNBUFFERED=1
WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra api --extra cli --no-install-project

COPY src ./src
COPY configs ./configs
RUN uv sync --frozen --no-dev --extra api --extra cli

ENV PATH="/app/.venv/bin:$PATH"
RUN useradd --create-home app
USER app
EXPOSE 8000
CMD ["uvicorn", "roi_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
