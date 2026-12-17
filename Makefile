# Commands for the Transaction ROI Engine. Frontend steps run once frontend/ exists (phase 3).
.PHONY: install run seed test lint bench schema validate up down

FRONTEND := $(wildcard frontend/package.json)

install:
	uv sync --all-extras

run:
	uv run uvicorn roi_api.main:app --reload --port 8000

seed:
	@echo "Seeding needs the database and the demo data generator, which arrive in phase 2."

test:
	uv run pytest --cov
ifneq ($(FRONTEND),)
	cd frontend && npm test
endif

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy
	uv run roi config validate configs > /dev/null
ifneq ($(FRONTEND),)
	cd frontend && npm run lint && npm run typecheck
endif

bench:
	uv run python scripts/bench.py

schema:
	uv run python scripts/export_schema.py

validate:
	uv run roi config validate configs

up:
	docker compose up --build

down:
	docker compose down
