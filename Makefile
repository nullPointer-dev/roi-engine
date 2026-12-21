# Commands for the Transaction ROI Engine. The frontend needs Node 24 (frontend/.nvmrc).
.PHONY: install run web seed test lint bench schema openapi train evaluate validate up down demo demo-reset demo-check screenshots screenshots-stack gif llm-status llm-probe summarise-week judge-day evaluate-judge

FRONTEND := $(wildcard frontend/package.json)

install:
	uv sync --all-extras
ifneq ($(FRONTEND),)
	cd frontend && npm ci
endif

run:
	uv run uvicorn roi_api.main:app --reload --port 8000

web:
	cd frontend && npm run dev

seed:
	uv run roi db upgrade
	uv run roi seed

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

openapi:
	uv run python scripts/export_openapi.py
	cd frontend && npm run gen:api

train:
	uv run python scripts/train.py

evaluate:
	uv run python scripts/evaluate.py

validate:
	uv run roi config validate configs

up:
	docker compose up --build

down:
	docker compose down

# The demo stack for recording: the key from .env at run time (live judging), the seeded
# data and judge cache, the demo clock, and Live mode at 0.3 transactions a second per
# industry. It snapshots the freshly seeded database, again whenever the files it was built
# from change (data/demo-snapshot.json holds their fingerprint); demo-reset restores it in
# seconds (bought judge verdicts are kept) and refuses a stale one; demo-check says what
# is ready.
demo:
	sh scripts/demo.sh up

demo-reset:
	sh scripts/demo.sh reset

demo-check:
	uv run python scripts/demo_check.py

# The README's screenshots: every tab at 1280x800 and Overview at 390 px, captured with
# Playwright (a capture tool, not tests) from the keyless self-contained image.
screenshots:
	sh scripts/screenshots.sh

# The three screenshots taken from the running keyed stack (make demo), read-only: Review
# with the judge's budget, a judge-decided receipt, and a version's value changes with the
# penalty slider moved (client-side only: nothing is checked or published).
SHOTS_TXN ?= cha-7-0028750
SHOTS_DIFF ?= 4
screenshots-stack:
	cd frontend && SHOTS_ONLY=4-transactions,6-config,7-review SHOTS_TXN=$(SHOTS_TXN) \
	  SHOTS_DIFF=$(SHOTS_DIFF) node scripts/screenshots.mjs http://localhost:8080

# The README's GIF, cut from the recording: make gif VIDEO=rec.mp4 START=01:12 SECONDS=12
# (at most 15 s; the width steps down until it is under 5 MB).
gif:
	VIDEO="$(VIDEO)" START="$(START)" SECONDS="$(SECONDS)" OUT="$(or $(OUT),docs/demo.gif)" sh scripts/gif.sh

# The scripts that read .env (the network LLM scripts); the API container also gets the
# key from it at run time, through docker compose. ARGS passes options through.
# llm-status spends no request (checking the budget must never spend it); llm-probe adds
# one structured-output call to the top free model, which is one request of the day.
llm-status:
	uv run --env-file .env python scripts/llm_status.py --no-probe $(ARGS)

llm-probe:
	uv run --env-file .env python scripts/llm_status.py $(ARGS)

# The weekly summary: at most 7 requests (one per industry), from the running API's
# figures, before judge-day on the morning it is due. ARGS="--dry-run" asks nothing.
summarise-week:
	uv run --env-file .env python scripts/summarise_week.py $(ARGS)

# Once each morning after 05:30 IST: today's free-tier allowance, spent on judge verdicts.
judge-day:
	uv run --env-file .env python scripts/judge_day.py $(ARGS)

# From the committed cache only: no key, no network.
evaluate-judge:
	uv run python scripts/evaluate_judge.py
