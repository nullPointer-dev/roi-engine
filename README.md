# Transaction ROI Engine

[![CI](https://github.com/nullPointer-dev/roi-engine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nullPointer-dev/roi-engine/actions/workflows/ci.yml)

Organisations can't tell what each transaction they process returns: cost sits at the team or system level, and the business impact of an outcome isn't measured.
This engine scores every transaction on its outcome (success, wrong, looped, errored or no answer), the infra and labour cost it caused, and the value or penalty of that outcome. From those it gives a net return and an ROI per transaction, aggregated by journey, channel, team and time.
Everything industry-specific lives in versioned YAML under `configs/`, so the same engine runs a support chatbot, a voice agent, insurance claims, hospital admin, supply chain, e-commerce and an industry added from one file.

![Overview](docs/screenshots/1-overview.png)

| | | |
|---|---|---|
| ![Flows](docs/screenshots/2-flows.png) | ![Compare](docs/screenshots/3-compare.png) | ![Transactions and a receipt](docs/screenshots/4-transactions.png) |
| ![Costs](docs/screenshots/5-costs.png) | ![Config](docs/screenshots/6-config.png) | ![Review](docs/screenshots/7-review.png) |

## Run it locally

### Prerequisites

- **With Docker:** Git, and Docker with Compose v2. The images take about 1.6 GB of disk.
- **Without Docker:** Git, [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 if you don't have it), and Node 24 with npm (`frontend/.nvmrc`).

### A. With Docker (recommended)

Postgres, the API and the dashboard start with one command:

```bash
git clone https://github.com/nullPointer-dev/roi-engine.git
cd roi-engine
docker compose up --build
```

The dashboard is on http://localhost:8080, and the API and its docs are on http://localhost:8000/docs.

The first start does four things. Timed on my laptop from a fresh clone:
1. **Builds the images**, with the MiniLM embedding model baked in, so nothing is downloaded at run time: 103 s with `--no-cache`, with the base images already pulled. A first build also downloads those.
2. **Starts Postgres**, then the API applies its migrations: about 5 s.
3. **Seeds the simulated data:** 90 days of transactions across the seven industries (54,827 of them), scored, with their monthly bills: about 2.5 minutes.
4. **Starts the dashboard** once the API is healthy. In all, http://localhost:8080 answered 169 s after `docker compose up`.

Then the API warms its caches in the background for about a minute, so the first Overview can take that long to load. After that, each tab loaded in 2 to 4 s.

Later starts skip the seed, so the stack is up in about 10 s.

To stop it, press Ctrl+C or run `docker compose down`. To start from scratch, run `docker compose down -v`: it drops the database, so the next start seeds again. `make up` and `make down` are shortcuts.

### B. Without Docker

Run every command from the repo root.

**Database.** A SQLite file (`roi.db`) by default, so no database server is needed. To use Postgres instead, start one and export its URL before every backend command:

```bash
docker run -d --name roi-postgres -e POSTGRES_USER=roi -e POSTGRES_PASSWORD=roi -e POSTGRES_DB=roi -p 5432:5432 postgres:17-alpine
export DATABASE_URL=postgresql+psycopg://roi:roi@localhost:5432/roi
```

**Backend:**

```bash
uv sync --all-extras
uv run roi db upgrade
uv run roi seed
uv run uvicorn roi_api.main:app --port 8000
```

`uv sync` took 21 s from an empty cache, and the seed 88 s on SQLite (109 s on Postgres). The first seed downloads the MiniLM embedding model (87 MB) from Hugging Face into fastembed's cache in the system temp folder. Without a network the seed still runs, and loop detection falls back to difflib.

**Frontend**, in a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

It runs on http://localhost:5173 and proxies `/api` to http://localhost:8000 (set `API_URL` to change that).

**Make shortcuts:** `make install` (both installs), `make seed` (migrate and seed), `make run` (the API, with reload) and `make web` (the dashboard).

**Settings.** The API reads environment variables only, not `.env`; the defaults are in `.env.example`. Docker compose sets `DEMO_CLOCK=1`, which stamps Live mode's transactions on the last seeded day, so they show in December 2026. Export `DEMO_CLOCK=1` before starting the API to get the same.

### URLs and ports

| | With Docker | Without Docker |
|---|---|---|
| Dashboard | http://localhost:8080 | http://localhost:5173 |
| API and its docs | http://localhost:8000/docs | http://localhost:8000/docs |
| Database | Postgres inside compose (`db:5432`, not published on the host) | `roi.db` in the repo root, or your `DATABASE_URL` |

### Optional: the LLM judge

Everything works without a key: the judge's verdicts committed in `models/` are applied when the data is seeded. Without a key, the Ask the judge now button on a waiting transaction is disabled and says why: live judging is off, so the transaction waits for the judge or a person.

With a free OpenRouter key, copy `.env.example` to `.env` and set `OPENROUTER_API_KEY`. Docker compose passes the key to the API at run time, for live judging. Only free models (ids ending in `:free`) are used.

### Where to look first

Pick Support chatbot and November 2026 in the top bar.

- **Overview:** where the month's money was made and lost, from value created down to net return, and which fixes would save the most.
- **Flows:** which channels and journeys the money runs through, and where it leaks.
- **Compare:** how any two dimensions compare on net return or ROI, what each outcome costs against a baseline, and which handling mode works best.
- **Transactions:** every transaction with its ROI; open one for its receipt.
- **Costs:** whether attributed cost adds up to the bills, and each team's net return and ROI.
- **Config:** what the live version defines and prices, what a price change would do, and the version history.
- **Review:** who decided each outcome, the transactions waiting for a person, and how accurate the classifier is.

### Development

- `make lint`, `make test` and `make bench`: ruff, mypy and the config check; pytest and vitest; the scoring benchmark.
- `make train` and `make evaluate`: train the classifier, then evaluate it on held-out templates (`docs/ml.md`).
- CI runs lint, tests and the benchmark for the backend, lint, tests and the build for the frontend, the API tests again on Postgres, and `docker compose build`.

### Project layout

```
src/roi_engine/   the engine: score(events, config) -> results, no web imports
src/roi_api/      the FastAPI app: ingestion, configs, aggregates, review, live mode
src/roi_cli/      the roi command: db, seed, score, config validate, diff, publish, rollback
frontend/         the React dashboard
configs/          one folder of versioned YAML per industry, plus shared libraries and modalities
models/           the trained classifier, its metrics and the judge's committed verdicts
schema/           the config's JSON Schema
alembic/          database migrations
scripts/          data generation, training, evaluation, benchmark and screenshots
sdk/              a small Python client for sending events
examples/         an instrumented toy chatbot and a new industry to paste on Config
tests/            pytest: engine, API, agnosticism guards
docs/             the plan, the approach, the ML evaluation and the screenshots
design/           the Coral design the dashboard was built from
```

### Troubleshooting

- **Port 8000 already in use.** uvicorn stops with `[Errno 98] ... address already in use`, for example when the Docker stack is still running. Run `docker compose down`, or start uvicorn with another `--port` and run the frontend with `API_URL` pointing at it.
- **Port 5432 already in use** (a local Postgres): publish the container on another port, such as `-p 5433:5432`, and use `localhost:5433` in `DATABASE_URL`.
- **A 404 for `/favicon.ico`** in the browser console with `npm run dev`: there is no favicon, so it is harmless.
- **`VIRTUAL_ENV ... does not match the project environment path`** from uv: another virtualenv is active in your shell. uv ignores it and uses the repo's `.venv`; run `deactivate` to silence it.

## How it works

```mermaid
flowchart LR
  subgraph Sources
    E[Events: REST, batch, CSV/JSONL, SDK]
  end
  subgraph Config["configs/ (versioned YAML)"]
    C[types, outcomes, rules, cost drivers and pools, values and penalties, simulation]
  end
  subgraph Engine["roi_engine (no web imports)"]
    M[merge events into transactions] --> L[lifecycle: terminal or idle]
    L --> R[rules] --> K[calibrated classifier] --> J[LLM judge, free models] --> P[a person]
    L --> X[cost drivers and pool allocation] --> V[value rules] --> O[net return and ROI]
  end
  E --> API[roi_api: FastAPI, Postgres] --> M
  C --> Engine
  O --> API --> UI[React dashboard]
  B[monthly bills] --> API
```

- **Engine** (`src/roi_engine/`): a plain Python package, `score(events, config) -> results`, with no web imports.
- **API** (`src/roi_api/`): FastAPI over Postgres. It handles ingestion and idempotency, versioned configs with diff, preview, publish and rollback, reconciliation to bills, the review queue, live mode over SSE and live judging.
- **Dashboard** (`frontend/`): React, TanStack Query and ECharts. Every figure comes from the API; nothing industry-specific is in the code.
- **CLI and SDK:** `roi` and `sdk/roi_client.py`.

## The problem statement's example, worked through

```bash
uv run roi score tests/fixtures/problem_statement
```

A successful add-to-cart costs $1.00 to serve ($0.40 infra + $0.60 labour). A wrong outcome carries a −$5 penalty and a looped chat question −$10, each on top of its cost to serve. Against errored or unanswered responses (−$2), the loop's penalty is 5×. The $5 and $10 are read as business penalties on top of the cost to serve, and both are shown separately. `tests/engine/test_problem_statement.py` asserts each figure.

## Coverage of the problem statement

| Phrase in the statement | Where it is built | How it is proven |
|---|---|---|
| "the return on each transaction" | `roi_engine/roi.py`, `roi_engine/value.py`; Transactions' ledger, money strip and in-place receipt | `tests/engine/test_value_roi.py::test_roi_maths` |
| "digital and human-assisted operations" | labour pools in `roi_engine/allocation.py`; handling modes from config | `tests/engine/test_transactions.py::test_handling_mode_rules` |
| "cost tracked at the team or system level, not attributed to individual interactions" | `roi_engine/costs.py`, `roi_engine/allocation.py`, `roi_api/services/actuals.py`; Costs | `tests/engine/test_allocation.py::test_allocated_plus_idle_equals_actual` (hypothesis) |
| "business impact of outcomes is not quantified" | value rules, `roi_engine/value.py`, `roi_engine/formula.py` | `tests/engine/test_value_roi.py::test_value_rule_specificity` |
| "$1 add-to-cart, $5 wrong, $10 loop, compared with errored or unanswered" | `tests/fixtures/problem_statement/`; Compare's outcome economics | `tests/engine/test_problem_statement.py::test_problem_statement_example` |
| "build a framework" | `roi_engine` (no web imports), `roi` CLI, `sdk/roi_client.py` | `tests/agnostic/test_no_web_imports.py::test_engine_has_no_web_imports` |
| "evaluates every transaction" | `roi_engine/lifecycle.py`, the fallback, idempotent ingestion in `roi_api/services/scoring.py` | `tests/engine/test_every_transaction.py::test_every_transaction_gets_a_result`, `make bench` |
| "classify its outcome" | `roi_engine/classify.py`, `roi_engine/dsl.py`, `roi_engine/ml/`, `roi_api/services/judge.py` | `tests/engine/test_classification.py::test_classification_rules`, `docs/ml.md` |
| "attribute infrastructure and labour cost" | `roi_engine/costs.py`, `roi_engine/allocation.py`, `roi_engine/fx.py` | `tests/engine/test_costs.py`, `tests/engine/test_allocation.py` |
| "apply the configured value or penalty" | `roi_engine/value.py` | `tests/engine/test_value_roi.py::test_value_rule_specificity` |
| "aggregated by journey, channel, team, and time period" | `roi_engine/aggregate.py`, `roi_api/services/aggregates.py`; Compare, Costs, Overview, Flows | `tests/engine/test_aggregate.py::test_ratio_of_sums`, `::test_team_value_split` |
| "industry-agnostic" | the engine, API and dashboard hold no industry words | `tests/agnostic/test_no_domain_words.py` |
| "industry-specific types, outcome categories, cost drivers and penalty values" | `roi_engine/config/schema.py`, `schema/config.schema.json` | `tests/engine/test_config.py` |
| "versioned configuration rather than code changes" | `roi_api/services/configs.py`: versions, pinning, diff, preview, publish, rollback | `tests/engine/test_config.py::test_version_selection`, `tests/api/test_configs_api.py` |
| "the same engine works across operations" | seven example industries in `configs/`, one added as YAML only | `tests/agnostic/test_made_up_industry.py`, `tests/api/test_professional_services.py` |

## Add an industry with only YAML

`configs/professional_services/v1.yaml` was added this way, and `examples/new_industry.yaml` is the one to paste on Config. Either drop a file in `configs/<name>/v1.yaml` and run `make seed`, or paste it on Config and choose "New industry from YAML", which validates it, publishes it, and puts it in the top bar without a restart. With a `simulation:` block it streams in Live mode straight away. The annotated example config is `configs/ecommerce/v8.yaml`, which reports in USD with the statement's $1, $5 and $10; the JSON Schema is `schema/config.schema.json`.

## How outcomes are decided, and how well

Rules decide first, in the config's order. A reply that needs reading goes to a calibrated classifier, which gives p', its chance of wrong at the traffic's own share of wrong replies. It decides on its own only outside a band set by the industry's values and penalties, and behaviour alone never decides. The band goes to an LLM judge on free models. When the judge and the classifier disagree, a person decides. The figures below are on reply templates the models never saw, with 95% intervals; the protocol and every figure are in [docs/ml.md](docs/ml.md).

| Industry | Decided by the classifier on its own | The judge's accuracy on its sample | Decided without a person, with the judge |
|---|---|---|---|
| chatbot | 94.5% (91.2% to 96.5%) | 0.983 (0.941 to 0.998) | 98.8% |
| ecommerce | 88.4% (72.6% to 97.8%) | 1.000 (0.970 to 1.000) | 99.0% |
| hospital_admin | 93.5% (81.5% to 99.3%) | 1.000 (0.970 to 1.000) | 99.9% |
| voice_agent | 81.9% (66.0% to 93.6%) | 1.000 (0.970 to 1.000) | 98.8% |

- **The classifier's wrong calls** are off in chatbot and voice_agent: on templates it never saw, too few of them were right (27% and 63%, below the 80% they need). Those replies go to the judge or a person.
- **The judge's intervals** are exact on 120 items per industry; items from one template are correlated, so they are optimistic.
- **The band:** three batch runs have judged 1,170 of the seed's 1,760 band items (95.1% of the money at risk); the rest waits for a person.
- **Disagreements:** where the judge and the classifier disagree, a person still decides (`DECISIONS.md`).

## About the data

The data is simulated. Each config's `simulation:` block sets the volumes, the outcome mix and incidents injected on purpose, such as chatbot's 22 November bad deploy, so the detectors have something real to find. The generator (`roi_engine/simulate.py`, `roi_api/services/seed.py`) is driven by those blocks alone, so an industry added from YAML gets data with no code change. The change log at the top of each config records why each version changed, including simulation retunes. That's why the Config page's diff shows comments such as "so the demo's stories hold".

## How I built this

- **Spec first.** `SPEC.md` maps every phrase of the problem statement to a feature and a proof (the table above), before any code.
- **Plan first.** [docs/PLAN.md](docs/PLAN.md) is the plan written before any code: the folder structure, the data model, the build order and the screens.
- **A design canvas.** The screens were designed first in the Coral theme, then built from `design/` to its tokens and rules: one argued series per chart, sentence case, tables before cards.
- **Phased, with tests.** Engine, then API, then dashboard, then ML and agnosticism, then polish. Each phase ended with lint, tests and the stack starting cleanly; each module was one commit with its tests.
- **A decisions log.** `DECISIONS.md` records every decision with its trade-off, including the ones that changed course.
- **An evaluation protocol.** Templates are held out from training, the classifier's selection uses only training folds, and the reported figures carry intervals (`docs/ml.md`).
- **A free-tier judge.** Only free OpenRouter models: daily batch runs into a committed cache, and live judging within a reserve and an hourly cap.

## Try the API

```bash
# Industries and what their live config defines
curl -s localhost:8000/configs

# November for the support chatbot: ROI is net return over cost to serve
curl -s "localhost:8000/roi/summary?industry=chatbot&month=2026-11&group_by=journey"

# Refunds lose money when the bot handles them alone, and make money with a person
curl -s "localhost:8000/roi/handling-modes?industry=chatbot&journey=refunds&month=2026-11"

# Support teams carry most of the cost at negative ROI; AI and platform teams are positive
curl -s "localhost:8000/roi/teams?industry=chatbot&month=2026-11"

# Every bill reconciled: attributed + idle = actual
curl -s "localhost:8000/reconciliation?industry=chatbot&period=2026-11"

# A loop costs a multiple of an error
curl -s "localhost:8000/roi/outcomes?industry=chatbot&month=2026-11&baseline=errored"

# Insurance: AI triage is cheaper per success, but wrong approvals are expensive
curl -s "localhost:8000/roi/handling-modes?industry=insurance_claims&month=2026-11"

# Drill down to the transactions behind any figure, then open a receipt
curl -s "localhost:8000/transactions?industry=chatbot&journey=refunds&outcome=looped&limit=5"

# Send an event (it is scored immediately; re-sending it changes nothing)
curl -s -X POST localhost:8000/transactions -H 'content-type: application/json' -d '{
  "event_id": "example-1", "transaction_id": "example-1", "industry": "ecommerce",
  "transaction_type": "add_to_cart", "channel": "web", "timestamp": "2026-12-17T10:00:00Z",
  "signals": {"cart_updated": true, "cart_value": 60, "compute_ms": 250, "status": "completed"}}'
```


## Benchmark

`make bench` on one laptop core: the engine scores about 8,300 chatbot transactions a second; the full ingest path (store, re-score, persist with history) about 460 a second on SQLite.

## Next steps

- Ingest from OpenTelemetry GenAI spans or an LLM gateway, and stream through Kafka.
- ClickHouse for analytics at scale; multi-tenant auth and RBAC; an approval workflow for config publishing.
- Estimate values and penalties from data (churn after loops, A/B tests) instead of assuming them.
- More labels in the uncertain band, to test trusting the judge's success calls (`DECISIONS.md`).
