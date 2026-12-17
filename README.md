# Transaction ROI Engine

Scores every transaction a system processes: its outcome (success, wrong, looped, errored
or no answer), the infra and labour cost it caused, the value or penalty of that outcome,
and its ROI. Everything industry-specific lives in versioned YAML under `configs/`.

Work in progress: phase 4 of 5 (engine, API, ingestion, demo data, the dashboard's
Overview, Compare, Transactions, Costs, Config and Review, embedding loop detection,
the wrong classifier and its evaluation, insights, and an industry added from YAML
alone). See `docs/PLAN.md` for the plan and `DECISIONS.md` for every design decision.

## Run it

```bash
docker compose up            # Postgres, API and web app; seeds about 52k demo transactions on first start
open http://localhost:8080   # the dashboard (about 90 seconds after the first start)
open http://localhost:8000/docs
```

Without Docker (SQLite, Node 24 for the dashboard):

```bash
make install                 # uv sync --all-extras, and npm ci in frontend/
make seed                    # migrate and seed (SEED_SCALE=0.25 by default)
make run                     # API on http://localhost:8000/docs
make web                     # dashboard on http://localhost:5173, proxying /api to the API
make lint test bench
```

After changing an API response model, run `make openapi` to refresh the frontend's
generated types; a test fails until you do.

The wrong classifier is trained on the demo generator's labelled replies and evaluated on
templates it never saw: `make train evaluate` rewrites `models/`, which `GET /ml/metrics`
and the Review page serve. Loop detection uses MiniLM sentence embeddings when they load
(the Docker image bakes the model in) and difflib otherwise (`EMBEDDINGS=off`).

The demo data covers the 90 days ending on `DEMO_END_DATE` (2026-12-15 by default) with a
fixed random seed, so it shows the same transactions and stories whenever you run it:
December reads as month to date, and the idle sweeper leaves seeded transactions as the
seed judged them at that date.

## The problem statement's example, worked through

```bash
uv run roi score tests/fixtures/problem_statement
```

A successful add-to-cart costs $1.00 to serve ($0.40 infra + $0.60 labour). A wrong
outcome carries a −$5 penalty and a looped chat question −$10, each on top of its cost
to serve. Against errored or unanswered responses (−$2), the loop's penalty is 5×.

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
  "event_id": "demo-1", "transaction_id": "demo-1", "industry": "ecommerce",
  "transaction_type": "add_to_cart", "channel": "web", "timestamp": "2026-12-17T10:00:00Z",
  "signals": {"cart_updated": true, "cart_value": 60, "compute_ms": 250, "status": "completed"}}'
```

## Benchmark

`make bench` on one laptop core: the engine scores about 10,000 chatbot conversations
a second; the full ingest path (store, embed the turns, re-score, persist with history)
about 900 a second on SQLite.
