# PLAN: Transaction ROI Engine (Observe Tokens take-home)

> This plan was written before any code (approved 17 Dec 2026) and is kept for the record. Where it differs from the code (for example, embeddings run on ONNX Runtime, not PyTorch), the code and the README are current.

## Context

This is the SPEC §18 step 1 plan for the take-home prototype, written before any code. At the start the repo held only `SPEC.md`, `CLAUDE.md` and `design/` (theme: **Coral**). The goal is a framework that scores every transaction (outcome, attributed infra and labour cost, value or penalty, ROI), driven entirely by versioned YAML. It runs with `docker compose up` and is demoed in 5 minutes. Approved on 17 Dec 2026. Each phase ends with ruff, mypy, pytest and the app started, and waits for an OK. Every decision is logged in `DECISIONS.md`.

---

## 1. Folder structure

```
roi-engine/
├── pyproject.toml  uv.lock  Makefile  .env.example  .pre-commit-config.yaml  .gitignore
├── docker-compose.yml          # postgres + api + web (nginx serving the built SPA, proxying /api)
├── Dockerfile                  # backend (uv, CPU-only torch, model baked in at build)
├── frontend/Dockerfile
├── .github/workflows/ci.yml    # ruff, mypy, pytest+cov, eslint, tsc, vitest
├── README.md  DECISIONS.md
├── docs/PLAN.md
├── configs/                    # the ONLY place industry names live (plus demo data and tests)
│   ├── _shared/llm_pricing/v6.yaml, v7.yaml
│   ├── _modalities/chat/v1.yaml, v2.yaml   _modalities/voice/v1.yaml
│   ├── ecommerce/v1.yaml, v2.yaml          # USD, the statement's $1 / $5 / $10
│   ├── chatbot/v1..v3.yaml                 # INR, the design's November story
│   ├── voice_agent/  insurance_claims/  hospital_admin/  supply_chain/
│   └── professional_services/v1.yaml       # added last, YAML only (phase 4)
├── schema/config.schema.json   # exported from the Pydantic model
├── alembic.ini  alembic/versions/
├── src/
│   ├── roi_engine/             # pure library: no FastAPI, no SQLAlchemy, no roi_api imports
│   │   ├── __init__.py         # score(events, config) -> list[Result]; public types
│   │   ├── models.py           # Event, Transaction, Result, CostLine (frozen dataclasses / Pydantic)
│   │   ├── config/  schema.py  loader.py  resolve.py (extends, @pins, deep merge, hash)
│   │   │            select.py (effective_from / pinned)  diff.py
│   │   ├── dsl.py              # all/any/not + {field, op, value}; no eval
│   │   ├── formula.py          # ast whitelist: numbers, names, + - * /, min, max
│   │   ├── merge.py            # signals.merge policies: sum | last | concat
│   │   ├── derive.py           # derive: dimensions, handling_mode rules
│   │   ├── lifecycle.py        # terminal_when, close_after_idle → idle_closed
│   │   ├── signals.py          # duration_s, event_count, step_repeats, loop_score, loop_start
│   │   ├── loops/  sequence.py  embedding.py (phase 4, difflib fallback, hash cache)
│   │   ├── classify.py         # ordered rules → ML hook → fallback; custom labels → canonical
│   │   ├── ml/  base.py (Classifier protocol)  sklearn_clf.py  llm_judge.py   (phase 4)
│   │   ├── fx.py  costs.py (per_unit, rate_by_key, fixed, allocated)
│   │   ├── allocation.py       # capacity, by_driver, equal_split, weighted; reconcile; true-up
│   │   ├── value.py            # value-rule matching, specificity, tie-break
│   │   ├── roi.py              # cost_to_serve, net, roi (None at 0), waste
│   │   ├── aggregate.py        # ratio of sums, group-by, team split, outcome economics,
│   │   │                       # handling modes, cost per success, period deltas
│   │   ├── insights.py         # money-losing segments, scenarios, rolling z-score (phase 4)
│   │   └── simulate.py         # reads a config's simulation: block (used by generator + live)
│   ├── roi_api/
│   │   ├── main.py  settings.py  deps.py
│   │   ├── db/  base.py  tables.py  session.py
│   │   ├── repo/               # SQL queries: transactions, aggregates, configs, actuals
│   │   ├── services/  ingest.py  scoring.py (persist with history)  configs.py
│   │   │              actuals.py  review.py  stream.py
│   │   ├── routers/  transactions.py  roi.py  costs.py  dimensions.py  configs.py
│   │   │             review.py  insights.py  stream.py  health.py
│   │   └── schemas.py          # response models (drive the OpenAPI → TS types)
│   └── roi_cli/main.py         # Typer: roi config validate|diff|publish|rollback, roi seed, roi rescore, roi score
├── sdk/roi_client.py           # @track_transaction decorator + context manager
├── examples/toy_chatbot.py
├── scripts/  generate_data.py  train.py  evaluate.py  bench.py  export_schema.py
├── models/                     # trained joblib artefact (small, committed so docker needs no training)
├── tests/
│   ├── fixtures/problem_statement/  config.yaml  events.jsonl
│   ├── engine/  api/  agnostic/  sdk/
│   └── conftest.py
└── frontend/
    ├── package.json  vite.config.ts  tsconfig.json  eslint.config.js
    ├── public/fonts/            # General Sans (Fontshare, self-hosted) + Geist Mono
    └── src/
        ├── styles/  coral.css (Hallmark stamp first)  app.css  index.css (Tailwind v4 @theme → vars)
        ├── api/  client.ts  types.gen.ts (openapi-typescript)  queries.ts (TanStack Query)
        ├── lib/  format.ts (Intl currency/percent, "−")  url-state.ts  viz.ts (--viz-* → ECharts)  labels.ts
        ├── components/  shell/ (TopBar, Tabs, IndustrySelect, PeriodSelect, LiveToggle)
        │                Panel  Statement  StatRow  DataTable  Seg  Select  Tag  Swatch  Mix
        │                DivBar  Bar  Heatmap  CodeDiff  Region (loading/empty/error)  Dialog
        │                charts/ (TrendChart, Sankey)
        └── pages/  Overview  Flows  Compare  Transactions (+Receipt)  Costs  Config (+NewIndustryDialog)  Review
```

One Python distribution, three packages. `roi_engine` depends on pydantic, pyyaml and numpy only. FastAPI and SQLAlchemy sit in the `api` extra, and sentence-transformers and scikit-learn in the `ml` extra.

## 2. Data model

| Table | Key fields | Notes |
|---|---|---|
| `configs` | id, name, version, yaml, resolved_json, resolved_hash, status (draft, published), effective_from, author, change_note, rolled_back_from, created_at | unique(name, version). `name` covers industries, `_shared/*` and `_modalities/*`. Append-only. |
| `events` | **event_id PK**, transaction_id (idx), tenant, industry, modality, transaction_type, journey, channel, team, timestamp, signals JSON, received_at | Insert uses `ON CONFLICT DO NOTHING`. A conflict increments a duplicate counter. |
| `transactions` | (tenant, transaction_id) PK, industry, modality, transaction_type, journey, channel, team, handling_mode, first_ts, last_ts, event_count, merged_signals JSON, state (open, closed), closed_by (terminal, idle), unknown_type/unknown_channel flags | The merged view, rebuilt on every new event. |
| `results` | id PK, transaction_id, **is_current**, seq, trigger (ingest, actuals, review, late_outcome, rescore), outcome, custom_label, method (rule, ml, human, fallback), confidence, status (open, provisional, final, needs_review), rule_id, reason, value_rule_id, infra, labour, cost_to_serve, outcome_value, net_value, roi (null at zero cost), waste, primary_team, config_name, config_version, config_hash, **denormalised dims** (industry, journey, channel, transaction_type, modality, handling_mode, ts, day), created_at | A partial unique index on (transaction_id) WHERE is_current. |
| `cost_lines` | id, result_id FK, driver, category (infra, labour), provenance (measured, estimated, allocated), owner_team, pool, units, rate, amount (reporting currency), original_amount, original_currency | Belong to one result version, so history keeps its own lines. |
| `actuals` | id, industry, period (YYYY-MM in config tz), scope, pool, category, amount, currency, capacity_units, received_at | Every upload adds a row; the latest per pool and period wins. |
| `allocations` | id, industry, period, pool, method, actual_reporting, driver_units, capacity_units, rate, attributed, idle, trued_up, computed_at | One row per run, so the history of reconciliations is kept. |
| `review_labels` | id, transaction_id, result_id, label, custom_label, reviewer, text_snapshot, created_at | This table is also the retraining set. |
| `ingest_counters` | industry, day, duplicates | Feeds "duplicate events ignored". |

**How results keep their history.** A re-score never updates a row. It inserts a new `results` row (seq+1) with its own `cost_lines` and sets `is_current=false` on the old row, both in one DB transaction. Re-scores come from new events, actuals, review, late outcome, rescore or config publish. Each row records the config version and hash that produced it. Aggregates read `is_current` only, and the receipt can show earlier versions. *One exception, Q9: while a transaction is `open`, its provisional row is overwritten in place.*

**Aggregation.** `roi_engine.aggregate` is the reference implementation, written as pure functions over rows. The API runs the same maths as SQL `GROUP BY` sums (Σnet, Σcost, count), with the team split done over `cost_lines` JOIN `results`. A test asserts that the SQL path equals the engine path on the same data.

## 3. Build order per phase, and what runs at the end

**Calendar.** The deadline is 24 Dec. 23 Dec is kept for the recording and the approach doc, so **P5 finishes by the end of 22 Dec**.

| Phase | Done by end of |
|---|---|
| P1 engine core | 18 Dec |
| P2 API, ingestion, config | 19 Dec |
| P3 frontend core | 20 Dec |
| P4 ML, insights, agnosticism | 21 Dec |
| P5 polish | 22 Dec |

If a phase misses its date, the cut order in Q13 is applied immediately, starting from the top. No waiting.

**Phase 1: engine core**
1. Scaffold: pyproject (uv), ruff, mypy, pytest, pre-commit, Makefile, CI, DECISIONS.md, a minimal FastAPI app with only `/health` and `/docs`.
2. `models.py`, `dsl.py`, `formula.py` and their tests (including safety tests for the formula evaluator).
3. Config: Pydantic schema, loader, `extends` with `@vN` pins and deep merge, resolved hash, version selection, diff, rollback semantics as pure functions, JSON Schema export.
4. `merge.py`, `derive.py` (dimensions and handling mode), `lifecycle.py`, `signals.py` with the `sequence` loop method.
5. `classify.py`: ordered rules, custom labels, a `verify_with_ml` hook and the fallback. Until the ML classifier exists (P1 to P3), the stub classifier abstains. When a matched rule has `verify_with_ml` and the ML can't decide, **that rule's outcome stands as `provisional`**. The `classification.fallback` applies when no rule matched and there is no text. Until the classifier exists, it also applies when no rule matched and there **is** text: nothing can read the text yet, so the transaction gets the fallback outcome with status `needs_review` and method `fallback`.
6. `fx.py` and `costs.py` (all four driver types, with estimated allocation from `estimate_monthly / expected_volume`).
7. `allocation.py`: capacity, by_driver, equal_split, weighted, reconciliation, true-up. Hypothesis test: allocated + idle = actual.
8. `value.py` (specificity and tie-break) and `roi.py` (net, ROI, waste).
9. `aggregate.py`: ratio of sums, team split, outcome economics, handling modes, cost per success.
10. `score()` pipeline; `test_problem_statement_example`; a made-up-industry test at engine level; `test_engine_has_no_web_imports`; the guard test on `roi_engine`.
11. Configs: problem-statement fixture, `_shared`, `_modalities`, `ecommerce` v1 and v2, `chatbot` v1–v3 (without simulation blocks yet).

*Runs at the end:* `make lint test` passes. `roi config validate configs/` passes. `roi score tests/fixtures/problem_statement` prints receipts showing $1.00, −$5 and −$10. `uvicorn` serves `/health` and `/docs`.

**Phase 2: API, ingestion, config as product**
1. DB tables, first Alembic migration, settings (`DATABASE_URL`, SQLite by default).
2. Config store: seed files into the DB; publish, draft, rollback, diff and preview; `POST /configs` for a new industry; the CLI's publish and rollback against the DB.
3. Ingestion: single, batch, JSONL and CSV; idempotency; multi-step merge; derived dimensions; lifecycle; an idle-close sweeper that runs periodically and before reads; scoring with history.
4. `POST /actuals` → recompute allocations → results go final; `GET /reconciliation`.
5. `GET /transactions` (cursor, plus the filters drill-down needs) and the receipt; `PATCH …/outcome`; `/rescore`; `/dimensions`; `/roi/summary|timeseries|outcomes|handling-modes|teams`; `/data-quality`.
6. SDK and `examples/toy_chatbot.py`.
7. `simulation:` blocks for all six industries with the planted stories; `generate_data.py` (bulk inserts, `SEED_SCALE`, actuals for completed months, held-out labelled set); `bench.py`.
8. docker-compose with Postgres and the API; seed on first start; at least one API test per endpoint group.

*Runs at the end:* `docker compose up` seeds about 60k transactions in about a minute. `/docs` works, and the README's curl examples return the planted stories. `make bench` prints throughput.

**Phase 3: frontend core**
1. Vite, React, TS, Tailwind v4 (tokens mapped from `coral.css`), `app.css`, self-hosted fonts, OpenAPI → TS types, TanStack Query, router, URL state.
2. Shell (top bar, tabs with the review count, industry, period and Live placeholder), `Region` (loading, empty, error), and the shared components.
3. Overview: statement and stat row, outcome mix and table, daily trend. The fixes list and anomaly mark are wired in P4.
4. Transactions: filters, ROI column, cursor pager, receipt.
5. Compare: pivot (any two dimensions, metric switch, links in every cell), outcome economics with baseline select, handling modes.
6. Costs: reconciliation, team ROI with links, provenance, data quality, Upload bills (primary) and Run true-up.
7. nginx web service in compose.

*Runs at the end:* `docker compose up` serves the four pages on seeded data. eslint, tsc and vitest pass. Every aggregate figure opens Transactions with matching filters.

**Phase 4: ML, insights, agnosticism** (never cut the agnosticism proofs)
1. Embedding loop detection (MiniLM, hash cache, difflib fallback).
2. sklearn wrong classifier, `train.py`, `evaluate.py`, `/ml/metrics`; the optional `llm_judge` with its own cost line.
   Once the classifier is wired in, **re-score every transaction that took the fallback** (method `fallback`), so text that no rule matched in P1 to P3 is decided by the classifier. The re-score keeps history (trigger `rescore`).
3. `/review` and `POST /review/{id}`; the Review page.
4. Insights: ranked segments, config scenarios, rolling z-score anomalies; wire them into the Overview fixes list and trend mark.
5. Config page: what the live version defines, versions with rollback, diff, value-rule slider with live preview, publish with a change note, New industry from YAML.
   **The slider takes a fast path.** The full preview re-scores every stored transaction (about 1s a call), which is too slow to follow a slider. Changing one fixed value or penalty changes nothing else. Rule matching uses type, outcome, channel, journey and modality, never the value. Cost and outcome don't depend on it either. So moving rule *r* from *v* to *v′* shifts net return by exactly n(r) × (v′ − v), where n(r) is the number of current results in the period that *r* priced (`value_rule_id`). Value or penalties move by the same amount, cost to serve is unchanged, and ROI becomes (Σnet + Δ) ÷ Σcost.
   - The page loads n(r) once per rule, from a SQL `GROUP BY value_rule_id` over current results with the shared filters. The slider then recomputes the draft statement in the browser on every move, with no request.
   - The slider is offered only for rules whose value is a constant. Formula rules, and any edit other than one constant, go through the full preview.
   - Publish still runs the full preview first and shows its numbers next to the change note. A test asserts that the fast-path figures equal the full preview's for a constant change.
6. `professional_services` from YAML only; a made-up-industry end-to-end test through the API; the guard test extended to `roi_api` and `frontend/src`.

*Runs at the end:* all tabs except Flows work. An industry pasted on Config appears in the top bar without a restart, and its CSV upload gets scored.

**Phase 5: polish**
Flows (Sankey and biggest leaks), Live mode over SSE, Docker and CI hardening, README (Mermaid diagram, coverage matrix with paths, annotated config, screenshots), a demo script, `.gitignore`, and the git commands for a public repo.

*Runs at the end:* the full demo script, end to end, from a clean `docker compose up`.

## 4. Design screens → React pages and components (Coral)

| Design file | Route / page | Components | API |
|---|---|---|---|
| `Coral-Overview.dc.html` | `/` `OverviewPage` | `StatementPanel` (`Statement` with inline `Bar`s, `StatRow` led by ROI), `FixesPanel` (ranked actions with savings and links), `TrendChart` (ECharts line, average rule, anomaly mark), `OutcomeMixPanel` (`Mix` and outcome table), `Seg` time bucket | `/roi/summary`, `/roi/timeseries`, `/roi/outcomes`, `/insights` |
| `Coral-Flows.dc.html` | `/flows` `FlowsPage` | `Sankey` (ECharts, channel → journey → outcome, `Seg` for cost, net or count), `LeaksTable` with share bars | `/roi/summary?group_by=channel,journey` and `journey,outcome` |
| `Coral-Compare.dc.html` | `/compare` `ComparePage` | `PivotPanel` (Rows and Columns `Select` from `/dimensions`, metric `Seg`, `Heatmap` cells with `DivBar`, colour scale, linked cells), `OutcomeEconomicsPanel` (baseline `Select`, `DivBar`, multiples), `HandlingModesPanel` (journey select, "Recommended" `Tag`) | `/roi/summary`, `/roi/outcomes?baseline=`, `/roi/handling-modes` |
| `Coral-Transactions.dc.html` (now `Coral-Transactions-v2.dc.html`) | `/transactions` `TransactionsPage` | `FilterBar` (journey, channel, owner team, outcome or needs review, search), `DataTable` with ROI column and row buttons, cursor `Pager`, `Receipt` (kv, net return and ROI, why, cost-line `Statement` with provenance and owner, value rule, waste callout, signals, config version and hash) | `/transactions`, `/transactions/{id}`, `/dimensions` |
| `Coral-Costs.dc.html` | `/costs` `CostsPage` | `ReconciliationPanel` (`StatRow`, pool table with coverage bars and idle column), `TeamsPanel` (`DivBar`, linked team names, value-split note), `ProvenancePanel` (`Mix` and kv), `DataQualityPanel`, `UploadActualsDialog` (the primary button), Run true-up | `/reconciliation`, `/roi/teams`, `/data-quality`, `POST /actuals` |
| `Coral-Config.dc.html` (now `Coral-Config-v2.dc.html`) | `/config` `ConfigPage` | `DefinesPanel` (counts that open lists), `VersionList` (with rollback), `CodeDiff` (`Seg` for diff or full file), `ImpactPanel` (value-rule picker, range slider, current vs draft statement, change note, Publish as primary), `NewIndustryDialog` (paste or upload, validation errors, save draft, publish) | `/configs/*` (versions, diff, preview, publish, rollback), `POST /configs` |
| `Coral-Review.dc.html` (now `Coral-Review-v2.dc.html`) | `/review` `ReviewPage` | `WhoDecidedPanel` (`StatRow`), `PerClassTable` (thin bars), `ConfusionMatrix` (`Heatmap` cm variant with the costliest cell flagged), `ReviewQueue` (label buttons, re-scores on click) | `/ml/metrics`, `/review`, `POST /review/{id}` |
| `Coral-States.dc.html` | every data region | `Region` wrapper: `SkeletonRows` (`sk`), `EmptyState` (one action), `ErrorState` (`role=alert`, Try again), `NoDataYet` (Upload a CSV) | n/a |
| `Coral-System.dc.html` | no route | Reference for `coral.css` tokens and control states (`Button`, `Select`, `Input`, `Seg`, `Range`, `Tag`): 40px, hover, active, focus-visible, disabled | n/a |

Every chart and panel title is a headline built from the data (`lib/headlines.ts`), for example "Refund status sends ₹X of cost straight into loops". None is a fixed string.

## 5. Coverage matrix → module and test

| Statement phrase | Module(s) | Proving test |
|---|---|---|
| return on each transaction | `roi_engine/roi.py`, `pipeline`; Transactions ROI column and receipt | `tests/engine/test_roi.py::test_roi_maths` |
| digital and human-assisted operations | `derive.py` (handling_mode), labour drivers in `costs.py` | `test_handling_mode_rules` |
| cost not attributed to interactions | `allocation.py`, `services/actuals.py`, `/reconciliation` | `test_allocation.py::test_allocated_plus_idle_equals_actual` (hypothesis), `test_reconciliation_report` |
| business impact not quantified | `value.py`, `formula.py` | `test_value_rule_specificity` |
| $1 / $5 / $10 vs errored and no answer | `tests/fixtures/problem_statement`, `aggregate.outcome_economics` | `test_problem_statement_example` |
| build a framework | `roi_engine`, `roi_cli`, `sdk/roi_client.py` | `test_engine_has_no_web_imports`, `tests/sdk/test_toy_chatbot.py` |
| evaluates every transaction | `services/ingest.py`, `lifecycle.py`, classify fallback, `scripts/bench.py` | `test_every_transaction_gets_a_result` (hypothesis), `test_idempotent_ingest`, `make bench` |
| classify outcome (five classes) | `classify.py`, `loops/`, `ml/` | `test_classification_rules`, `test_loop_sequence`, `test_loop_embedding`, `test_evaluate_metrics` |
| attribute infra and labour | `costs.py`, `fx.py`, `allocation.py` | `test_cost_drivers.py` (one per type), `test_fx`, `test_allocation_methods` |
| apply configured value or penalty | `value.py` | `test_value_rule_specificity`, `test_formula_rejects_unsafe` |
| ROI per transaction | `roi.py` | `test_roi_maths` |
| aggregated by journey, channel, team, period | `aggregate.py`, `repo/aggregates.py`, `/roi/*` | `test_ratio_of_sums`, `test_team_value_split`, `test_sql_matches_engine`, `test_periods_use_config_timezone` |
| industry-agnostic | whole codebase | `tests/agnostic/test_no_domain_words.py` |
| industry-specific types, outcomes, drivers, penalties | `config/schema.py`, `schema/config.schema.json` | `test_config_validation`, `test_schema_export_is_current` |
| versioned configuration, not code | `config/resolve.py`, `select.py`, `services/configs.py` | `test_version_selection`, `test_extends_pinned`, `test_rollback`, `test_publish_api` |
| same engine across industries | `configs/*`, `professional_services` | `test_made_up_industry_e2e`, `test_professional_services_yaml_only` |

## 6. Tooling recommendation

- **Python:** 3.12, managed with **uv** (lockfile, `uv run`, fast Docker builds). ruff for lint and format; mypy `--strict` on `roi_engine` and normal strictness on `roi_api`; pytest with pytest-cov (≥80%) and hypothesis; Typer for the CLI. Torch is installed as the CPU-only wheel.
- **Node:** **24 LTS**, with **npm**, so a reviewer needs no extra tool.
- **Frontend lint and test:** ESLint 9 (flat config) with typescript-eslint, react-hooks and jsx-a11y; Prettier; `tsc --noEmit`; Vitest with React Testing Library and MSW; one Playwright smoke test in P5 if time allows. Types are generated from `/openapi.json` with `openapi-typescript`. A small `check:tokens` script fails the build on literal colours or fonts in `src/components` and `src/pages`.

## 7. Open questions, resolved

1. **Outcome-economics multiple.** The design's "3.2×" divides *net* per transaction (−123.38 ÷ −38.59). The golden test's "5×" divides *penalties* (−10 ÷ −2). *Decided:* the API returns both. The UI shows the net multiple, as the design does. The golden test asserts the penalty multiple.
2. **Reconciling measured costs, and compute idle.** The Costs design reconciles the LLM and speech bills, which are `per_unit` measured costs, against invoices. It also shows idle on "Cloud compute, by compute_ms", while §8 says `by_driver` has no idle. *Decided:* add an optional `reconcile_pool` on `per_unit` drivers. These pools show measured cost against the bill, are never reallocated, and show any gap as unattributed. Cloud compute becomes a `capacity` pool (provisioned).
3. **Display labels (a small schema addition).** Copy like "Chatbot" or "Refund status" can't be hardcoded. *Decided:* an optional `label:` for the industry and an optional `labels:` map for values like `refund_status`. Without them, snake_case is humanised.
4. **The shape of insight scenarios.** §12 says savings come from "re-scoring under an assumption from config", but the assumption isn't defined. *Decided:* `insights.scenarios: [{name, segment: <condition>, trigger: <condition, e.g. step_repeats >= 2>, assume: {economics_of: {handling_mode: ai_then_human}}}]`. Matched transactions are re-priced with the observed mean economics of that mode in the same segment. The saving is the difference in net.
5. **The guard test's word list.** *Decided:* industry folder names from `configs/`, plus a fixed list of domain words (claim, cart, patient, shipment, refund…) in `tests/agnostic/banned_words.txt`. The list leaves out "order" and "policy", which collide with ORDER BY, "ordered rules" and "merge policy". It matches **whole words only**. Modality words (chat, voice) are allowed, because §4 makes modality an engine concept.
6. **shadcn/ui against the design's `app.css`.** They would fight over component styling. *Decided:* `app.css` and the tokens are the component layer. shadcn (Radix) is used only for behaviour such as Dialog and Tooltip, restyled with tokens and with no shadcn theme.
7. **Which industry tells the config-change story.** Story 4 is ecommerce v1 → v2, raising the loop penalty to $10. The Config design shows a chatbot v3 → v4 draft (−₹90 → −₹120). *Decided:* both. Ecommerce v1 (loop −$6) → v2 (−$10) ships as published history. The chatbot v4 draft is made live in the demo with the slider.
8. **"Start the app" at the end of Phase 1.** No API exists yet. *Decided:* a minimal FastAPI app with `/health` and `/docs`, plus `roi score` on the golden fixture.
9. **History while a transaction is open.** Re-scoring on every event would add one history row per event. *Decided:* while `open`, the provisional result is overwritten in place. History starts at the first closed result. The receipt says this.
10. **Meaning of the owner-team filter.** *Decided:* `team=` on Transactions means "has a cost line owned by this team", which matches Costs under `cost_share`. `primary_team=` is a separate filter. I'll also add `handling_mode`, `modality` and `week` filters to `GET /transactions`, so every pivot cell can drill down. §13 doesn't list these.
11. **Embedding cost at seed time.** About 60k chats with about 6 turns each would take minutes on CPU. *Decided:* the generator draws turns from a finite template pool held in each config's `simulation`, so the text-hash cache keeps seeding near a minute. Docker bakes the model in at build. `EMBEDDINGS=off` falls back to difflib. **To keep the Review metrics honest:** the training and held-out sets are split *by template*, so no held-out template is seen in training. Both sets also get paraphrase noise (synonym swaps, filler, typos, reordering), so the classifier can't memorise templates.
12. **Demo time anchor.** *Decided:* 90 days ending on `DEMO_END_DATE` (default 2026-12-15, so December reads as month to date), with a fixed RNG seed, so a reviewer running it in January or later sees the same stories as the video and README. November is complete and reconciled, December estimated.
13. **Cut order if days run short:** optional LLM weekly summary → deploy → llm_judge (sklearn stays) → Live mode (replaced by a CSV upload, as §17 allows) → Flows Sankey. *Approved.*
14. **Housekeeping.** *Decided:* delete `roi-engine-design.zip`, which duplicates `design/`.



## Verification (each phase)

`uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest --cov`. From P3 also `npm run lint && npm run typecheck && npm test`. Then start the app (P1: uvicorn `/health` and `roi score`; P2+: `docker compose up`, curl the key endpoints, open the UI on P3+). Results are recorded in DECISIONS.md and summarised to you before asking for the next OK.
