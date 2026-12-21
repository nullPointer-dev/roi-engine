# SPEC — Transaction ROI Engine (Observe Tokens take-home)

## 0. Context

I'm applying for the ML Engineer / Full Stack Engineer intern role at Observe Tokens, an AI observability startup that ties AI token spend to cost, ROI and waste. This repo is my take-home prototype. I will demo it in a 5-minute screen recording and send the GitHub link with my submission.

It must:
- run with one command (`docker compose up`), with seeded demo data
- look product-grade on screen
- be built so I can explain every design decision in an interview

## 1. Problem statement (verbatim from the assignment)

> Organizations running digital and human-assisted operations, including e-commerce, insurance claims, hospital administration, supply chain, chatbots, voice agents, and professional services, cannot currently determine the return on each transaction they process. Infrastructure cost and labour cost are tracked at the team or system level, but not attributed to individual interactions, and the business impact of outcomes is not quantified. For example, a successful add-to-cart may cost $1 in infrastructure and labour, a wrong outcome may cost the company $5, and a repetitive looped question in a chatbot may cost $10 compared with an errored or unanswered response, yet none of these values are measured or compared.
>
> Build a framework that evaluates every transaction in a system, classify its outcome (success, wrong, looped, errored, or no answer), attribute infrastructure and labour cost, apply the configured value or penalty for that outcome, and produce an ROI value per transaction that can be aggregated by journey, channel, team, and time period. The framework must be industry-agnostic, with industry-specific transaction types, outcome categories, cost drivers, and penalty values defined through versioned configuration rather than code changes, so that the same engine works across insurance, hospital, supply chain, chatbot, voice, and service operations.

## 1a. Coverage matrix (every phrase → where it is built → how it is proven)

Build against this table. The README repeats it with file paths added. Nothing in the statement may be left without a row.

| Phrase in the statement | Spec | Screen | Proof |
|---|---|---|---|
| "cannot determine the return on each transaction" | §9 net return and ROI per transaction | Transactions (ROI column), receipt | `test_roi_maths` |
| "digital and human-assisted operations" | §8 labour pools, §10 handling modes | Compare, handling modes | `test_handling_mode_rules` |
| "cost tracked at the team or system level, not attributed to individual interactions" | §8 pools, actuals, allocation, reconciliation | Costs | property test: attributed + idle = actual |
| "business impact of outcomes is not quantified" | §9 value rules | Overview statement | `test_value_rule_specificity` |
| "$1 add-to-cart, $5 wrong, $10 loop compared with errored or unanswered; none measured or compared" | §9 golden example, §10 outcome economics | Compare, outcome economics with a baseline picker | `test_problem_statement_example` |
| "build a framework" | §4 engine library, §11 SDK and CLI | README | `test_engine_has_no_web_imports`, SDK example |
| "evaluates every transaction in a system" | §5 idempotency, §7 lifecycle and fallback, §11 ingestion | Costs, data quality | `test_every_transaction_gets_a_result`, `make bench` |
| "classify its outcome (success, wrong, looped, errored, or no answer)" | §7 | Review | per-class metrics, `test_classification_rules` |
| "attribute infrastructure and labour cost" | §8 | Receipt cost lines, Costs | one test per driver type and allocation method |
| "apply the configured value or penalty for that outcome" | §9 | Receipt, Config | `test_value_rule_specificity` |
| "produce an ROI value per transaction" | §9 | Transactions, receipt | `test_roi_maths` |
| "aggregated by journey, channel, team, and time period" | §10 | Compare pivot, Costs by team, Overview trend, Flows | `test_ratio_of_sums`, `test_team_value_split` |
| "industry-agnostic" | §2, §4 | Industry select | guard test |
| "industry-specific transaction types, outcome categories, cost drivers, and penalty values" | §6 | Config, "What this version defines" | schema validation tests |
| "versioned configuration rather than code changes" | §6 versions, pinning, diff, preview, publish, rollback | Config | `test_version_selection`, YAML-only industry |
| "the same engine works across insurance, hospital, supply chain, chatbot, voice, and service operations" | §2 example configs | Industry select, New industry from YAML | made-up industry test, `professional_services` YAML-only |

## 2. What success looks like

- Every phrase of the problem statement maps to a working feature, as the coverage matrix in §1a sets out.
- The engine has **no built-in list of industries**. It discovers them at runtime from the config store. Industry names appear only in `configs/`, demo data and tests, never in engine, API or frontend code.
- The repo ships example configs (with demo data) for the operations the problem statement names: `ecommerce`, `chatbot`, `voice_agent`, `insurance_claims`, `hospital_admin`, `supply_chain`. These are demonstrations, not special cases.
- `ecommerce` reports in USD and uses the statement's own numbers: about $1 of infra and labour to serve a successful add-to-cart, a $5 penalty for a wrong outcome and a $10 penalty for a looped chatbot question. A reviewer who opens that industry sees their example measured. The other configs report in INR, which also shows currency comes from config.
- Agnosticism is proven three ways: (1) `professional_services` is added at the very end using **only a YAML file**; (2) a test creates a made-up industry in a temp folder and runs it end to end; (3) a guard test scans the engine, API and frontend source and fails if any industry name or domain word (claim, cart, patient, shipment…) appears.
- A reviewer opens the dashboard and understands where money is being made and lost within 30 seconds.

## 3. Stack

- **Backend:** Python 3.11+, FastAPI, Pydantic v2, SQLAlchemy 2.x, Alembic migrations, PyYAML
- **Database:** `DATABASE_URL` env var. SQLite by default and for tests, Postgres in docker-compose.
- **ML:** scikit-learn, sentence-transformers (`all-MiniLM-L6-v2`, with a difflib fallback if it can't load), joblib. LLM judge via OpenRouter only if `OPENROUTER_API_KEY` is set.
- **Frontend:** React + TypeScript + Vite + Tailwind + shadcn/ui + Apache ECharts (`echarts-for-react`) + TanStack Query
- **Tooling:** ruff, mypy, pytest + pytest-cov + hypothesis, pre-commit, GitHub Actions CI, Dockerfile(s), docker-compose, Makefile (`run`, `seed`, `test`, `lint`, `bench`), `.env.example`

## 4. Core principle: the engine knows no industry

Engine code must contain **no industry-specific words** (no "claim", "cart", "patient"). It only understands these universal concepts; everything else lives in config:

| Concept | Meaning |
|---|---|
| Event | One step of work, with an idempotency key |
| Transaction | The aggregate of the events sharing a `transaction_id` (multi-step) |
| Dimensions | tenant, industry, modality, transaction_type, journey, channel, team, time |
| Signals | Free-form dict of raw facts (tokens, minutes, status codes, turns, amounts…) |
| Derived signals | Computed by the engine for every industry and usable in rules: `duration_s`, `event_count`, `idle_closed`, `step_repeats`, `loop_score`, `loop_start` |
| Lifecycle | When a transaction is complete: a terminal event from config, or an idle timeout from config |
| Outcome | Canonical: success, wrong, looped, errored, no_answer (+ custom labels mapped to these) |
| Cost driver | A rule that turns signals or pooled actual costs into money, tagged infra or labour |
| Value rule | What an outcome is worth (positive) or costs the business (penalty) |
| Config version | Versioned, effective-dated, hashed, auditable |

Chatbot and voice are **modalities** as well as operations. Configs compose, e.g. `hospital_admin` extends `_modalities/voice@v1`.

The five canonical outcomes are the one fixed contract in code, because the problem statement mandates them. Industries extend them through custom labels.

**It is a framework, not only an app.** The engine is a plain Python package (`roi_engine`) with no web imports: `score(events, config) -> results`. The API, CLI, SDK and UI are thin layers over it. A test fails if the engine imports FastAPI, SQLAlchemy sessions or anything from the API package.

## 5. Data model

**Event:** `event_id` (idempotency key), `transaction_id`, `tenant`, `industry`, `modality` (free string; known modalities are defined in `configs/_modalities/`), `transaction_type`, `journey`, `channel`, `team`, `timestamp`, `signals: dict`

- Re-ingesting an existing `event_id` is a no-op, so nothing is ever double-counted.
- Signals from multiple events merge by a per-signal policy in config (`signals.merge`): `sum` for numeric counters (default), `last` for status fields, `concat` for lists like turns.
- `journey`, `channel` and `team` may be sent on the event or derived by config rules (`derive:`), so aggregation works even when a source system doesn't send them. Unknown transaction types and channels are accepted and counted in data quality, never dropped.

**Tables:**
- `events`
- `transactions` (merged view, with lifecycle state: open or closed, and how it closed)
- `results`: keeps history with an `is_current` flag. Stores outcome, custom_label, method (rule | ml | human | fallback), confidence, status (open | provisional | final | needs_review), the id of the rule that decided the outcome and a one-line reason, the id of the value rule that priced it, infra, labour, cost_to_serve, outcome_value (signed: value is positive, penalty is negative), net_value, roi, waste, primary_team, config_version, config_hash
- `cost_lines`: result_id, driver, category (infra | labour), provenance (measured | allocated | estimated), owner_team, amount in the reporting currency, plus the original amount and currency when it was converted
- `actuals`: period, scope, pool, category, amount, currency
- `allocations`
- `configs`: name (an industry, or a shared library such as `_shared/llm_pricing`), version, yaml, resolved_hash, status (draft | published), effective_from, author, change_note, created_at
- `review_labels`

## 6. Configuration

- Files live at `configs/<industry>/v<N>.yaml` and are seeded into the DB, which is the source of truth with version history. Shared libraries are versioned the same way in `configs/_shared/<name>/v<N>.yaml` (e.g. `llm_pricing`), and modalities in `configs/_modalities/<name>/v<N>.yaml` (`chat`, `voice`).
- `extends:` provides inheritance, with deep merge where the child wins. **Shared libraries are versioned too, and `extends` pins a version** (`_shared/llm_pricing@v7`), so a price change in a shared file never silently changes every industry's results. Publishing resolves the full inheritance chain and stores its hash.
- Validate with Pydantic. Export a JSON Schema to `schema/config.schema.json`. Bad config fails loudly with readable errors.
- Version selection: the version whose `effective_from` ≤ the event time, or a pinned version. Results record the version and the config hash.
- **Rollback** publishes an earlier version again as a new version. History is append-only.
- **Currency:** `currency` is the reporting currency and `locale` drives number formatting. A rate or a cost pool may name its own currency (LLM prices are usually USD, Indian payroll is INR). The `fx:` table, versioned with the rest of the config, converts it.
- **Lifecycle:** `lifecycle.terminal_when` (a condition) closes a transaction, and `lifecycle.close_after_idle` closes it after a quiet period and sets the derived signal `idle_closed`. This is how an unanswered request becomes no answer in any industry.
- **Derived dimensions:** `derive:` fills journey, channel or team from other fields when the source doesn't send them.
- An optional `simulation:` block (volumes, outcome mixes, signal distributions) is used **only** by the demo data generator, so the generator is config-driven too.
- CLI: `roi config validate | diff | publish | rollback`
- **The engine reads signal names only from config.** Any feature that needs a specific signal gets the field name from config: the loop-detection source (`signals.loop_detection.source`), the text the ML classifier reads (`signals.ml_text`), per-turn tokens for waste cost (`signals.turn_tokens`), and the handling-mode rules. Engine code never contains a literal like `signals["turns"]`.

Example, the `ecommerce` config (the full annotated version goes in the README):

```yaml
version: 2
effective_from: 2026-11-01
extends: [_shared/llm_pricing@v7, _modalities/chat@v2]   # pinned versions
currency: USD                              # reporting currency
locale: en-US
timezone: Asia/Kolkata
fx: {INR: 0.0119}                          # converts anything priced in INR into USD
signals:                                   # usually inherited from _modalities/chat
  merge: {tokens_in: sum, http_status: last, turns: concat}
  loop_detection: {method: embedding, source: turns}     # or {method: sequence, source: step}
  ml_text: response_text
  turn_tokens: turn_tokens
lifecycle:
  terminal_when: {field: status, op: in, value: [completed, cancelled]}
  close_after_idle: 30m                    # sets idle_closed = true
derive:
  journey:                                 # first match wins
    - {value: purchase, when: {field: transaction_type, op: in, value: [add_to_cart, checkout]}}
    - {value: after_sale, when: {field: transaction_type, op: eq, value: order_status}}
handling_mode:                             # ordered, first match wins
  - {mode: human_only, when: {field: ai_turns, op: eq, value: 0}}
  - {mode: ai_then_human, when: {field: escalated, op: eq, value: true}}
  - {mode: ai_only, when: {field: ai_turns, op: gt, value: 0}}
transaction_types: [add_to_cart, checkout, order_status]
outcomes:
  custom_labels: {partial_success: success}
classification:
  rules:                                   # ordered, first match wins
    - outcome: errored
      when: {any: [{field: http_status, op: gte, value: 500}, {field: timeout, op: eq, value: true}]}
    - outcome: looped
      when: {field: loop_score, op: gte, value: 0.85}
    - outcome: no_answer
      when: {any: [{field: abandoned, op: eq, value: true}, {field: idle_closed, op: eq, value: true}]}
    - outcome: wrong
      when: {field: item_mismatch, op: eq, value: true}
    - outcome: success
      when: {field: cart_updated, op: eq, value: true}
    - outcome: success
      when: {field: response_text, op: exists}
      verify_with_ml: true                 # ML decides success vs wrong
  ml: {wrong_classifier: sklearn, review_threshold: 0.6}   # rules | sklearn | llm_judge
  fallback: {outcome: no_answer, status: needs_review}     # nothing decided it: still scored, sent to review
cost_drivers:
  - {name: llm_input, category: infra, type: per_unit, signal: tokens_in, rate: 0.15, per: 1000000}
  - {name: platform, category: infra, type: allocated, pool: platform_monthly, owner_team: platform}
  - {name: agent_time, category: labour, type: allocated, pool: support_payroll, owner_team: support}
cost_pools:
  - {name: platform_monthly, category: infra, method: by_driver, driver_signal: compute_ms,
     estimate_monthly: 3000, expected_volume: 120000}
  - {name: support_payroll, category: labour, method: capacity, driver_signal: agent_minutes,
     capacity_units: 52000, estimate_monthly: 410000, currency: INR}   # rate = bill / capacity; the rest is idle
value_rules:                               # most specific match wins; "*" = wildcard
  - {type: add_to_cart, outcome: success, value: "cart_value * 0.03"}
  - {type: "*", outcome: wrong, value: -5}          # the statement's $5
  - {type: "*", outcome: looped, value: -10}        # the statement's $10
  - {type: "*", outcome: looped, channel: voice, value: -15}
  - {type: "*", outcome: errored, value: -2}
  - {type: "*", outcome: no_answer, value: -2}
aggregation: {team_value_split: cost_share}         # or primary
comparison: {baseline_outcome: errored}             # the default baseline on Compare
```

## 7. Outcome classification (hybrid: rules → ML → human)

0. **Lifecycle, so every transaction gets a result:** a transaction is open until an event matches `lifecycle.terminal_when` or it sits idle for `lifecycle.close_after_idle`. Open transactions are scored as `open` with a provisional outcome and re-scored on every new event. Closing by timeout sets `idle_closed`, which rules use for no answer.
1. **Condition DSL:** nested `all` / `any` / `not` with `{field, op, value}` leaves (eq, neq, gt, gte, lt, lte, in, exists). Never use `eval()`.
2. **Deterministic rules run first, in order.** If none match, or the matched rule has `verify_with_ml: true`, the configured ML classifier decides between success and wrong. If nothing can decide (no rule matched and there is no text for the ML), the `classification.fallback` outcome applies with status `needs_review`. Every transaction therefore has a cost, an outcome and an ROI, even if provisional. A property test checks that the number of current results always equals the number of transactions.
3. **Loop detection (derived signals `loop_score`, `loop_start`), method chosen in config:**
   - `embedding`, for conversations: embed the user turns (from the field named in `signals.loop_detection.source`) with sentence-transformers and take the max cosine similarity between turns. Fall back to difflib. Cache embeddings by text hash, because synthetic and real turns repeat a lot.
   - `sequence`, for processes without text: the same step or state repeating in the event sequence (a claim sent back to the same queue, a shipment re-routed through the same hub). `loop_score` is the share of repeated steps, and `step_repeats` counts them.
4. **"Wrong" detection:**
   - `sklearn`: TF-IDF + logistic regression on the text field named in `signals.ml_text`, trained on labelled synthetic transcripts (`scripts/train.py`), saved with joblib
   - `llm_judge`: an OpenRouter call with the industry rubric from config, returning JSON `{outcome, confidence, reason}`. The judge's own token cost is attributed to the transaction as an infra cost line.
5. **Confidence:** every result stores method + confidence. Below `review_threshold`, the status becomes `needs_review` and the ML best guess stays as a provisional outcome.
6. **Human review:** `GET /review`, `POST /review/{id}` saves the label, re-scores ROI, and stores the label for retraining.
7. **Late outcomes:** `PATCH /transactions/{id}/outcome` re-scores and keeps the history (e.g. a claim found to be wrong weeks later).
8. **Evaluation:** `scripts/evaluate.py` on a held-out labelled set gives per-class precision, recall, F1 and a confusion matrix, served at `GET /ml/metrics`.

## 8. Cost attribution (the core of the problem)

The statement says costs exist only at team/system level. The engine must bring them down to each transaction and prove the numbers add up.

**Driver types:**
- `per_unit`: signal × rate (tokens, api_calls, compute_ms, STT minutes)
- `rate_by_key`: signal × rate looked up by key (agent_minutes × rate by agent_role)
- `fixed`: flat amount per transaction
- `allocated`: a share of a cost pool

**Provenance:** every cost line is `measured` (from signals), `estimated` (provisional allocation) or `allocated` (from real actuals). Each line has an `owner_team`.

**Allocation (activity-based costing):**
- Before actuals arrive, allocated lines are *estimated* from `estimate_monthly / expected_volume` (or by driver share), and the result is `provisional`.
- `POST /actuals` takes a period's real totals (the monthly cloud bill, a team's monthly payroll), in any currency the `fx` table knows. The engine then recomputes allocations per pool using its `method`:
  - `capacity` (time-driven activity-based costing, for payroll and provisioned compute): rate = the bill ÷ the pool's practical capacity (`capacity_units`, or capacity sent with the actuals). Each transaction gets driver units × rate. **Unused capacity is the idle line.**
  - `by_driver`: share of a driver signal such as compute_ms, tokens or handle minutes. Spreads the whole bill, so there is no idle line; suits usage-billed pools.
  - `equal_split`
  - `weighted`: per-transaction-type weights
- Results become `final` once their period is reconciled.

**Reconciliation report (per period and pool):** actual vs attributed, coverage %, and **unallocated / idle capacity cost as its own line**, never silently dropped. An optional true-up scales allocations so the totals match the bill exactly.

Labour example (the numbers on the design's Costs screen): Support L1 payroll is ₹3.10L for about 36,900 paid minutes, so the rate is ₹8.40 a minute. A transaction with 3.2 agent minutes carries ₹26.88 of labour. The roughly 5,800 minutes nobody used are ₹0.49L of idle capacity, shown on their own line and not spread over transactions.

## 9. Value, ROI and waste

- **Value rules:** a fixed number, or a safe arithmetic formula over signals (e.g. `cart_value * 0.03`, `-claim_amount * 0.1`). Parse with `ast`; allow only numbers, signal names, `+ - * /`, `min`, `max`. Reject everything else.
- **Matching:** transaction_type × outcome, optionally narrowed by channel, journey or modality. The most specific match wins, with a deterministic tie-break documented in the README.
- **Per transaction (one definition, used everywhere):**
  - `cost_to_serve = infra + labour`
  - `outcome_value` = the value (positive) or penalty (negative) from the matched value rule
  - `net_value = outcome_value − cost_to_serve`, shown as **net return** in the reporting currency
  - `roi = net_value / cost_to_serve`, shown as a **percentage**; null when cost is 0
  - In the UI, "ROI" always means the percentage and "net return" always means the currency amount. Never label a currency amount ROI.
- **Waste cost:** for looped transactions, the cost of turns after `loop_start`, using the per-turn token field named in `signals.turn_tokens`.
- **The statement's own example is a golden test.** `tests/fixtures/problem_statement/` holds a small USD config and events, and `test_problem_statement_example` asserts:
  - a successful add-to-cart costs $1.00 to serve (infra plus labour)
  - a wrong outcome carries a −$5 penalty
  - a looped chatbot question carries a −$10 penalty
  - with errored and no answer set to −$2 in the fixture, outcome economics reports the loop's penalty as 5× each baseline
  - We read "$5" and "$10" as business penalties on top of the cost to serve. Both are shown separately, and the README says so.

## 10. Aggregation and comparison ("measured *or compared*")

- Group by one or two of: journey, channel, team, time period (day, week or month), transaction_type, outcome, modality, handling_mode, industry. Periods use the config's timezone, with period-over-period deltas on every metric.
- **Correct maths:** aggregate ROI = Σ net ÷ Σ cost, which is the cost-weighted mean of per-transaction ROI. Never the plain mean of per-transaction ratios. Document why in the README.
- **Team grouping:** cost groups by each cost line's `owner_team`, so a transaction touching two teams splits correctly. Value is split the same way: each team gets the share of the transaction's value or penalty that matches its share of the cost (`aggregation.team_value_split: cost_share`, or `primary` to give it all to the transaction's primary team). With `cost_share`, a team's ROI is the cost-weighted ROI of the work it touches, and team totals add up exactly to the overall total. Counts use the primary team. Document this.
- **Outcome economics:** per outcome, show the average cost to serve, the average value or penalty, net, and a multiplier against a baseline outcome (e.g. "a loop costs 3.2× an error"). The default baseline comes from `comparison.baseline_outcome`, and the UI can switch it (errored or no answer, the two the statement compares against).
- **Drill-down:** every aggregate figure links to the Transactions table with the same filters in the URL, so any number can be traced back to the transactions that make it.
- **Handling mode** (`ai_only`, `ai_then_human`, `human_only`) is assigned by the ordered `handling_mode` rules in config, using the same condition DSL, not by code.
- **Cost per successful outcome** = Σ cost of all attempts in the segment ÷ number of successes. Compare it across handling modes and channels for the same journey.

## 11. Ingestion ("every transaction")

- REST: single and batch, plus JSONL and CSV upload
- `sdk/roi_client.py`: a `@track_transaction` decorator and context manager that post events. `examples/toy_chatbot.py` is instrumented with it.
- `GET /data-quality`: share of cost measured vs estimated vs allocated, transactions with missing signals, open transactions, transactions decided by the fallback, needs_review counts, unknown transaction types or channels, duplicate events ignored
- `scripts/bench.py` (`make bench`): scores 100k transactions and prints throughput. Put the number in the README.

## 12. Insights (actionable)

- **Top money-losing segments,** ranked. Each has a one-line reason and a suggested action, with the saving computed by re-scoring under an assumption from config (e.g. "escalate the refund journey to a human after 2 repeats saves ₹X/week").
- **Anomaly detection:** rolling z-score on the daily loop rate, cost per transaction and net return, flagged on the time-series charts
- **Optional:** an LLM-written weekly summary when an API key is set

## 13. API (OpenAPI docs at /docs)

- `POST /transactions`, `POST /transactions/batch`, `POST /transactions/upload`
- `GET /transactions?industry=&journey=&channel=&team=&transaction_type=&outcome=&status=&from=&to=&sort=&cursor=&limit=`, `GET /transactions/{id}` (full receipt), `PATCH /transactions/{id}/outcome`
- `GET /dimensions?industry=&from=&to=`: the journeys, channels, teams, transaction types and modalities seen in the data, for filters and pivots
- `POST /actuals`, `GET /reconciliation?industry=&period=`
- `GET /roi/summary?industry=&group_by=a,b&period=&from=&to=` (any two dimensions, including team and time period), `GET /roi/timeseries`, `GET /roi/outcomes?baseline=`, `GET /roi/handling-modes`, `GET /roi/teams`
- `POST /rescore?industry=&from=&to=`: re-score a range after a back-dated config or late actuals, keeping history
- `GET /insights`, `GET /data-quality`
- `GET /configs`, `POST /configs` (create a new industry from YAML: validate, then save as a draft), `GET /configs/{industry}/versions`, `GET /configs/{industry}/{version}`, `GET /configs/{industry}/diff?a=&b=`, `POST /configs/{industry}/preview` (re-score stored data with a draft config and return the impact), `POST /configs/{industry}/publish`, `POST /configs/{industry}/rollback?to=`
- `GET /review`, `POST /review/{id}`, `GET /ml/metrics`
- `GET /stream` (SSE for live mode)

## 14. Frontend

**Design reference (source of truth for visuals):** the `design/` folder, exported from the Claude Design canvas and built with the Hallmark design skill. Read `design/DESIGN_HANDOFF.md` first. It names the chosen theme (Coral, Dusk or Wayfind). Then match each screen in `design/<Theme>-*.dc.html`. Copy the tokens from `design/<theme>.css` and the component rules from `design/app.css` into the build (Tailwind theme plus one global stylesheet). Do not reuse the canvas runtime (`support.js`, `<x-dc>`, `{{…}}`, `<sc-for>`).

**Shell:** a top bar, not a sidebar. It holds the wordmark, seven tabs (Overview, Flows, Compare, Transactions, Costs, Config, Review) and the industry and period selects. The tab row scrolls sideways on narrow screens.

**Design rules (Hallmark floor, keep them in code review):**
- Every colour, font and space comes from a token. No literal colours or fonts in components.
- No eyebrows. No labels in tracked capitals or small caps: labels, table heads, tags and tabs are sentence case and untracked.
- No middle-dot meta strings, no arrows glued to link text, no decorative status dots, no em or en dashes in copy.
- No card inside a card, no icon tiles, no KPI wall. Figures live in the statement, stat rows and tables.
- Tables come before cards: sentence-case heads, horizontal rules only, numbers right-aligned in tabular figures.
- Charts: one series argues in the theme's signal colour (penalties, loops, losses); everything else stays in a neutral ramp. Every series is labelled. One y-axis, solid hairline gridlines, bars from zero, hover tooltips.
- Controls are 40px with every state (hover, active, focus-visible, disabled). There is one primary button per screen.
- `:focus-visible` on everything interactive. Motion only for state, with a reduced-motion fallback.

**Other rules:**
- Chart and panel titles state the insight, not just the metric (e.g. "Refund status sends ₹0.78L of cost straight into loops").
- Currency formatting via `Intl.NumberFormat` from the config's `currency` and `locale` (en-IN shows lakh, en-US shows thousands). Use "−" for negatives, never red for debits.
- "ROI" is always the percentage (net return ÷ cost to serve). "Net return" is always the currency amount. Never put a currency amount next to the word ROI.
- Global filters (industry, period, time bucket) live in URL query params, so views are shareable.
- Nothing industry-specific is hardcoded in the UI. The industry list, transaction types, outcome labels, currency and locale come from `GET /configs`. Journeys, channels and teams for filters and pivots come from `GET /dimensions`.
- Every aggregate figure (a pivot cell, a team row, a leak row, an outcome row, a point on the trend) links to Transactions with matching filters.
- Every region that loads data has loading, empty and error states, drawn on `<Theme>-States.dc.html`.

**Pages:**
1. **Overview:** the signature **statement** (value created, less infra, labour and penalties, down to net return, with an inline bar per line and a stat row led by ROI), a ranked list of fixes with their savings, daily net return with the anomaly marked, and how transactions ended (stacked bar plus table)
2. **Flows:** **Sankey** channel → journey → outcome, sized by money (toggle cost / net return / transactions), plus the biggest-leaks table
3. **Compare:** a **pivot table** whose rows and columns are picked from journey, channel, owner team, week, transaction type, handled by and modality (default journey × channel), with a metric switch (net per transaction, ROI, net total, cost per success). Then outcome economics with a baseline picker (errored or no answer), and the handling-mode comparison.
4. **Transactions:** a table filtered by journey, channel, owner team and outcome (the period comes from the top bar), with an **ROI column**. Choosing a row opens its **receipt**, the same statement object for one transaction: net return and ROI, cost lines with provenance and owner team, the value rule, why it ended that way, signals, config version and hash.
5. **Costs:** reconciliation by cost pool (actual vs attributed, coverage, idle shown separately), **net return and ROI by owner team** (with the value-split rule stated), provenance, data quality
6. **Config:** what the live version defines (transaction types, outcome categories, cost drivers, values and penalties, each a count you can open), the version list with rollback, YAML diff, a value-rule slider with a **live impact preview**, publish with a change note, and **New industry from YAML**: paste or upload, validate, publish, and the industry appears in the top-bar select without a restart
7. **Review:** who decided outcomes (rules, judge, people), per-class metrics, confusion matrix, the review queue
8. **Live mode** (toggle in the top bar): a simulator streams transactions over SSE from the selected industry's `simulation` block, and the Overview updates in real time. It works for an industry added a minute ago from YAML.

## 15. Demo data

`scripts/generate_data.py` is driven by each config's `simulation` block, for **every** config that has one, so the YAML-only 7th industry gets data with no code change. It produces 90 days of transactions with realistic chat and voice transcripts for chatbot/voice transactions, multi-step event sequences (some with repeated steps) for process industries, some transactions left open or closed by the idle timeout, monthly actuals for completed months (leaving about 10–15% idle cost), and a labelled hold-out set for ML evaluation.

**Volumes:** at `SEED_SCALE=1` the chatbot matches the design (about 48k transactions in November) and the other industries run about 5k a month. `docker compose up` seeds at `SEED_SCALE=0.25` so the first start takes about a minute; ratios, rankings and the planted stories hold at any scale. Seed with bulk inserts. The design's figures are targets for the story, not exact values.

Plant these stories so the dashboard surfaces them:
1. The chatbot refund journey loops often and is net-negative despite high volume. The insight suggests escalating after 2 repeats.
2. In insurance claims, AI-assisted handling is cheaper per success than human-only, but wrong approvals carry large penalties. Claims sent back to the same queue show up as looped through `sequence` loop detection.
3. The hospital_admin voice agent has a no_answer spike in one week, flagged as an anomaly.
4. Ecommerce v2 raises the loop penalty, and config compare shows the impact. Ecommerce reports in USD with the statement's $1, $5 and $10.
5. The two support teams carry most of the cost and show negative ROI on the work they touch, while the AI and platform teams are strongly positive.

## 16. Tests (pytest, coverage ≥ 80%)

- **`test_problem_statement_example`:** the golden test from §9 ($1, $5, $10, and the comparison against errored and no answer)
- Condition DSL; formula evaluator safety (rejects attribute access, calls, imports)
- `test_classification_rules`: rules run in order, `verify_with_ml` hands over to the classifier, custom labels map onto the five canonical outcomes
- `test_handling_mode_rules`: handling modes come from the ordered config rules, not from code
- Loop detection, both methods (`embedding` and `sequence`)
- Lifecycle: a terminal event closes a transaction; the idle timeout sets `idle_closed` and leads to no answer; open transactions re-score on each event
- `test_every_transaction_gets_a_result`: property test that current results always equal transactions, including the fallback path
- Each cost driver type; currency conversion through `fx`
- Allocation methods, including `capacity`: a hypothesis property test that allocated + idle always equals actual
- `test_value_rule_specificity`: the most specific value rule wins, with the documented tie-break
- `test_roi_maths` (`roi = net ÷ cost`, null at zero cost) and `test_ratio_of_sums` (aggregate ROI is Σ net ÷ Σ cost)
- `test_team_value_split`: team totals add up to the overall total, and with `cost_share` each team's ROI is the cost-weighted ROI of its transactions
- `test_version_selection` by date; config inheritance; pinned `extends`; rollback; validation errors
- Idempotent ingestion; multi-step merge; derived dimensions; late-outcome re-score; review re-score
- `test_engine_has_no_web_imports`
- **Agnosticism tests:** the YAML-only `professional_services` config; a made-up industry created in a temp folder and run end to end; a guard test that scans engine, API and frontend source for industry names and domain words
- At least one API test per endpoint group

CI runs ruff, mypy and pytest on every push.

## 17. Repo deliverables

- README: the problem in 3 lines; screenshots or a GIF; a Mermaid architecture diagram; the coverage matrix from §1a with file paths added; the statement's $1 / $5 / $10 example worked through by the engine; an annotated config; how to add a new industry with only YAML; run instructions; curl examples; benchmark number; design decisions and trade-offs; next steps
- **Next steps** to list: OpenTelemetry GenAI / LLM-gateway ingestion, Kafka streaming, ClickHouse for analytics at scale, multi-tenant auth and RBAC, approval workflow for config publishing, and estimating values/penalties from data (e.g. churn after loops, A/B tests) instead of assuming them
- `DECISIONS.md`: a running log of each design decision and its trade-off
- A 5-minute demo, first planned as a written script and delivered as a recorded walkthrough video (the script was removed once it was recorded). It includes adding an industry live: paste its YAML on Config, publish, pick it in the top bar, turn on Live mode and watch its transactions get scored, all without touching code. If live mode was cut, upload a small CSV of that industry's events instead.

## 18. How to work with me

1. **First show me a plan:** folder structure, data model, and the build order, plus a table mapping each `design/*.dc.html` screen to its React page and components. Wait for my OK.
2. Build in the phases below. At the end of each phase the app runs and all tests pass.
3. After each major module, explain in 3–4 lines what it does and why, and log it in DECISIONS.md. I must be able to defend every decision in an interview.
4. Don't add features beyond this spec without asking.
5. At the end: run everything end to end, fix all errors, record the walkthrough, and give me a `.gitignore` and the git commands to push to a new public GitHub repo.

## 19. Phases (priority order; if time runs short, cut from the end)

1. **Engine core:** models, config loading/inheritance/pinning/validation/versioning, condition DSL, lifecycle and fallback, rule classification, sequence loop detection, cost drivers, fx, allocation (including capacity) + reconciliation, value rules, ROI, aggregation with the team split, the golden problem-statement test, tests
2. **API + ingestion + config-as-product:** endpoints, SDK, idempotency, multi-step, derived dimensions, late outcomes, rescore, diff/preview/publish/rollback, creating an industry from YAML, data quality, demo data generator, benchmark
3. **Frontend core:** Overview, Compare (pivot and baseline picker), Transactions (filters, ROI column) + receipt, Costs (team ROI)
4. **ML + insights + agnosticism:** loop embeddings, wrong classifier, review queue, evaluation, insights, anomalies, the Review page and Config page (including New industry from YAML), then the YAML-only 7th industry. **Never cut this phase's agnosticism proofs; they answer the statement directly.**
5. **Polish:** Flows Sankey, live mode, Docker/CI polish, README screenshots, optional deploy to Render or Railway for a live link
