# Decisions

A running log. Each entry: what it does, why, and the trade-off.

## Phase 0: plan

**Plan approved with changes (17 Dec 2026).** See `docs/PLAN.md`. Phase 5 must finish by 22 Dec; if a phase slips, the Q13 cut order applies at once.

**Classification before the ML classifier exists (P1 to P3).** A rule with `verify_with_ml` keeps its own outcome as provisional when the classifier abstains. Text that no rule matches gets the fallback outcome with `needs_review`, method `fallback`. Why: nothing can read the text yet, and every transaction must still get a result. Trade-off: some transactions sit in review until Phase 4, which then re-scores every fallback result.

## Phase 1: engine core

**Tooling: Python 3.12 with uv, one distribution with three packages.** `roi_engine` depends only on pydantic, pyyaml and tzdata. FastAPI is in the `api` extra and Typer is in the `cli` extra. Why: anyone can `pip install` the framework without a web stack, and the lockfile makes CI and Docker reproducible. Trade-off: one repo-wide version, so the engine can't be released on its own schedule.

**`models.py`: Pydantic for input, dataclasses for output.** Events are validated Pydantic models, so a bad payload fails with a readable message. Results and cost lines are slotted dataclasses, because the engine builds 100k of them per run. Trade-off: two modelling styles. The API will need response schemas anyway.

**`dsl.py`: the condition DSL is compiled to closures.** A condition is validated as a Pydantic tree (exactly one form per node, `in` needs a list, ordering ops need a number or a string), then compiled once into Python closures. Why: no `eval`, no per-transaction parsing, and errors surface at config load. A missing field makes the comparison false instead of raising, because rules routinely refer to signals that only some transactions carry. Trade-off: `eq` follows Python equality, so `true == 1`.

**`formula.py`: whitelisted `ast` formulas.** Allowed: numbers, names, `+ - * /`, unary minus, `min`/`max` with two or more arguments. Formulas are also capped at 500 characters and 32 levels deep. Everything is checked when the config loads and compiled to closures. A missing or non-numeric signal raises `MissingSignal`. The value step then prices the transaction at 0 and records the signal in `missing_signals` for data quality. Trade-off: no `**`, `%` or conditionals; the spec doesn't need them, and a smaller surface is easier to defend.

**`config/schema.py`: one strict Pydantic model for a resolved config.** Every model forbids unknown keys, so a typo fails loudly. Cross-references are checked after inheritance:
- a driver's pool exists, has the same category and is allocated by only one driver;
- `reconcile_pool` names a `measured` pool;
- every currency used has an `fx` rate;
- rule and value-rule outcomes are canonical or custom labels;
- custom labels don't shadow canonical names;
- rule ids are unique.

Rule ids default to `rule_N` and `value_N`. Trade-off: the schema adds `channels` (known channels, for data quality), `label`/`labels` (display names, approved Q3) and the `measured` pool method with `reconcile_pool` (approved Q2).

**`config/loader.py` + `resolve.py`: pinned inheritance, deep merge, content hash.** The loader discovers folders, and no industry list exists anywhere. Every `extends` entry must be pinned (`@vN`), and an unpinned parent is an error. Merge rules:
- mappings merge recursively, and the child wins;
- lists of named items (`cost_drivers`, `cost_pools`) merge by `name`, so a child can override a shared driver's rate or add `reconcile_pool` without copying it;
- ordered lists (rules, value rules) are replaced whole, because splicing ordered rules across files would make their order unreadable.

The hash is SHA-256 over canonical JSON of the resolved content. `version`, `effective_from` and `extends` are never inherited. Trade-off: to change one classification rule, a child must restate the whole list.

**`config/select.py`: version selection and rollback.** The selected version is the highest whose `effective_from` (midnight in the config's own timezone) is at or before the transaction's first event. A higher version wins a tie on date. Rollback republishes an earlier version's text as a new version number, rewriting only the `version` and `effective_from` lines so comments survive. By default it takes the live version's effective date, so it replaces the bad version wholesale, including on re-score. Trade-off: that default rewrites history on re-score. An explicit `effective_from` gives the "from today" behaviour instead.

**`config/diff.py`: two diffs.** A unified text diff shows what a person wrote. A resolved diff shows leaf paths after inheritance (`cost_drivers[llm_input].rate`), which reveals changes that came in through a moved pin. Named lists diff by name, not position.

**`merge.py`: signal merge with type defaults.** Unlisted signals default by type: numbers sum, lists concatenate, everything else keeps the last value. Events merge in timestamp order with `event_id` as the tie-break, so arrival order never changes a result. A `sum` over a non-number keeps the latest value instead of failing. Trade-off: a numeric status code must be listed as `last`, as the shipped configs do.

**`lifecycle.py`: terminal condition per event, idle timeout against `now`.** `terminal_when` is tested on each event's own signals, not on the merged view, so a late out-of-order event can't un-close a transaction. Idle closure compares the last event with an explicit `now`, which keeps scoring deterministic and testable. Trade-off: callers must pass `now`; the CLI and API default to the wall clock.

**`derive.py`: derived dimensions and handling modes.** Both are ordered first-match rule lists in the same DSL. A value the source sent always beats a derived one. Unknown transaction types and channels are flagged on the result, never dropped.

**`signals.py` + `loops/`: derived signals and loop detection.** The engine computes `duration_s`, `event_count`, `idle_closed`, `step_repeats`, `loop_score` and `loop_start`; these names are reserved and override sent values. `sequence` counts steps that repeat an earlier one: `loop_score` is the share of repeats, and `loop_start` is the first repeat. `embedding` takes the max pairwise similarity between turns. Phase 1 ships its difflib fallback (normalised text, cached), which the spec requires anyway. The similarity function is pluggable, so Phase 4 adds sentence-transformers without touching the pipeline. Trade-off: difflib catches near-verbatim repeats, not paraphrases, until Phase 4.

**`classify.py`: rules, then the classifier, then the fallback.** The behaviour is described under Phase 0. The `Classifier` protocol returns a prediction or `None` (abstain). The stub always abstains. Below `review_threshold`, the ML guess stands with `needs_review`. Confidence is 1.0 for a deterministic rule and 0.0 for the fallback. Trade-off: "provisional" mixes two causes, an unverified rule and estimated cost. The reason line tells them apart.

**`costs.py` + `fx.py`: four driver types, owner teams, conversion.** `per_unit`, `rate_by_key` and `fixed` are measured. `allocated` is estimated from `estimate_monthly` until actuals arrive:
- capacity pools charge the capacity rate;
- `by_driver` charges `expected_units` if set, else a flat per-transaction share;
- `equal_split` and `weighted` charge per transaction, with weights relative to an average transaction of 1.0.

The owner team is the driver's, else the pool's, else the transaction's own team. Amounts are converted into the reporting currency, and the original amount and currency are kept. Zero-amount lines are skipped. Trade-off: money is a float, rounded only at display. 100k-row sums stay well within a cent, and `Decimal` would be several times slower.

**`allocation.py`: activity-based costing and reconciliation.**
- `capacity`: the rate is the bill ÷ max(capacity, usage). When usage exceeds capacity, the bill is spread over actual usage, so idle is never negative and nothing is over-attributed.
- `by_driver`, `equal_split` and `weighted` spread the whole bill, so they have no idle line.
- `measured` pools are never allocated. Their per-unit lines are compared with the invoice, and the gap shows as unattributed.

`attributed + idle = actual` holds by construction, and a hypothesis test checks it. True-up scales the lines to the bill. A transaction's period is the month of its first event in the config's timezone. The latest upload per pool and period wins. Trade-off: pools are scoped to one industry, so a team shared across industries needs a pool in each config.

**`value.py`: most specific rule wins, with a documented tie-break.** Rules are ranked:
1. by how many narrowing fields they set (custom label, type, journey, channel, modality);
2. then by fixed precedence: custom label > type > journey > channel > modality;
3. then by config order.

The order is computed once at compile time. A custom label counts as a narrowing field, so `partial_success` beats a plain `success` rule. Trade-off: the precedence is a judgement call (a type-specific rule beats a channel-specific one). It is written down and tested.

**`roi.py`: one definition of the money.** `cost_to_serve = infra + labour`, `net = value − cost`, and `roi = net ÷ cost`, which is `None` when cost is 0. Waste exists only for loops: it is the cost share from `loop_start` on. With per-turn tokens the share is weighted by tokens; without them it is the share of steps. **Change from SPEC §9 (approved 17 Dec):** §9 defines waste as "the cost of turns after `loop_start`", priced by per-turn tokens. We use the per-turn tokens only to find the share, and apply that share to the whole cost to serve, labour included, which matches the design's receipt. Trade-off: waste is larger than the token cost alone, on the view that a person stuck in a loop is wasted too.

**`aggregate.py`: ratio of sums and team split.**
- ROI is Σnet ÷ Σcost, never the mean of ratios. One cent of cost at +5000% would otherwise drown out everything, and a test shows it.
- Teams: cost groups by each line's owner. With `cost_share`, value splits by cost share, so team totals add up exactly (property test) and team ROI is the cost-weighted ROI of the work the team touches (property test). A zero-cost transaction has no ROI to weight, so its value goes to the primary team. Counts use the primary team.
- Outcome economics returns both multiples: net (shown in the UI, as in the design) and value or penalty (the golden test's 5×), as approved in Q1.
- Weeks start on Monday and are labelled by their start date.

**`pipeline.py`: `score(events, config) -> results`.** Steps: dedupe by `event_id` → group by (tenant, transaction_id) → build the transaction → classify → cost. If actuals are given, the allocated pools are re-costed per period and a reconciliation is produced. The steps then finish with value, ROI and waste. Conditions and formulas are compiled once per config hash. Status: `open` while the transaction is open; else `needs_review`; else `provisional` (unverified rule or estimated cost); else `final`. Benchmark: about 20k transactions a second on one core, engine only (`make bench`). Trade-off: `score()` takes one config. Picking a version per transaction is the caller's job (`select_version`), which the API does in Phase 2.

**Phase 1 review answers (17 Dec).** Approved: the rollback default (the live version's effective date); transaction time = first event; the schema additions; payroll figures in YAML (the design-numbers rule is about code). The team-ROI property test covers only transactions with a cost, because a zero-cost transaction has no ROI; the totals-add-up property still includes zero-cost transactions, and a separate test pins the zero-cost rule. `score()` doesn't check that events belong to the config's industry; Phase 2 adds a test that each event is scored with its own industry's config.

**Golden fixture: `tests/fixtures/problem_statement/`.** It is a standalone USD config: $0.40 of API calls plus $0.60 of agent time = $1.00 to serve an add-to-cart. A wrong item is −$5, a looped chat question −$10, and errored and unanswered are −$2 each. That gives 5× each baseline. Penalties sit on top of the cost to serve, so the wrong add-to-cart's net return is −$6.

**Shipped configs.**
- `_shared/llm_pricing` v6 and v7: a price cut.
- `_modalities/chat` v1 and v2, and `_modalities/voice` v1.
- `ecommerce` v1 and v2, in USD. The loop penalty goes from −$6 to −$10, and the pins move.
- `chatbot` v1 to v3, in INR: capacity-priced L1 and L2 payroll and compute, with LLM and speech measured against invoices.

Simulation blocks come in Phase 2. Why both stories: the approved Q7.

**Guard test: whole words, identifiers split.** Identifiers are split on `_` and camelCase before matching, so `cart_value` is caught but `cartography` and "inheritance chain" are not. Industry folder names come from `configs/` automatically, and multi-word entries match as phrases. "order" and "policy" are not banned. Phase 1 scans `roi_engine`, `roi_api` and `roi_cli`; Phase 4 adds `frontend/src`. The test caught one slip during the build: an example in a docstring.

**Docker in Phase 1.** CLAUDE.md requires `docker compose up` to start cleanly at the end of every phase. In Phase 1 it runs only the API container: it validates every config on boot, then serves `/health` and `/docs`. Postgres and seeding come in Phase 2. `make seed` says so instead of pretending.

## Phase 2: API, ingestion, config as a product

**Negative driver units are ignored (fix).** The every-transaction property test found that a negative signal (`calls: -5`) produced a negative cost. Missing, zero or negative units now produce no cost line, and count as zero units in allocation. Trade-off: bad data is silently costed at zero. Phase 2's data-quality view is where it surfaces.

**`score_batch()`: many industries and versions in one call.** Each transaction is priced by its own industry's config, named on its first event, in the version in effect at that event. A transaction from before the first version takes the earliest version. One with no config at all comes back in `unscored`, never dropped. A bill is allocated over every transaction of its industry and period, even when they were priced by different versions: the newest version in the period defines the pool, and each transaction's units come from its own version. Stored allocation rates price transactions in a period reconciled earlier, and a person's label (late outcome or review) overrides classification. Transaction ids are unique within a tenant, so the same id in two industries of one tenant is one transaction. Trade-off: sources that reuse ids across industries must send different tenants.

**Database tables and the first migration.** SQLAlchemy 2 with typed declarative tables and one Alembic migration, checked by a test that upgrades a fresh database, compares it with the declared tables and downgrades again.
- **Results keep history:** a re-score inserts a new row and clears `is_current` on the old one. A partial unique index allows exactly one current result per transaction.
- **Results are denormalised:** they carry their dimensions and their local `day`, `week` and `month` (in the config's timezone), so every aggregate is a plain GROUP BY on `results`, joined to `cost_lines` only for teams and provenance.
- **Timezones:** a `UTCDateTime` type keeps timestamps timezone-aware on SQLite as well as Postgres.
- **Human labels:** `review_labels` already holds late outcomes, and Phase 4 adds review labels to it.

Trade-offs: denormalising means a re-score must rewrite the dimensions, which it does anyway because every re-score writes a new row. Money is stored as float (see Phase 1).

**Config store.** The database is the source of truth. `DbSource` implements the engine's `ConfigSource`, so files and the database resolve through the same code. Seeding validates the whole folder first and then inserts any missing file versions as published.
- **Rows are append-only.** A draft is a new version number, and publishing only flips its status. Rollback publishes an earlier text as a new version, after any drafts.
- **New industries come from YAML:** POST `/configs` with a new name validates the file against the published libraries and saves it as a draft. Its version must be above every existing version of that name.
- **Caching:** resolved configs are cached by a key built from the text and every parent's text, so a change anywhere in the chain is a cache miss.
- **Errors:** an invalid config returns 422 with the full list of problems, already formatted as `path: message`.

Trade-off: the store loads every config row per request. That's a few dozen small rows, and it keeps the code simple.

**Ingestion and scoring with history.**
- **Idempotent:** an event whose `event_id` is already stored, or repeated within one batch, is counted per industry and day as a duplicate and otherwise ignored.
- **Unknown industries:** events for an industry with no published config are rejected with a reason and not stored. Unknown transaction types and channels are stored, scored and flagged.
- **Re-scoring:** every touched transaction is re-scored from all of its stored events through `score_batch`, using the stored allocation rates for reconciled periods and any person's label.
- **History:** while a transaction is open, its provisional result is overwritten in place; after it closes, every re-score adds a version (seq + 1) with its own cost lines.
- **Idle sweep:** a background task every `SWEEP_SECONDS` (default 60) re-scores open transactions that have been quiet longer than their industry's shortest idle timeout. The engine decides whether each one closes.
- **Uploads:** JSONL or CSV. CSV cells are typed (booleans, numbers, JSON lists), and bad lines are reported with their line numbers instead of failing the upload.

Trade-off: a batch re-scores whole transactions, so a 50-event transaction pays for all its events on each new one. That's fine at these sizes; a streaming system would keep running merge state instead.

**Actuals and reconciliation.**
- **Bills:** POST `/actuals` stores each bill (every upload is kept, and the latest per pool and period wins) and re-allocates the whole period through `score_batch`. Every transaction in it gets a new result version with allocated lines, and the allocation run is stored.
- **Late arrivals:** a transaction that arrives after its period's bill is priced at that run's rate.
- **Reconciliation** is computed live from the current cost lines: actual vs attributed, coverage, idle (unused capacity, or the unattributed gap on a measured pool) and the still-estimated remainder. It always agrees with what the transactions carry.
- **Status:** a result is final only when every pool it touches has a bill, so one missing bill keeps the period's results provisional.
- **Validation:** bad input (unknown pool, a currency the fx table lacks, a malformed period) returns every problem in one 422.

Trade-off: a bill re-scores the whole period, about 12k transactions a month at the demo scale. That's fine as a batch job; at real scale it would run as a background job.

**Transactions: list, receipt, late outcomes and re-score.**
- **One filter set everywhere:** the list and every aggregate take the same filters (`services/filters.py`), so any figure can drill down with its own query string. Besides §13's filters there are `primary_team`, `handling_mode`, `modality`, `week`, `month`, `custom_label`, `method` and `q`; they're needed so every pivot cell can drill down (approved Q10).
- **Teams and dates:** `team` means "has a cost line owned by this team", matching team costing. `from` and `to` are local days in the industry's timezone.
- **The receipt** carries the statement for one transaction, the readable rule that decided it, the matched value rule, cost lines with provenance and owner, the signals, the config lineage and hash, and the full history.
- **Late outcome:** stored as a person's label, so it survives every later re-score.
- **`/rescore`:** re-prices a range under the versions now in effect, and returns totals before and after.

Trade-off: the cursor is an opaque offset, not a keyset. That's simple and works for any sort; under concurrent inserts a page can shift by a row, which is acceptable for a dashboard.

**Aggregates in SQL, checked against the engine.** Every `/roi/*` endpoint is a GROUP BY on current results. SQL produces the sums, and the engine's `Totals` computes the ratios (ROI = Σnet ÷ Σcost, cost per success). The outcome economics reuse the engine's `outcome_rows`. A test re-scores the same events with the engine and checks that journey × channel, both team splits and the outcome counts match the SQL.
- **Teams:** costs are summed per owner team from the cost lines. Value and waste are shared by cost share. A zero-cost transaction gives its value to its primary team, and counts use the primary team, so team totals add up to the overall total (tested).
- **Summary:** takes any two dimensions, including `team` and `period` (day, week or month, from the stored local buckets). When `from` and `to` are set, it also returns the same window shifted back by its own length, for period-over-period deltas.
- **Handling modes:** the recommended mode is the one with the best net return per transaction in the filtered segment.
- **Data quality:** cost by provenance, missing signals, open, fallback and needs-review counts, unknown types and channels, and duplicate events ignored.

Trade-off: two queries per team view, against a simpler but slower Python rollup.

**Config preview, and publishing with a re-score.** POST `/configs/{industry}/preview` takes a draft (YAML not yet saved, or a saved draft version) and re-scores the industry's stored transactions in a window without saving anything. The default window is the 30 days up to the latest data. It uses the same stored allocation rates and human labels as the live results, so the difference is the draft's alone. It returns current and draft totals, the number of transactions whose net changes, and the change per outcome. Publish and rollback accept `rescore: true` to re-price stored transactions from the version's effective date, with history kept (trigger `publish`). Trade-off: preview re-reads the window's events each time, which takes about a second at the demo scale. The Phase 4 slider may need a faster value-only path.

**CLI against the database.** The new commands are `roi db upgrade`, `roi config load`, `roi config publish NAME VERSION` (or `--file` to save and publish a new version in one step), `roi config rollback NAME --to N` and `roi rescore INDUSTRY --from --to`. Publish and rollback take `--rescore`. They call the same services as the API, and their database imports are lazy, so `roi config validate` and `roi score` still need only the engine. Trade-off: the CLI writes to the database directly rather than calling the HTTP API. That's simpler for ops and CI, but it bypasses any future API auth.

**SDK and the toy chatbot.** `sdk/roi_client.py` uses only the standard library, so any Python service can drop it in. `client.transaction(...)` is a context manager, and `@client.track_transaction(...)` wraps a function and passes it the transaction if it asks for `txn`.
- **Batching:** events are buffered and sent in one batch when the block ends.
- **Failures still count:** if the code raises, an error event is added first (the error signals are configurable), so the failure is scored.
- **Never breaks the host:** sending failures are logged and swallowed unless `raise_errors=True`.
- **The example:** `examples/toy_chatbot.py` runs four conversations: a plain answer, a repeated question (scored as looped), an account change, and a crash (still scored).

The tests drive it through the API with an injected transport. Trade-off: one HTTP batch per transaction, not a background queue. A transaction is lost if the API is down, which is acceptable for a demo SDK.

**Config-driven demo data (`roi_engine/simulate.py`, `config/simulation.py`).** The generator knows no industry. It reads the `simulation:` block:
- **Traffic:** daily volume at SEED_SCALE=1, a weekend factor, active hours, and channel mixes.
- **Recipes:** per transaction type, a weighted set of recipes. Each recipe gives user turns from text pools (with an optional repeated question) or process steps, plus signals per event, per channel and on the last event, and whether the transaction reaches a terminal event.
- **Spikes:** recipe weight multipliers on given dates.
- **Bills:** shaped by the same block (see below).

It never writes an outcome: the engine classifies the generated signals like any real traffic. Signal names come from the config (the loop-detection source, `turn_tokens`, `ml_text`). Replies get paraphrase noise (filler, case, punctuation, typos). Repeated questions get only light noise, so near-verbatim loop detection still sees them until embeddings arrive in Phase 4. A recipe's `label` adds the reply and its template id to a labelled set, so Phase 4 can split training and held-out data by template.

`plan_actuals` derives bills for completed months from the generated usage:
- capacity pools: the estimate, with paid capacity set so the configured utilisation is used (idle of about 10–15%);
- other allocated pools: the estimate;
- measured pools: what was measured, plus a small invoice gap.

Bills scale with SEED_SCALE and are prorated for the partial first month, so per-transaction costs and ratios are the same at any scale. The simulation schema lives in `config/` because the config schema validates it, and the generator imports from there, which avoids an import cycle. Trade-off: a recipe is a planned mix of signals, not an agent simulation; enough to plant stories, too regular to discover new ones.

**Six industries with planted stories.**
- **New configs:** `voice_agent`, `insurance_claims`, `hospital_admin` and `supply_chain` join `ecommerce` and `chatbot`. Every latest version now carries a simulation block.
- **Insurance and supply chain** use `sequence` loop detection (a claim sent back to a queue, a shipment re-routed through a hub). **Hospital and voice** extend the voice modality.
- **Ecommerce rescaled:** its support payroll capacity and the platform pool's expected volume were scaled to about 5k transactions a month (SPEC §15); the spec's example numbers assumed far more traffic. A successful add-to-cart now costs about $1.00, with −$5 and −$10 penalties.
- **Chatbot tuned:** success values and the recipe mix were tuned until November roughly reproduces the design's story: ROI about 100% (design 106%); support L1 about −28% and L2 about −17% (design −30% and −15%); AI platform +375% and platform +441% (design +379% and +429%); refunds net-negative despite high volume, with AI then a person beating AI alone.
- **Other stories:** the 22 November errored spike, the hospital's no-answer week (9 to 15 November), and insurance AI triage being cheaper per success but wrong approvals costing far more.

`tests/engine/test_demo_stories.py` pins every story, so a config tweak can't silently break the demo. Trade-off: the numbers are tuned, not discovered. Every value and penalty is a stated assumption in YAML, which is the point.

**Seeding.** `roi seed` (and `make seed`) loads the configs, then generates 90 days ending on `DEMO_END_DATE` for every industry whose latest version has a simulation block.
- **Scoring:** events go in with bulk inserts, and each month is scored on its own. A first pass measures the month's usage, `plan_actuals` turns that into bills for completed months, and a second pass allocates those bills and is persisted with the allocation runs. Memory stays bounded by one month, at any scale.
- **Labelled set:** the replies are written to `data/labelled.jsonl` for Phase 4.
- **`--if-empty`:** makes it safe for Docker to seed on every start.
- **Without a database:** `scripts/generate_data.py` writes the same events and bills as files, ready for the upload and actuals endpoints.

At SEED_SCALE=0.25 it seeds about 52k transactions and 117k events in about 25 seconds on SQLite. Trade-off: each completed month is scored twice, the price of deriving realistic bills from the generated usage.

**Benchmark on generated traffic.** `make bench` uses the chatbot simulation: multi-turn conversations with text loop detection, the heaviest industry. It measures the engine alone (100k transactions: about 10k a second on one core) and the API ingest path (10k transactions stored idempotently, re-scored and persisted with history into a fresh SQLite database: about 2k a second in 2,000-event batches). Trade-off: SQLite and one process. Postgres with parallel workers would be the production number, but this one is reproducible on any laptop.

**Docker Compose with Postgres, and bulk writes.** `docker compose up` starts Postgres, then the API container runs `roi db upgrade`, `roi seed --if-empty` and uvicorn. The first start serves in about a minute with about 52k transactions; later starts skip seeding.
- **Bulk writes:** profiling showed SQLAlchemy's ORM bulk inserts taking a per-row path on Postgres. Bulk writes now use the Core table, and on Postgres they use `COPY`, with result ids reserved from the sequence so the cost lines can be written without RETURNING. That took the first start from 94s to 64s.
- **Tests on both databases:** the API tests run on SQLite by default and on Postgres when `TEST_DATABASE_URL` is set. CI runs both, and all 41 pass on Postgres locally.

Trade-off: the COPY path is Postgres-only code, but the same tests cover it on both databases.

**Demo window pinned to a date.** The seed's 90 days end on `DEMO_END_DATE` (default 2026-12-15 since the review fixes; first 2026-12-31, at the end of that day in each industry's timezone), not today. A reviewer who runs `docker compose up` in January sees the same stories, dates and numbers as the recording and the README, because the RNG seed was already fixed. November stays complete and billed; December stays estimated, because a month only gets bills once the window has passed its end. Trade-off: before 31 December the demo holds future-dated transactions. The few ecommerce transactions still open at the window's end are closed by the idle sweeper only once real time passes them, so a later run differs by those few no-answer results, not by any story.

## Phase 3: frontend core

**Value created and penalties as separate sums.** `Totals` keeps the signed `value` and adds `penalties`, the sum of negative values. Value created (`gains`) is the difference. The Overview statement needs these lines: value created, less infra, labour and penalties, down to net return. The SQL path and the team split carry it too, under the same cost-share rule as value, and the SQL-vs-engine test covers it. Trade-off: one more sum in every aggregate query, which is cheap next to computing the split in the browser from per-transaction rows.

**What the dashboard reads that the API didn't return.**
- **Previous window:** for a window of whole calendar months it is the same number of months before it, so November compares with October as the design says. Any other window still compares with the same number of days before it.
- **Config versions:** `/dimensions` lists the versions that scored the transactions, so a page can say "scored with v3".
- **Pool drivers:** each reconciliation line names its driver signals, so Costs can say what a pool is shared by.

Trade-off: these are small read-only additions to existing endpoints, not new ones, so the API surface in SPEC §13 is unchanged.

**Frontend scaffold.** React 19, TypeScript, Vite 8, Tailwind 4, TanStack Query and ECharts, on Node 24 (`frontend/.nvmrc`).
- **Pinned versions:** TypeScript stays on 5.9 and ESLint on 9. typescript-eslint and openapi-typescript don't support TypeScript 7 yet, and jsx-a11y doesn't support ESLint 10.
- **Styles:** the main stylesheet starts with the Coral theme's Hallmark stamp, then `design/coral.css` and `design/app.css`, copied verbatim. The only change is two texture tokens dropped, because they point at images the export doesn't include. Tailwind's utilities are mapped onto the same tokens with `@theme inline reference`. Its default theme and preflight are left out, so no utility can reach a colour, space or font that isn't a token. `app.css` is the component layer, and utilities only fill layout gaps.
- **Checks:** `scripts/check-tokens.mjs` fails the lint on a literal colour or font in components, pages or lib, and on an em dash, en dash or middle dot in copy.
- **Types:** they are generated from the API's own OpenAPI document. `make openapi` exports `frontend/openapi.json`, a backend test fails when it is stale, and the frontend lint fails when the generated types don't match it.
- **Guard test:** it now scans `frontend/src` as well, test files excepted.
- **Fonts:** General Sans is loaded from Fontshare's CDN rather than self-hosted, because its licence doesn't clearly allow redistributing the font files in a public repo. Geist Mono (OFL) is bundled from `@fontsource`. Without the network, General Sans falls back to the system sans.
- **Formatting:** `lib/format.ts` takes the currency and locale from config and picks one compact unit per table from its largest figure, using the locale's own suffix (L or Cr for en-IN; K, M or B for en-US). So a column never mixes ₹54K with ₹1.12L. Negatives use the minus sign.

Trade-off: two copies of the design CSS live in the repo, but they are verbatim, so a design change is a file copy.

**Shell and global filters.** A top bar holds the wordmark, the tabs and the industry and period selects. Industry, period and time bucket live in the URL, and the shell writes its defaults back into it, so the address bar always reproduces the screen.
- **Defaults:** the first published industry, and the latest month that has bills. The design's story is told on settled numbers, so a month still waiting for its bills isn't the default. Changing industry drops every page filter, because journeys, teams and months belong to one industry.
- **Data states:** every region goes through one `Region` wrapper with the four states from the States design (loading skeleton, error with Try again, empty, full).
- **Tabs:** only the built pages are shown (Overview, Compare, Transactions, Costs). Flows, Config and Review join with their phases, and the Live toggle with Phase 5.

Trade-off: rendering waits for `/configs`, `/dimensions` and `/reconciliation` before any page draws, which costs one round trip but means no page ever renders without its currency, locale or period.

**Overview.** The period's statement (value created, less infra, labour and penalties, down to net return), ROI leading the stat row, how transactions ended, and the trend.
- **Titles from the data:** the trend names the bucket that sits far below the rest ("Net return fell to ₹9.6K on 22 November"), and otherwise gives the average. Net return's change compares with the previous calendar month.
- **Settled stamp:** "Reconciled to invoices" shows only when the period's cost holds no estimated lines.
- **Drill-down:** every count links to Transactions with the same filters, and each point on the trend opens its own day, week or month.
- **Chart:** an ECharts line in the main token colour, with the low point marked in the signal colour. A hidden table carries the same numbers for screen readers.
- **Monthly trend:** it shows every month, because one month inside the period would be a single point.
- **Not yet:** the ranked fixes and the anomaly z-score come with insights in Phase 4. Until then the outcome table takes the fixes' column and the trend runs full width.

Trade-off: the low point is a heuristic (more than 40% below the average) standing in for Phase 4's anomaly detection, which will replace it.

**Display labels for handling modes.** The chat and voice modalities, and the two industries that define their own handling modes, now carry `labels` for `ai_only`, `ai_then_human` and `human_only` ("AI only", "AI, then a person", "A person only"). The chatbot labels `whatsapp`. Humanising snake_case gives "Ai only", and the UI may not hardcode the fix, because mode names come from config. Trade-off: this edits seeded version files instead of publishing new versions. That is acceptable only because none of these versions has shipped. An existing database keeps its old text until it is reseeded (`docker compose down -v`).

**Transactions and the receipt.** The table has an ROI column and filters for journey, channel, owner team and outcome. Their options come from `/dimensions`, and "Needs review" filters on status.
- **URL state:** the filters and the chosen transaction are in the URL. Drill-down filters the bar doesn't show (type, handled by, week, a single day, primary team) are stated under the heading, with a link that clears them.
- **The receipt** reuses the statement object for one transaction:
  - net return and ROI, and why it ended (the matched rule's text and how the transaction closed);
  - each cost line with its category, provenance and owner team;
  - cost to serve, and the value rule in words;
  - waste, missing signals and scalar signals (lists and long text stay out);
  - earlier results from its history, and the config version, hash and lineage.
- **Figures:** one transaction's figures are always exact, never in a compact unit.

Trade-off: paging uses the API's offset cursor, with the cursors seen kept client-side for Previous, so a page number isn't in the URL.

**Compare.**
- **Pivot:** any two of journey, channel, owner team, week, transaction type, handled by and modality. Four metrics: net per transaction, ROI, net total, cost per success.
  - **Requests:** three summary calls, one per pair of dimensions and one for each dimension alone, so the "All" row and column are the API's own ratio of sums, never averages of cells.
  - **Links:** every cell and total links to Transactions with both filters.
  - **Picking dimensions:** choosing the same dimension for rows and columns swaps them.
- **Titles from the cells:** a row that loses on every column is named first, then the worst cell. Cost per success names the dearest cell. On the seeded chatbot, team by week reads "Support L1 and Support L2 lose money on every week".
- **Outcome economics:** compared with errored or no answer, the two the problem statement names. The design's net multiple is shown, and the costliest outcome is bold and named in the title.
- **Handling modes:** they default to the journey that loses the most, where routing matters.

Trade-off: Coral's heat fills are transparent by design (the in-cell diverging bar carries the value), so the design's colour-ramp legend would be invisible. A sentence explains the bars instead.

**Costs.**
- **Reconciliation by pool:** actual, attributed, idle, coverage and status. Idle capacity has its own column and its own figure in the stat row, so it is never spread.
- **Status rules:**
  - A capacity pool with unused capacity is "Idle capacity".
  - A measured pool within 5% of its invoice is "Matched". Invoices carry small gaps (rounding, retries, minimum charges), and the design shows these pools as matched.
  - A measured pool further off is an "Unattributed gap".
  - A period with no bill is "Estimated".
- **Titles:**
  - Reconciliation: what matches and how much is idle, in the table's own unit.
  - Teams: the teams losing money and their share of the cost.
  - Provenance and data quality: the share from bills and the share fully costed.
- **Team names** link to Transactions filtered by owner team, the same rule `/roi/teams` costs by. The value-split rule is stated under the table.
- **Upload bills** is the page's one primary button. It takes a CSV or JSON of bills, posts them to `/actuals`, and lists every problem the API reports.
- **Run true-up** calls `POST /reconciliation/true-up` (see below). "Undo true-up" calls it with `on=false`.

**The web app in Docker Compose.** A `web` service builds the app with Node 24 and serves it from nginx on http://localhost:8080. nginx proxies `/api` to the API, the same path the Vite dev server proxies, and falls back to `index.html` for client-side routes. It waits for the API's health check, so the first screen never meets an API that is still seeding. Trade-off: two images instead of the API serving the built files, but the API stays a pure API and nginx caches hashed assets for a year.

## Before Phase 4: fixes from review

**Published versions never change.** `seed_from_dir` compares each config file with the text stored for its version. If a stored version's file has changed, the seed fails and names every changed file, because any edit must be a new version. The handling-mode labels added in Phase 3 were the one exception, made before anything shipped. Trade-off: a typo fix in a published file also needs a new version, which is the point of an append-only history.

**True-up endpoint (an addition to SPEC §13).** `POST /reconciliation/true-up?industry=&period=&on=` re-runs a period's allocation against the bills already stored, with allocations scaled to match each bill (`on=true`) or with idle capacity shown (`on=false`). It records no bill, and it answers 409 when the period has none. It replaces Phase 3's approach of posting the same bills again, which duplicated actuals rows. Trade-off: one endpoint beyond SPEC §13, approved, in exchange for an actuals table that only ever holds real bills.

**Open transactions have no outcome yet.**
- **The bug:** an open transaction was priced like a closed one. On the seeded data, 146 in-progress insurance claims took the fallback's −₹2,500 penalty and counted as "no answer", and so did 59 shipments.
- **Engine:** while a transaction is open, it carries its cost so far and nothing else, so no value, penalty, value rule or waste. `Totals` counts open transactions separately, and never as successes or failures. Outcome economics leaves them out. Grouping by outcome puts them under "open".
- **SQL path:** it does the same, and the SQL-vs-engine test compares the open and success counts.
- **Filters:** an outcome filter excludes open transactions, so an outcome's count still drills down exactly. `status=open` finds them.
- **UI:**
  - The outcome table has a "Still open" row with its cost so far.
  - The Transactions select offers "Still open".
  - The receipt shows "Still open" and "None until it closes".
- **Kept:** the provisional classification stays on the row, so the receipt can say what it would be if it closed now.

Trade-off: an open transaction's ROI is −100% (cost with no value yet). It is shown, but it never enters an outcome's figures.

**Unbilled months are estimated from the latest reconciled rate.** A pool's estimate for a month without a bill now uses the pool's rate from its latest reconciled earlier month (provenance stays `estimated`). The config's `estimate_monthly` is used only for a pool that has never been billed.
- **Why:** before, December was estimated from config guesses far from the bills (hospital labour ₹6 against ₹18 billed, voice ₹7 against ₹22), so December's ROI looked wildly better than November's.
- **When it applies:**
  - The seed carries each month's reconciled rates into the next month.
  - A bill posted through the API re-estimates every later month that has no bill.
  - A later month's rate never prices an earlier one.

Trade-off: an estimate inherits last month's capacity use, so a month that is busier or quieter than the last one is mis-estimated until its bill arrives. That is still far closer than a config guess, and the receipt marks every such line as estimated.

**The demo clock.** `DEMO_END_DATE` now defaults to 2026-12-15, before the recording date, so December reads as a month to date.
- **Idle sweeper:** it leaves seeded transactions alone, because the seed already judged their idleness against the demo end. Results no longer depend on when someone runs the demo. A seeded transaction that receives a new event is judged by the wall clock from then on.
- **Month to date:** `/dimensions` reports the last day with data, so the shell labels that month "December to date" and ends its range there. A month to date compares with the same days of the previous month (1 to 15 December against 1 to 15 November).

Trade-off: live mode's new transactions are dated by the wall clock, after the seeded window, so they will sit in a month the seed never reached.

**URL params are validated, and the app has an error page.** Dates in the URL (`from`, `to`, `week`) are checked like industry and period. A malformed one, such as `from=2026-13-45`, is dropped from the URL and ignored, so it never reaches a date formatter. Anything else that escapes a page lands on an error page in the Coral style, with a plain message, a link to the overview and a reload, never a stack trace.

**Empty dimensions read "Not set".** A transaction with no primary team or handling mode shows "Not set" everywhere (receipt, filters, pivot keys, team table), not "None". "None" stays only for figures that have no value, such as ROI at zero cost.

**Partial weeks are marked and not compared.** On the weekly trend, each week records how many of its 7 days fall inside the period. A partial week at the month's edge (the week of 30 November holds one day) is drawn as a hollow point, marked with an asterisk on the axis and "1 of 7 days" in the tooltip. It is left out of the average and the low-point title. Trade-off: the partial week's own figure still shows, unscaled, because scaling it up to seven days would invent data.

**One unit and two decimals per panel.** A panel picks one compact unit from its largest figure, and only from 100,000 up. Every figure in the panel uses that unit with two decimals, so a stat row's "₹1.60L" lines up with the statement's "₹1.54L". Below 100,000, figures read in plain units: a USD statement around $3,700 shows "−$110.23", never "−$0.11K". Titles alone use a short compact form ("₹9.6K", "₹1.12L"). Per-transaction figures stay exact.

**Costs and receipt copy.** The reconciliation's "Allocated" column names pools by the config's cost-driver labels ("capacity, by Support L1 time"), not by signal names; `/reconciliation` returns `driver_labels` for this. An estimated month no longer claims that allocated plus idle equals the bill: it says the month is estimated at each pool's latest billed rate. The receipt shows the transaction type.

**E-commerce v3: a successful add-to-cart costs $1.00.** v3 copies v2 and raises the platform pool's monthly estimate from $5,000 to $5,600. Demo bills for a usage-billed pool are its estimate, spread by compute time. It shares v2's effective date, so it re-prices v2's transactions, and v1 to v2 (the loop penalty rising to $10) stays as published history. At the demo's scale (0.25, what `docker compose up` seeds) a successful add-to-cart averages $1.00, and the story test pins that. Trade-off: at scale 1 the larger sample settles nearer $1.08. I tuned to what the dashboard shows, because the recording and every reviewer use 0.25. Tests that used e-commerce as a playground now build their drafts from v3 as v4.

## Phase 4: ML, insights, agnosticism

**Embedding loop detection.** `loops/embedding.py` gives the `embedding` method cosine similarity of all-MiniLM-L6-v2 sentence embeddings, so paraphrased repeats count as a loop, which difflib's character matching misses.
- **Cache:** vectors are cached by a SHA-256 of the normalised text. Before scoring, the pipeline hands the similarity every text it will compare, so a whole batch is encoded at once. The demo's 117k events hold about 10,500 distinct turns, and encoding them takes seconds.
- **Who uses it:** the engine's default stays difflib, so scoring is deterministic and the tests need no model. The API and the seed load MiniLM once per process. `EMBEDDINGS=off`, a missing `ml` extra or a failed download falls back to difflib.
- **Docker:** the image installs PyTorch from its CPU-only index and bakes the model in at build time, so the first start downloads nothing.
- **Effect on the demo:** on the seeded data, embeddings and difflib agree to within a few transactions per industry (chatbot loops 4,744 against 4,778), so the planted stories hold.

Trade-off: the image grows by the CPU build of PyTorch (several hundred MB) for a feature difflib approximates, but the approximation fails on real paraphrases.

**The wrong classifier and its evaluation.**
- **Classifier:** `ml/text.py` is TF-IDF (words and word pairs, digits masked) plus logistic regression, one model per industry, deciding success against wrong from the reply named in `signals.ml_text`. An industry without a model abstains, so its rules stand as written.
- **Training:** `scripts/train.py` trains on labelled replies from the demo generator, leaving out a stable quarter of the templates, and saves `models/<industry>.joblib` (committed: small, and Docker needs no training step).
- **Evaluation:** `scripts/evaluate.py` runs the whole chain (rules, loop detection and the classifier) on held-out transactions and compares each with its true outcome. Truth comes from a new optional `outcome` on each simulation recipe. Accuracy, macro F1, per-class precision, recall and F1, and the confusion matrix go to `models/metrics.json`, which `GET /ml/metrics` serves with live counts of who decided outcomes.
- **Chatbot result:** on 9,359 held-out transactions, 94.2% accuracy, 0.90 macro F1, and 0.89 recall on wrong answers it has never seen the template of.
- **Other industries:** e-commerce, hospital and voice have about 27 wrong replies each and only reply-level truth, so their wrong recall is 0. Fixing that means new versions of those configs.

**Chatbot v4.** Loops stay costlier than wrong outcomes, as in the problem statement ($10 against $5): wrong and misrouted fall from −250 and −180 to −45, loops stay −90 (−130 on voice). The classifier now catches wrong answers that used to count as successes, so values were re-set:
- a bot answer is worth 40 to 113 by type, and a person's resolution is priced separately (42 to 90, `resolved_by_agent`);
- Support L1 payroll rises to ₹3.40L;
- 24 wrong-answer replies replace 10.

At the demo's scale November reads: ROI 103% (design 106%), Support L1 −29% (−30%), L2 −15% (−15%), AI platform +400% (+379%), Platform +471% (+429%). Refunds lose money overall, and AI then a person beats AI alone. The story tests now score with the trained classifier, as the dashboard does.

**Re-scoring fallback transactions:** `roi rescore INDUSTRY --only-fallback` re-scores every transaction the fallback decided, now that a classifier can read them. A fresh seed scores with the classifier from the start.

Trade-off: the classifier reads the reply alone, so an on-topic but wrong reply (a delivery date that is simply false) is beyond it. The low-confidence ones go to review, which is the point of the queue.

**Review.**
- **The queue:** `GET /review` lists transactions that need a person (below the review threshold, or left to the fallback), least confident first. Each item shows what the customer last said and what came back, read through the config's field names (`loop_detection.source` and `ml_text`).
- **Labelling:** `POST /review/{id}` stores the label with the text the person read, and re-scores the transaction with their outcome (method `human`, history kept). Late outcomes share the same path. `scripts/train.py --with-reviews` adds review labels to the training set.
- **The Review page:**
  - who decided outcomes: hold-out accuracy and macro F1, plus live shares by rule, classifier, person and fallback;
  - per-class metrics, titled with the outcome hardest to catch;
  - the confusion matrix, shaded by share of row, with the costliest mistake outlined (a failure scored as a success, because it hides a penalty and flatters ROI);
  - the queue, with Confirm and Mark buttons.
- **The tab** shows how many transactions wait.

Trade-off: the queue offers only the lean and success-or-wrong as one-click labels, the common case. Any other outcome goes through the late-outcome endpoint.

**Insights.** `GET /insights` returns the config's fixes with their savings, and the days that broke the pattern.
- **Scenarios (`insights.scenarios`, Q4's shape):** a segment, a trigger picking the transactions a fix would change, and an assumption (`economics_of: {handling_mode: ai_then_human}`).
  - **Saving:** re-scoring under that assumption. Each triggered transaction takes the observed average net return of transactions that already match it: in the segment, or in `compare_with` when the alternative lies outside it (voice compared with chat). A fix never reports a negative saving.
  - **Chatbot v5** adds two scenarios with pricing unchanged. On the seeded November, handing refunds to a person after two repeats saves ₹1.23L a month (design ₹1.12L), and moving voice order-tracking to chat saves ₹15K.
- **Anomalies:** a rolling z-score against the trailing 14 days (configurable) on daily net return, loop rate and cost per transaction, flagged at |z| ≥ 3 in the bad direction. A perfectly flat window flags any change, with z capped at ±99. Each flagged day names the outcome whose share rose most against its trailing average.
- **Overview:** "Fix these first" lists the fixes by saving, then flagged days, each linking to its transactions. The daily trend marks the API's anomaly, with its cause, replacing Phase 3's low-point heuristic. Weekly and monthly views keep the heuristic, because anomalies are found on days.

Trade-off: the saving assumes the triggered transactions would perform like the ones already handled the other way, which ignores selection (escalated chats may be easier or harder ones). It is an estimate to rank fixes by, and the copy says "re-scored", not "guaranteed".

**The Config page.**
- **Versions panel:** what the live version defines (each count opens its list), and the version history with change notes. Any older published version can be rolled back to, after a confirming second click; the rollback publishes it again as a new version and re-scores.
- **Diff panel:** the live version against the newest draft, or against the previous version, with a Diff / Full file switch.
- **The slider (the plan's fast path):**
  - `GET /configs/{industry}/value-rules` returns the live rules with how many closed transactions each priced in the period. This is the one addition to SPEC §13 for the slider.
  - In the browser, moving one constant from v to v′ moves net return by count × (v′ − v), and penalties by the same where they stay penalties.
  - "Check" saves the next version as a draft (the live YAML with that one value and the version number changed) and runs the full preview, then shows whether the full re-score agrees. Only then does "Publish" publish it with re-scoring.
- **New industry from YAML:** paste or upload, validate into a draft (every problem listed), then publish. The industry joins the top-bar select without a restart.

Trade-off: the browser edits one value in YAML text, so it only works for a rule written on one line with an `id`, as every shipped config writes them. Anything else asks the person to edit the YAML. Each check also leaves a draft in the append-only history.

**The agnosticism proofs.**
1. **YAML only:** `professional_services` (a legal and accounting practice) was added as `configs/professional_services/v1.yaml` and nothing else.
   - **What it defines:** transaction types, two custom outcomes (`rework` as wrong, `revision_loop` as looped), sequence loops on a `step` field, partner time per minute, an associate payroll by capacity, values and penalties, and a simulation block, so it is seeded and billed like the others.
   - **Its test** checks that the folder holds one YAML file, that no source file names it, and that it seeds, scores and bills through the API's own seed.
2. **A made-up industry through the API:** a test writes a beekeeping config to a temp folder, creates it through `POST /configs`, publishes it, uploads a CSV of events, then reads the summary, a receipt with its custom outcome, the team split and a drill-down. No restart, no code.
3. **Guard test:** it scans engine, API, CLI, SDK and frontend source, and every industry folder name joins the banned words, `professional_services` included.

Trade-off: the new industry's numbers are as invented as the others'. The proof is that nothing outside `configs/` had to change, not that the values are right for a real practice.

**Receipts explain themselves, and the statement names its drivers.**
- **Why it ended:** the receipt's rule carries its place in the ordered list and the evidence behind it, each condition with the value this transaction actually had (`dsl.explain`). So "Why it ended" reads "loop_score 0.91 ≥ 0.85, rule 2 of 6 (repeated_question)".
- **Cost lines:** each line gives its units and rate, such as "Support L1 time, 4.3 min × ₹13.48", or for tiny rates "136,949 tokens at $0.15 per million". The unit is read from a unit word in the signal's name (minutes, ms, tokens…), which is a generic convention, not a domain word.
- **The statement:** on Overview, Infra and Labour name their top three cost drivers by amount, using the config's labels, from `GET /roi/drivers`.

Trade-off: a signal whose name carries no unit word reads as its own name, because the config has no unit field. Adding one would be a schema change for a label.

**Docker with the ML extra.** The API image now carries CPU-only PyTorch, scikit-learn and the baked MiniLM model: 4.28 GB, and a first build of about 20 minutes on a slow link (the 212 MB PyTorch wheel alone took 16). `UV_HTTP_TIMEOUT=120` makes uv retry a stalled download instead of hanging, which a first build here did for 38 minutes. A fresh `docker compose up` now serves the dashboard in about 170 seconds, against about 95 before, because the seed scores every transaction with the embeddings and the classifier. Trade-off: a much heavier image for the ML the SPEC asks for. An `EMBEDDINGS=off` image without the `ml` extra would be about a fifth of the size, if that matters more than paraphrase-aware loop detection.

**CI workflow fix.** The push of 17 December failed before any job ran: `ci.yml` did not parse. In Phase 3, adding the frontend job by inserting text before `  postgres:` also matched the Postgres service line inside the postgres job, so a second frontend block landed under `services:`. The file is rewritten and checked with `actionlint`, and `tests/test_ci_workflow.py` now parses it and checks every job, so `make test` catches a broken workflow before a push. Trade-off: the test pins the job list, so adding a job means updating it, which is deliberate.

**The classifier scores a batch at once.** Scoring now runs in two passes: build every transaction, hand the classifier all their texts through an optional `prepare` hook, then classify. `TextClassifier.prepare` makes one `predict_proba` call per industry and keeps each answer by text. Before this, the seed called sklearn 48,000 times one text at a time, and its input checks cost about 1.4 ms a call: 70 of the seed's 129 seconds. The seed now takes 27 seconds on SQLite, the test suite 64 seconds instead of 168, and the engine benchmark doubles to about 10,000 transactions a second. Trade-off: the classifier is given texts that a rule may then settle without it, so a few predictions are wasted. The answers are kept by text for the life of the process, which suits the template-heavy demo; a real deployment would bound that cache.

**Embeddings on ONNX Runtime, and a two-stage image.** MiniLM now runs through fastembed on ONNX Runtime instead of sentence-transformers on PyTorch: the same model exported to ONNX, with the same mean pooling and normalisation. `scripts/check_embedding_parity.py` encodes 1,000 demo texts both ways: the lowest cosine between the two vectors of a text is 1.000000 (to 9 places), and over 5,000 pairs the loop similarity differs by at most 3×10⁻⁷. The report is committed in `models/embedding_parity.json`, and a test holds it above 0.99. PyTorch moves to an opt-in `parity` dependency group used only by that script. The Dockerfile builds in two stages: uv and the resolve stay in the builder, and the runtime stage gets the virtualenv, the code and the baked model (with `COPY --chown`, so the model is not copied twice). The image goes from 4.28 GB to 1.06 GB, the model loads offline in under 2 seconds, and a fresh `docker compose up` on empty volumes serves the dashboard in 106 seconds, against 170 before. Trade-off: fastembed pins its own model export, so a model it does not list would need converting to ONNX first. The 2-minute start has little margin, because the seed on Postgres takes about 95 seconds against 27 on SQLite.

**Periods compared like for like.** Overview compared November with October as booked, so a new version's prices showed up as a change in the business. On the seeded chatbot, October was booked at v2 and November at v5: as booked, November's net return is up 473%, but at v5 prices it is down 2%. `GET /roi/summary` now finds the version that priced the current window (the latest among its results) and, when the previous window was booked under any other, re-scores that window under it without saving. It uses the stored allocation rates and human labels, as the impact preview does. `previous` is the like-for-like figure, and `previous_as_booked` and `previous_basis` (version, repriced, versions as booked) sit beside it, for the total and for every grouped row, owner team split included. Overview says "compared with October at v5 prices", and the net return line reads "Down 2.0% on October at v5 prices; up 473.0% as booked". Re-scored windows are cached until any result in them changes. The models load in a background thread at startup, so the first re-price takes about a second, not five. Trade-off: the previous window's transactions are picked by the filters as booked and then re-priced, so a filter on outcome keeps October's own outcomes even if v5's rules would classify some differently. The same transactions are compared at today's prices.

**The penalty slider runs by size.** The slider on Config used the signed value, so a penalty's largest amount (−₹225) sat on the left and its smallest on the right, the reverse of the design. It now runs on the amount's size and puts the sign back on every value, so the smallest penalty is on the left. `aria-valuetext` reads the signed amount, so a screen reader hears "−₹120.00", not "120". Trade-off: none worth naming; a positive value rule slides the same way as before.

**Conditions in plain language, from one renderer.** Fixes, receipts and result reasons showed conditions as the DSL wrote them: "transactions where journey = refunds meet step_repeats >= 2". `roi_engine/phrasing.py` is now the one renderer for every place a person reads a condition. The API sends words, and the frontend's own symbol formatter is gone. It has four forms: a plural predicate ("repeat a step twice or more"), a modifier after a noun ("in the Refunds journey"), a bare criterion for one result's reason ("similarity between turns of at least 0.85"), and evidence with the value a transaction had ("similarity between turns 0.91, at least 0.85 needed"). Values read through the config's `labels`, and signals through a new `signal_labels` map. Each entry is a noun, optionally with a verb for counts and yes/no facts and a unit, and a plain string is shorthand for the noun. The engine labels its own derived signals (`step_repeats` is "repeat a step"), and the dimensions it defines have fixed phrasings, so no industry word enters the code. The DSL form stays on the receipt as `condition`, for anyone checking the config. Overview's fix now reads "A quarter of the 7,076 transactions in the Refunds journey repeat a step twice or more; the 7,076 together lost ₹1.84L in November", with the share in words when it is within 0.75 points of a simple fraction. Trade-off: an unlabelled signal reads by its name ("have item mismatch"), so the wording is only as good as the config's labels. Published versions cannot change, so the labels for the demo configs arrive with their next versions.

## Part A: the ML rebuild

**The classification cascade.** Classification now runs as a cascade: rules, then a calibrated classifier, then the LLM judge for the uncertain band, then a person. A prediction says whether its score cleared the classifier's two thresholds (`decided`):
- Clear of both: the classifier decides, final.
- In the band between them: the judge is asked. If it agrees with the classifier's leaning it decides (method `judge`). If it disagrees, or there is no judge (no API key, or over its spend cap), the result needs review and the best guess stands as provisional.

The judge's tokens become a measured infra cost line, `judge`, priced from the config and converted through `fx`. A judge priced in a currency the config cannot convert fails validation. Every result records the model version and hash that scored it, as it records the config's, in two new columns (with a migration). The config now names everything the classifier reads: `features.request`, and `features.behaviour`, which maps the engine's four behaviour kinds (rephrased, escalated, negative, recontacted) to the industry's own signals. It also names the corpus size and label noise, the review cost and minimum precision used to set the thresholds, and the judge's model, prices, owner team and policies by journey. Trade-off: a classifier without thresholds still works through `review_threshold`, so there are two paths through the code, kept so that a hand-set threshold remains possible.

**A training corpus from the config's templates.** `roi_engine/ml/corpus.py` builds a labelled, class-balanced corpus for each text industry, separate from the demo data: 3,000 examples, half success and half wrong (`classification.ml.corpus`).
- **Success:** a request from a type's question pool with a reply from its success pool.
- **Wrong:** half are off-topic replies from the wrong recipe, and half are replies written for another transaction type: on-topic for the business, wrong for this question.
- **Noise:** requests are retyped, replies paraphrased, and 4% of labels flipped.
- **Behaviour after the reply** is drawn from the labelled recipe's own distributions for the signals the config names, so it correlates with the label (a wrong reply is rephrased 40% of the time, a good one 8%) without determining it.
- **Splits by template:** within each pool, templates are ranked by a stable hash and cut 60/20/20 into train, calibration and test. Every pool of five or more templates reaches every split, and an example draws its request and its reply from its own split only, so no template appears in two splits.

Trade-off: the corpus is only as varied as the templates. The new config versions add templates for this reason, and the intervals are honest about how few the test split still has (7 to 19 reply templates per industry).

**One shared classifier, chosen by grouped cross-validation.** The features are named in config: MiniLM embeddings of the request and of the reply, their cosine similarity, four behaviour columns, and the industry one-hot, so a small industry borrows strength from the others. Four families were compared by 5-fold cross-validation, grouped by reply template, on the training split only, by PR-AUC with wrong as the positive class:

| Family | PR-AUC |
|---|---|
| Rules on behaviour flags | 0.763 |
| TF-IDF with logistic regression | 0.808 |
| The shared L2 logistic regression | 0.897 (C between 0.003 and 0.01, inside its grid) |
| Gradient boosting | 0.915 |

Gradient boosting won, with 15 leaves, 50 samples a leaf and L2 of 1.0, so it is the model, as the rule says. Trade-off: the logistic regression is easier to explain and only 0.018 behind; the rule picks the score, and docs/ml.md shows both.

**Calibration and thresholds per industry, from the config's money.** On the calibration split, isotonic and Platt scaling are compared by out-of-fold Brier score, and the better one is used. The two thresholds then minimise expected cost on out-of-fold calibrated scores:
- Calling a good reply wrong costs the swing between the success's value and the wrong penalty.
- Missing a wrong reply costs that swing plus the penalty, the harm left unseen.
- The band between the thresholds costs `review_cost`.
- Precision on automatic wrong calls must be at least `min_precision` (0.8).

**Behaviour never decides alone:** a text-only twin of the model must lean the same way for an automatic call, or the transaction goes to the band. On the test split that guard held back 29 automatic calls. Trade-off: the review cost is a single figure per industry, standing in for the judge, which settles most of the band for a fraction of it.

**The demo generator draws each transaction from its own random stream.** Adding behaviour signals to the labelled recipes shifted the generator's single random stream, so every later transaction changed. On ecommerce, that moved November's volume by 2% and an add-to-cart's cost to $1.06. Each transaction now draws from a stream seeded by its id, and only day-level choices (volume, type, recipe, channel, time) share the main stream, so adding a signal to one recipe changes only that recipe's transactions. The regenerated data moved ecommerce's November volume, so ecommerce v4 re-sets the platform estimate ($5,600 to $5,130) to keep a successful add-to-cart at $1.00. All seven story tests pass. They now score with real embeddings when the model can load, as the seed does. Trade-off: the demo data changed once for every industry; from now on, it changes only where a recipe does.

**The judge found a flaw in the labels, and the generator now pairs a question with its own answer.** The first evaluation of the judge, on the held-out split, gave an F1 of 0.68 on wrong replies and agreed with the classifier in only about a third of the band. Reading the disagreements showed the judge was right: it called 263 of 286 test "successes" wrong. The generator had paired a random question with a random answer of the same type, and filled each with its own random values. So "where is #a2391" was answered about #A3105, and "change my email" got "a login code was sent". The demo data had the same flaw.
- **Shared values:** one transaction (or corpus example) keeps one value per placeholder, so the reply names the order that was asked about.
- **Aligned pools:** question and answer pools of the same length are index-aligned. chatbot v7, ecommerce v5 and hospital_admin v3 re-order or rewrite the answers that did not fit their question.
- **Pairing:** a success's reply answers its own first question, and the pair shares one split. The corpus adds a third kind of wrong reply: the same type's answer to a different question.

Ranked by grouped cross-validation, TF-IDF fell from 0.81 to 0.39 PR-AUC, because that kind of wrong reply has the same words as a right one. Gradient boosting on the request and reply embeddings held at 0.86. The 2,308 answers about the flawed pairs were discarded, not committed. Trade-off: alignment by equal length is a convention of the template pools, so a pool pair of equal length that is not aligned would mislabel; the config versions say so in their notes.

**The LLM judge.** The judge (`roi_api/services/judge.py`) reads the request, the reply and the journey's policy from config, and asks OpenRouter (`classification.ml.judge.model`, here `anthropic/claude-haiku-5.5` at $0.10 and $0.50 per million tokens) at temperature 0. A strict JSON schema makes it answer `{label, confidence, reason}`. Answers are cached by a hash of model, policy, request and reply. The committed cache (`models/judge_cache.jsonl`) holds the answers for the held-out evaluation and for the seed's uncertain band, so the image builds and seeds with no key. With no key the judge answers only from the cache, and anything else in the band goes to review. A daily cap (`JUDGE_DAILY_CAP_USD`, default $1) stops calls once reached, and a failed or malformed answer goes to review. The pipeline hands the judge the whole band of a batch first, which it asks on eight threads. Every judged transaction carries the judge's tokens as its own cost line, at the price of the call that answered it, cached or not, because that is what judging it costs. Trade-off: the cache is keyed on exact text, so the live simulator's new paraphrases need a key, as intended.

**One kind of wrong reply dropped from the corpus.** The corpus briefly used a third kind of wrong reply: the same type's answer to a different question. Answers within a type are often interchangeable ("order #X arrives on Friday" fits most status questions), so that label was often wrong itself. Ecommerce, which has one text type, showed it: its calibration missed on held-out templates (predicting 0.03 against 21% observed wrong) and its wrong recall fell to 0.51. Wrong replies are now off-topic, or written for another type, half and half; successes stay paired with their own question's answer. Trade-off: the corpus no longer tests the hardest case, an on-topic answer to the wrong question. Labelling that needs a person or the judge, not a template rule.

**Chatbot v8: the retune after the ML rebuild.** On the regenerated data, chance put twice the usual wrong answers on 21 November (33 against about 16), a deeper dip in net return than the planted bad deploy on 22 November, so Overview headlined the wrong day. v8 raises that day's error weight from 14 to 30. The 22 November spike is then the month's clearest anomaly (z-score 4.4, errored at 37% of the day), and 21 November comes second. A spike weight changes only its own day, because a recipe choice draws one random number whatever the weights. Pricing is unchanged, and all seven story tests pass. On a seed at 0.25 scale, November reads ₹1.58L net return at 95% ROI, down 14.7% on October at v8 prices.

**Scoring the classifier's inputs faster.** The new features embed every request and reply, and the seed went from 27 to 150 seconds on SQLite. Three changes bring it to 110:
- Only transactions whose rule hands them to the classifier are prepared: a loop or an error is settled by its rule first.
- Requests and replies are embedded in normalised form, the form loop detection already embeds turns in, so a request's vector comes from the loop cache. MiniLM is uncased, so little changes but the cache key; the model was retrained this way.
- Calibration runs once per industry, not once per transaction.

The rest is MiniLM itself, about 460 texts a second on one process, over tens of thousands of paraphrased replies that are almost all unique. Trade-off: a fresh `docker compose up`, which seeds into Postgres at start, is now well over two minutes. The deploy work in Part B builds the scored database at image build time, which removes the seed from the start.

## Part B: honest ML, a free-tier judge, deploy

**A seed fingerprint, so the demo data can't go stale.** The audit found localhost:8080 showing "Scored with chatbot config v5" while v8 was live: the Postgres volume outlived the image, and `roi seed --if-empty` skipped because events existed. A seed now stores a fingerprint in a new `meta` table: hashes of the config files, `models/wrong_model.joblib` and `models/judge_cache.jsonl`, plus SEED_SCALE, DEMO_END_DATE, the window's length and `SEED_CODE_VERSION`. `roi seed --if-stale`, which docker-compose now runs, compares it with the files on disk and wipes and re-seeds on any difference. `/health` returns the stored fingerprint and the model version from one row, without loading a model. A partial seed (`--industry`) stores none, as it is not the demo the fingerprint describes. Trade-off: a rebuild wipes everything, including configs published from the UI and review labels, because the database is demo data; a real deployment would migrate rather than re-seed, and would never run `--if-stale`.

**A shared LLM client and a free-tier status check.** `roi_api/services/llm.py` is a small OpenAI-compatible client on the standard library, with its base URL from `LLM_BASE_URL` (OpenRouter by default), so another free provider is a setting. The key goes only in the Authorization header: errors carry the status and the provider's message, and the client's repr says only whether a key is set. It sends no app-naming headers. `make llm-status` (`scripts/llm_status.py`) reads the account's free-model daily requests and whether the balance is negative, lists the free models that support structured outputs with whether each reasons by default, and spends one request on a structured-output probe (`--no-probe` spends none). It is one of only three scripts that call the network, and its make target is one of only three that load `.env`. Trade-off: `/credits` may refuse an ordinary inference key; the script then reports the balance as unknown, and the 402 check on every call still catches a negative balance.

**The evaluation corpus is frozen before the judge reads it.** The judge's answers are cached by exact text, and every reported figure is measured on the corpus's test split, so the split must never move again. Three changes make sure it can't:
- **One random stream and a fixed count per split** (1,800 train, 600 calibration, 600 test per industry), and per fold within training, so a change to how training examples are drawn never touches the test split.
- **A leak, found by the test for this.** Behaviour signals were drawn with the recipe's whole signal block, which also drew a reply text from the whole pool and threw it away. How many random numbers that used depended on the text, so editing a training template changed the test split's paraphrases. Text signals are now skipped there; the reply is drawn separately, from the example's own split.
- **A fingerprint** (a hash of every test example) per industry in `models/test_split.json`, written by `scripts/freeze_test_split.py`. A test regenerates the split and fails if it moves.

Trade-off: the four text configs are now bound to their test templates. A later version may add training templates freely, but any change to a test template, a fill list or a labelled recipe's behaviour moves the split and needs a new freeze and a new judge evaluation.

**Template folds for cross-validation.** Each training template gets one of 5 folds by a stable hash (an answer takes its question's fold), and a training example draws its request and its reply from one fold. Cross-validation uses these folds. Before, folds were grouped by reply template only, so the same request template could sit on both sides of a fold. Trade-off: with about 6 training templates per pool per fold, fold-to-fold spread stays visible, which is what the standard errors in model choice need.

**About 100 reply templates per text industry.** chatbot v9, ecommerce v6, hospital_admin v4 and voice_agent v3 grow the question, answer and wrong-reply pools (question and answer pools stay index-aligned), so the test split has 22 to 26 reply templates per industry (`models/test_split.json`), against 7 to 19 before. The new wrong replies add "generic pointers" (a reply that sends the person elsewhere without answering), about a third of each wrong pool. New questions were checked with MiniLM to stay below the loop detector's 0.85 within their pool. A few older pairs sit at or just above it (two chatbot order questions, two chatbot refund questions, two voice bill questions) and were left alone, because rewording them would change the demo's stories. Trade-off: more templates move the demo data, so the seed fingerprint changes and every database re-seeds; pricing is unchanged and the seven story tests pass.

**Expected wrong share, a business assumption in config.** `classification.ml.expected_wrong_share` states how often a reply the classifier reads is wrong in normal traffic. The classifier trains on a balanced corpus, so its probabilities need this prior to mean anything in traffic (Step 4 applies it). For the demo industries it is measured, not guessed: `scripts/wrong_share.py` generates 90 days at scale 1, runs the rules and loop detection, and counts the replies the rules hand to the classifier whose recipe was written to be wrong (`models/wrong_share.json`). Trade-off: in production this is a judgement or an audited sample; the monitoring in Step 4 estimates it from scored traffic and warns when the two drift apart.

**The judge's models are a list, and free.** `classification.ml.judge.models` is an ordered list sent as OpenRouter fallbacks (an older config's single `model` is read as a one-item list), with `batch_size` and prices of 0. The four new versions name the two free models the Step 0 check found usable, then `openrouter/free` last, so a failure on both named models still gets an answer from the same request. A paid deployment would change only these lines. Trade-off: `openrouter/free` picks a model at random, so its answers are less reproducible; the cache records which model answered each item.

**The judge never calls a model from the API or the seed.** The judge the engine scores with (`CachedJudge`) answers only from the cache, with or without a key; anything in the band it has no answer for goes to review. Calls happen only in `scripts/judge_day.py` (with `llm_status.py` and, later, `summarise_week.py`), and only their make targets load `.env`. Trade-off: a new paraphrase in live traffic waits in review until the next morning's run judges it, instead of being judged at once; on the free tier that is the only way the budget can be planned.

**Batches, one journey each, on free models.** A request carries up to `batch_size` (10) items from one journey, so one policy, shuffled with a fixed seed and given short ids. It sends the config's `models` as OpenRouter fallbacks, `provider.require_parameters`, temperature 0, a strict JSON schema (`{"verdicts": [{"id", "label", "confidence", "reason"}]}`) and reasoning at low effort, with 8,192 output tokens so reasoning can't cut the JSON short. Low effort rather than off: the free tier limits requests, not tokens, and the band holds the hard cases. Every id must come back exactly once with a valid label; a malformed or cut-off batch is asked once more, and then its items wait. A model that is not free (an id ending in `:free`, or `openrouter/free`) is refused before anything is sent. Each cached answer records the model that gave it, its share of the batch's tokens (reasoning included) and the date. Trade-off: one bad item spoils a batch of ten, which costs a request; asking items singly would cost ten.

**The budget is read, not assumed.** OpenRouter does not document whether a fallback attempt or a failed request counts against the free daily limit, nor how a daily 429 differs from a per-minute one. So before every request (a retry included) the asker reads `free_model_daily_requests` from `GET /key`, which counts requests as OpenRouter does, and stops at `JUDGE_DAILY_REQUESTS` (default 45) used or 3 left. After a 429 it reads the count again: none left ends the run, otherwise it waits for Retry-After. A 402 ends the run. Requests start at least 3.5 s apart, one at a time. Trade-off: one extra GET per request, which is not a model request and costs nothing against the limit.

**The cache key is the text, not the model.** The key is a hash of the prompt version, the policy, the request and the reply. An answer is about the text; the row says which model gave it, and the evaluation reports by answering model. The committed `models/judge_cache.jsonl` is sorted and holds one row per key. Trade-off: a change of model keeps old answers; a change of prompt (`PROMPT_VERSION`) does not.

**The first judge-day run, on the evaluation sample.** One morning's allowance (44 requests, plus two one-batch probes) judged 460 of the sample's 480 items (`models/judge_cache.jsonl`); every request answered on its first try, and no batch was cut off. Against the true labels, the judge alone scores (`models/judge_metrics.json`, 95% cluster-bootstrap intervals over reply templates): chatbot 0.983 (0.946 to 1.000), ecommerce 0.992 (0.973 to 1.000), hospital_admin 0.908 (0.767 to 0.992) and voice_agent 0.890 (0.789 to 0.974, 100 of 120 judged so far). Low-effort reasoning runs at 159 to 217 tokens per item.
- **The free router answered a large share.** When both named models failed upstream, OpenRouter fell back to `openrouter/free` inside the same request, and the router picked `liquid/lfm-3-1.7b:free` every time: 180 of the 460 answers, against 180 from Nemotron and 100 from GLM. The report gives accuracy by answering model, so this is visible rather than averaged away.
- **OpenRouter's request count is not a full record.** It never registered the two probes (five requests sent, at least one answered), yet it matched the main run's 44 exactly. The asker counts its own requests too and uses the more cautious figure.
- **The classifier's side of the cascade is provisional.** The model in `models/` predates the new templates, so its training split may hold templates that are now in the test split; Step 4 retrains it. Its hospital_admin precision on automatic wrong calls at a 1.2% prior (0.36) shows the prior-shift problem Step 4 is for.
Trade-off: keeping the fallback means no request is wasted when both named models are busy, at the price of answers from a much smaller model; dropping those answers and asking again would cost 18 requests.

## Part B, step 2b: the request, the labels and the judge's models

**One function for "the request".** Review paired each reply with the customer's *last* message, read from the loop detection's field, while the classifier and the judge read the *first* message of `features.request`, which is the one the reply answers. In a two-message transaction a person would see the reply next to the other question, mark it wrong, and that label would re-score ROI and join training. `roi_engine.classify.exchange_of` now gives the request (through the same `request_of_signal` the classifier uses), the reply and the person's other messages; Review shows the request, then "Then said:" with the rest. The receipt (Step 8) and the judge's band file (Step 5) use it too. Trade-off: `ReviewItem.said` became `request` plus `context`, an API change the frontend moved with.

**The judge's disagreements were mostly our labels.** Of the 25 sample items where the judge's verdict differed from the true label, the judge was right about 16 and the label was at fault:
- **The answer ignored a specific of the question:** a booking "with Doctor X tomorrow" answered with a random doctor-less day (7 items), a "morning slot" answered at 16:30, and bill delivery "by email only" confirmed without the reference, time or next step that the voice `service` policy requires (5 items).
- **A reply written for another type named the same order:** "When will #A3105 be delivered" against "your cancelled order #A3105 is refunded" (2 items) reads as an answer, because the corpus filled both with one value. Such replies now get their own values.
- **A question that was really the other type:** "please cancel and rebook my visit", labelled wrong against a booking answer (1 item).

The other 9 were the judge's mistakes, all 9 by the 1.7B model the free router picked (a hallucinated Saturday delivery, a meter-balance question "answered" by a disconnection notice).

Fix: chatbot v10, ecommerce v7, hospital_admin v5 and voice_agent v4 audit every aligned pair (308) against one rule, that an answer honours every specific in its question: a relative day, a named doctor or person, a channel, cancel against move, a move to a new day. 44 pairs changed (44 answers, 2 of them with their question too), and 3 ecommerce wrong replies that could pass as status answers were rewritten. New fills: `new_day`, which the generator never lets equal `day` (so "move my Friday slot" is never answered with Friday), and morning, afternoon and evening times. Trade-off: the corpus is still template-made; the judge is now its auditor, and its disagreements are read before its labels are trusted.

**Re-frozen, and each corpus example now has its own random stream.** The audited templates moved the test split, so it is frozen again (`models/test_split.json`), and the judge's sample is redrawn from it. Because a paraphrase uses a text-dependent number of random draws, one edited template used to shift every example after it in its split. Each example now draws from a stream of its own, so from here an edited template changes only the examples that use it, and only those go back to the judge. This re-freeze still changes every example once, so the old 460 answers no longer match any text and the cache starts again; the judge's free allowance re-asks the 480 sample items over two mornings.

**The judge's models are the two named free models, and their answers alone count.** The free router picked a 1.7B model for 39% of the answers, which is hard to defend as a judge. No third named free model supports structured outputs today (`make llm-status`), so the list is Nemotron, then GLM. A cached answer counts only if its model is in the item's config list, in the API, in `judge-day` and in the evaluation, so dropping a model re-asks its answers automatically. Requests are now 20 s apart, so Nemotron's provider is less often busy and fallbacks rarer. Trade-off: with two models, a batch that both fail costs a request and waits for the next day.

**Tests read the live version from the registry.** Tests that pinned an industry's latest version number now call `latest_version(industry)`, which reads `configs/`, so a new version needs no test edits.

## Part B, step 3: deploy on Render's free plan

**A deploy image that is already scored.** The Dockerfile's last stage, which Render builds, runs `roi db upgrade && roi seed && roi precompute` into SQLite at build time: scale 0.25, DEMO_END_DATE 2026-12-15, the committed model and judge cache, no network. The free instance (0.1 CPU, 512 MB, ephemeral disk) then only serves. One uvicorn worker, `OMP_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`, and `WARM_MODELS=0`, so the embedding model and classifier load only when new text must be scored. docker compose builds the `runtime` stage and seeds Postgres at start, as before. Trade-off: anything changed in the demo is lost when the server restarts or sleeps; the app says so.

**What was slow on 0.1 CPU, and the fixes.** The first measurement under `docker run -m 512m --cpus 0.1` had warm calls of 4 to 14 s. Profiling found three causes:
- **Every request re-parsed every stored config** with PyYAML's pure-Python parser. YAML is now parsed with libyaml and cached by its text (a published version never changes): 1.36 s to 0.015 s for all published configs, at full CPU.
- **The like-for-like comparison re-scored the previous month** for each filter on first use. The whole previous window is now re-priced once, stored in a `repriced` table at build (`roi precompute`), and any filter picks its transactions from it by SQL.
- **Insights read a month of full result rows.** They now select only the columns they use and keep the scenario results per filter and data stamp.

**The budget, measured** (`docs/measurements/deploy-free-plan.txt`, chatbot and ecommerce, every call the pages make): start to `/health` 13.0 s; peak memory 142 MiB in that run (207 MiB in an earlier one), against a 450 MB target; every warm call under 3 s, the slowest 2.2 s; the slowest first call 4.0 s, the first chatbot summary, which loads the stored re-pricing once. This is the budget Step 4 must stay within.

**The static site and the waking server.** The web app is a free static site, which never sleeps, with `/api/*` rewritten to the API, so the app calls it on its own origin. Render documents rewrites to an external URL but not whether they keep the query string; render.yaml says how to switch to a direct `VITE_API_BASE` if they do not, with CORS already limited to the site's origin. The app waits for `/api/health` before it shows anything: after 3 s it says "The demo server sleeps when nobody is using it. Waking it takes about a minute.", and it retries with backoff, never showing an error page while the server wakes. Trade-off: a reviewer's first visit after a quiet spell waits about a minute.

**History checked before the repo goes public.** `.env` was never committed, and the only `sk-or-` strings in 106 commits are the two fake keys in the tests.

**Step 3's budget, per page and for new text** (`docs/measurements/deploy-free-plan.txt`, `docker run -m 512m --cpus 0.1`, the deploy image). Every call each page makes, for November, first and warm; the slowest of each page:

| Page | Calls | Slowest warm call: chatbot | ecommerce | Slowest first call: chatbot | ecommerce |
|---|---|---|---|---|---|
| shell | 4 | 1.7 s | 0.2 s | 2.1 s | 0.2 s |
| overview | 6 | 1.6 s | 0.3 s | 4.0 s | 0.9 s |
| compare | 4 | 2.2 s | 1.1 s | 2.3 s | 0.4 s |
| transactions | 2 | 0.2 s | 0.1 s | 0.2 s | 0.1 s |
| costs | 2 | 0.7 s | 0.2 s | 0.8 s | 0.1 s |
| config | 4 | 0.3 s | 0.2 s | 0.3 s | 0.1 s |
| review | 2 | 1.0 s | 0.2 s | 0.7 s | 0.2 s |

The shell's calls load on every page. Serving stored results never loads a model, so those runs peaked at 142 MiB. Scoring new text does: ingesting 50 new chatbot transactions with replies (`--ingest`) loaded the embedding model and the classifier, took 19.88 s the first time and 5.21 s warm, and peaked at 330.7 MiB, from 72 MiB idle, without an out-of-memory kill. That is the number a cross-encoder must fit beside, against the 450 MB target: about 120 MiB of headroom.

## Part B, step 4: an honest classifier at the traffic's wrong share

**The method** (`roi_engine/ml/model.py`, `training.py`; docs/ml.md has the detail and citations):
- **From the corpus to traffic.** The calibrated probability is corrected for the corpus's 4% label noise, then shifted from the balanced training prior to each industry's `expected_wrong_share` (Saerens, Latinne and Decaestecker 2002). That p' is what the receipt, Review and the thresholds use.
- **Thresholds at the expected share,** on the calibration split's out-of-fold p' against its true labels, every example reweighted to the share; a quantile grid, not 101 even steps; and if no threshold reaches the minimum precision, no automatic wrong calls. In the band the classifier leans by expected cost.
- **Calibration:** Platt unless isotonic is better by more than one standard error, on folds grouped by template. Chatbot chose isotonic; the other three Platt (`models/classifier_metrics.json`).
- **Model choice:** feature sets A (cosine, behaviour, industry), B (plus |u - v| and u * v), C (plus u and v) and D (B plus a cross-encoder), logistic regression and boosting, 21 candidates over 3 draws x 5 template folds, and the one-standard-error rule (Hastie, Tibshirani and Friedman, ESL 7.10). The best by mean was `lr[A](C=0.01)`, and the rule chose `lr[A](C=0.01)`. The cross-encoder fell short: the cross-encoder's best (lr[D](C=0.01)) beats the best without it (lr[A](C=0.01)) by -0.0087, within one standard error (0.0029). So it was never loaded and the Step 3 budget is untouched. `make train` took 773 s on the laptop.
- **Monitoring:** results keep p'; Review shows each month's wrong share estimated by EM next to the assumption.

**Before and after, on simulated traffic** (`models/metrics.json`, `scripts/evaluate.py`: precision of wrong calls; before at scale 0.25 with the old model, after at scale 1 with the new):

| Industry | Before | After |
|---|---|---|
| chatbot | 0.81 (recall 0.97, 288 wrong of 7,344) | 0.88 (recall 0.97, 1206 wrong of 29,678) |
| ecommerce | 0.75 (recall 1.00, 6 wrong of 91) | 1.00 (recall 0.78, 27 wrong of 422) |
| hospital_admin | 0.75 (recall 1.00, 6 wrong of 426) | 1.00 (recall 0.76, 25 wrong of 1,820) |
| voice_agent | 0.33 (recall 1.00, 6 wrong of 342) | 0.88 (recall 0.66, 32 wrong of 1,407) |

**What the new reports show, and what is still wrong.**
- **On the test split no success was called wrong,** so precision is 1.00 with a zero-width interval in every industry, and recall at the expected share is low (chatbot 0.33, ecommerce 0.71, hospital_admin 0.18, voice_agent 0.18): at these shares a review costs more than the expected loss of a doubtful reply, so most are called success.
- **The check against simulated traffic fails for chatbot and voice_agent**: their precision (0.88) is outside the test split's interval, which is 1.00 to 1.00. The test split is too small to bound precision below 1, and it missed a real weakness: every one of chatbot's false wrong calls in a sample of its traffic was a correct answer whose wording shares little with its question ("my order says out for delivery since morning" answered "the rider has #A1842 and is three stops away"). Feature set A sees only the cosine of the two, so such an answer looks wrong, with p' up to 1.0. Cross-validation at the balanced prior chose A because these pairs are rare there.
- **The EM estimate is uneven** (November): chatbot 9.0% against a true 4.6%; ecommerce 4.9% against a true 7.1%; hospital_admin 0.8% against a true 1.1%; voice_agent 2.8% against a true 2.3%. Chatbot's isotonic calibration makes it overestimate by about twice, so Review's warning would fire falsely there.

Trade-off: the corrections make every figure honest at the traffic's share, and they expose that the chosen model and the test split are weaker than the old 50/50 figures suggested. The fixes are choices, listed in the report for Step 4.

## Part B, step 4b: three bugs fixed, and the decisions

**Bugs.**
- **The noise correction clipped.** Undoing the noise after calibration mapped every calibrated p of 0.96 or more to p_clean = 1, so those replies had p' = 1.0 at any share. The calibrator now fits the noise inside its likelihood: P(noisy label wrong | s) = rho + (1 - 2 rho) sigmoid(a s + b), with a and b by maximum likelihood and a light penalty on the slope, and gives p_clean = sigmoid(a s + b), never clipped (Natarajan et al. 2013; Patrini et al. 2017). It is used for every industry; isotonic is gone, because its pure bins reach 0 and 1 the same way.
- **The guard was judged at the share.** The text-only twin had to reach the lean threshold at the expected share, which at 4.5% takes odds of about 15 to 1. It now asks only which way the text points: an automatic wrong call needs the twin at 0.5 or more at the balanced prior, a success below 0.5.
- **The check compared different things.** Traffic precision counted every final "wrong" (automatic calls, band leanings and rule-made ones) against an interval for automatic calls only. `evaluate.py` now splits them and checks the automatic part, with a Wilson interval; the test split's interval is exact (Clopper-Pearson for the true- and false-positive rates, carried to precision at the share), because a percentile bootstrap cannot move off 1.00 when no success is called wrong. Measured with the Step 4 model, its automatic calls were already right 99% of the time on chatbot (346 of 348, `docs/measurements/step4-automatic-calls-before.json`); its 0.88 came from band leanings.

**Decisions.**
- **Candidates are chosen at the expected share:** PR-AUC with each example weighted to its industry's share, the test's weights, with the one-SE rule kept. It chose `lr[A](C=1.0)`; the cross-encoder came out -0.0318 behind the best without it, within one standard error.
- **The band is priced with the judge in front:** `band_cost` = the judge's price per item (0 on the free models) + 0.25 x `review_cost`, in chatbot v11, ecommerce v8, hospital_admin v6 and voice_agent v5. The 0.25 is an assumption until the new judge evaluation measures the share the judge passes on: the discarded run agreed with the classifier on about 77% of the band. `review_cost` stays a person's check. The same versions raise `judge.batch_size` to 15, so the 480 sample items take 32 requests and leave about 13 of a day's allowance for the band; a batch gets 600 output tokens per item, at least 8,192.
- **The check is kept, fixed.** Review's headline is the precision of automatic wrong calls on held-out simulated traffic, which is already at the real share, with its Wilson interval and its source named; the test split's exact interval comes second. Review warns about the wrong share only when the EM estimate's interval misses the assumption by more than 2 points.

**Before and after** (Step 4's model `3f06352` against this one; traffic at scale 1; `models/metrics.json`, `models/classifier_metrics.json`, and the measurement above):

| Industry | Automatic wrong calls on traffic: precision (right of calls) | Recall | Band share (calibration) | Guard-blocked on the test split | EM estimate, November (95%) | True share |
|---|---|---|---|---|---|---|
| chatbot | 0.99 (346 of 348) to **0.96 (686 of 715)** | 0.29 to **0.57** | 0.0% to **5.5%** | 168 to **13** | 9.0% to **7.9% (7.6% to 8.3%)** | 4.6% |
| ecommerce | 1.00 (21 of 21) to **1.00 (22 of 22)** | 0.78 to **0.81** | 8.2% to **10.0%** | 33 to **14** | 4.9% to **5.7% (3.9% to 7.4%)** | 7.1% |
| hospital_admin | 1.00 (5 of 5) to **0.95 (21 of 22)** | 0.20 to **0.84** | 0.5% to **0.4%** | 191 to **27** | 0.8% to **1.0% (0.6% to 1.4%)** | 1.1% |
| voice_agent | 1.00 (6 of 6) to **1.00 (10 of 10)** | 0.19 to **0.31** | 8.3% to **9.0%** | 117 to **1** | 2.8% to **4.0% (2.9% to 5.1%)** | 2.3% |

- **Every industry's automatic precision is inside the test split's exact interval** now, and recall rose in all four, most where the guard had blocked most (hospital_admin, 0.20 to 0.84).
- **The EM estimate is still biased for chatbot and voice_agent,** whose intervals exclude the true share; Review will warn falsely for chatbot. Removing the saturation was not enough, so the cause is elsewhere: EM assumes the replies' features given their label look the same in traffic as in the calibration corpus, and the demo's chatbot and voice replies differ from the corpus's (more turns, other behaviour). That is a finding to fix before the warning is trusted, not a reason to hide it.
- `make train` took 2979 s this time against 773 s for Step 4's, for the same CPU work (6,660 against 6,889 CPU-seconds): the laptop gave it about 2 cores instead of 9.

## Part B, step 4c: why EM overestimated, and how the model is now chosen

Every figure here comes from a report file. They are in `docs/measurements/step4c/` (its README lists the scripts and runs), `models/classifier_metrics.json` and `models/metrics.json`. Every before-and-after compares the Step 4b model (`cbea4c5`) scored on the current test split (`runs/before-4b-current-split.json`), and its traffic evaluation (`before-metrics.json`), with the final model.

**1. The EM diagnosis.** EM put November's wrong share at 7.95% for chatbot (true 4.56%) and 3.99% for voice_agent (true 2.27%).
- Refitting the calibrator without the corpus's "another type's reply" examples barely moved it: 7.44% and 3.78% (`calib_check.log`).
- The excess came from correct replies worded far from their question. Most of it was a few templates the model scored as wrong; chatbot's order answer #13 carried the most of anyone (`em_diag2.py`).
- The calibrator, fitted on 20% of the templates, rarely saw such a reply, so it underrated how many correct replies score high.
- Along the way, `evaluate.py`'s held-out split was found to differ from the corpus's (an answer now takes its question's split).

**2. Cross-fitted calibration.**
- **The pool:** calibration and thresholds are fitted per industry on out-of-fold scores of the training templates plus the calibration split, so 80% of the templates instead of 20%.
- **The diagnosis run:** EM came out at 5.48% for chatbot, 2.36% for voice_agent, 6.53% for ecommerce and 1.03% for hospital_admin (`em_diag4.py`).
- **The text-only twin:** it gets its own calibrator on the same pool, so a reply the guard blocks leans by the twin's own p′.
- **Trade-off:** training fits five more copies of the model and the twin.

**3. The first selection picked `lr[C](C=0.01)`, which failed hospital_admin.**
- **In cross-validation:** the one-SE rule chose it at PR-AUC 0.4989, against 0.4625 for lr[A](C=1.0) (`runs/C-chosen-*`).
- **On the held-out test split:**

| Industry | lr[C](C=0.01) PR-AUC | Step 4b model PR-AUC | lr[C] precision on automatic wrong calls |
|---|---|---|---|
| hospital_admin | 0.665 | 0.978 | 0.20 |
| voice_agent | 0.714 | 0.807 | |

  It was not adopted.

**4. The rule's faults, not the candidate's.**
- **One pooled score.** PR-AUC was computed over all industries' examples together, which rewards ranking one industry's replies against another's. Deployment never does that: each industry has its own calibrator and thresholds.
- **A standard error over correlated scores.** The SE was taken over 15 draw-and-fold scores, but the 3 draws share each fold's held-out templates.
- **Noisy labels.** At an industry's wrong share π, ρ = 4% symmetric noise caps PR-AUC against the noisy labels near π(1 − ρ) / (π(1 − ρ) + (1 − π)ρ):

  | Industry | Cap | Step 4b model, noisy labels | Step 4b model, true labels |
  |---|---|---|---|
  | chatbot | 0.531 | 0.543 | 0.951 |
  | ecommerce | 0.654 | 0.723 | 0.964 |
  | hospital_admin | 0.226 | 0.244 | 0.978 |
  | voice_agent | 0.361 | 0.323 | 0.807 |

  Under the cap the metric barely sees the false calls at the top of the ranking, which are all precision at π depends on.
- **A noise-corrected estimate is no way out.** Its own error is about √(ρ × TP) false calls (±2.4 at 150 right calls), and at a 1.2% share precision turns on single false calls.

**5. The gate that let a do-nothing model win.** The first fix scored each industry separately and took the SE over the 5 fold means. It also made a nested precision check a gate:
- **The check:** per fold, the calibrator and thresholds are fitted on the other folds' out-of-fold scores and applied to the fold.
- **The pass rule:** an industry with no automatic wrong calls counted as a pass.
- **The result:** only 1 of 26 candidates passed. The rule chose `lr[C](C=1.0)` (PR-AUC 0.315 against the noisy labels), which passed by never calling anything wrong. On traffic, EM then missed the true share in all 4 industries (`runs/fixed-rule-*`).
- It was not adopted. Making a check a gate rewards the candidate that does nothing.

**6. True-label selection, and the check as a per-industry switch.**
- **True labels:** candidates are still fitted on the noisy labels, as real labels are noisy. Cross-validation scores them against the true labels, the audited labels the thresholds and the test split already use. The noisy-label scores stay in the report for the record.
- **Per industry:** PR-AUC is computed for each industry at its share and averaged, with the SE over the 5 fold means.
- **The rule:** the one-SE rule runs over every candidate.
- **The switch:** the nested check no longer chooses. For the chosen model, an industry whose nested precision falls below `min_precision` makes no automatic wrong calls, and its lo is re-chosen without them. Review says "automatic wrong calls: off" with the nested precision, and `evaluate.py` reports the traffic precision check there as not applicable.
- **Trade-off:** chatbot and voice_agent send everything that leans wrong to the judge or a person. The second misattribution figure on the test report counts the band's leanings, the money booked before anyone decides. On it, chatbot goes from 1,330 to 1,384 per 1,000 and voice_agent from 1,807 to 2,216, so switching calls off does not hide those mistakes.
- **Why the switch disagrees with the traffic check.** On held-out traffic (`evaluate.py` counts test-split templates only), the Step 4b model's automatic calls in chatbot were right 686 of 704 times, yet its nested precision is 0.27. Chatbot's hardest correct templates are all in the training split: order_answers#13 at p_clean 0.97, refund_answers#1 at 0.69, order_answers#2 at 0.55. The test split's hardest is account_answers#4 at 0.28 (`models/hard_templates.json`). The nested check rotates those training templates through held-out folds, so it sees correct replies worded far from their question that the test split never contains. The switch reads the harder evidence.

**7. A+X chosen, then set aside by the memory ceiling.**
- **What it adds:** with the cross-encoder candidates in, the rule chose `lr[AX](C=0.01)`. Its best beat the best candidate without one, lr[A](C=0.1), by +0.0082 ± 0.0028 in cross-validation, most of it in chatbot (+0.018) (`runs/final-*`).
- **The measurement:** on the deploy image under `docker run -m 512m --cpus 0.1`, scoring new text with it peaked at 478.6 MiB of 512 MiB. That is over the 450 MB ceiling set before the run for adopting it. The first batch of 50 new transactions took 85 s against 20 s without it (`runs/final-deploy-memory.txt`).
- **Why that matters:** the free instance sleeps, so a reviewer meets the cold path.
- **The decision:** `make train` now leaves the cross-encoder out, and `--cross` puts it back. `runs/final-*` stays as the record of what A+X adds.

**8. The final model: `lr[A](C=0.1)`** (`lrA-0224b403`).
- **Selection:**

  | Candidate | True-label PR-AUC | Ratio to one SE |
  |---|---|---|
  | lr[A](C=0.1), chosen | 0.8960 ± 0.0412 | |
  | lr[A](C=1.0) | | 0.41, within |
  | lr[C](C=0.01) | | 0.58, within |
  | lr[A](C=0.01) | | 1.16, outside |

  Against the noisy labels every candidate sits near 0.47.
- **Automatic wrong calls, by the model's own nested check:**

| Industry | Nested precision at the share (right / calls) | Nested recall | Automatic wrong calls | lo | hi |
|---|---|---|---|---|---|
| chatbot | 0.27 (321 / 362) | 0.12 | off | 0.072 | none |
| ecommerce | 0.97 (2,006 / 2,011) | 0.74 | on | 0.016 | 0.73 |
| hospital_admin | 0.92 (2,024 / 2,026) | 0.75 | on | 0.083 | 0.50 |
| voice_agent | 0.63 (1,089 / 1,104) | 0.40 | off | 0.017 | none |

**Test split, before and after** (`runs/before-4b-current-split.json` against `models/classifier_metrics.json`, both on the current split):

| Industry | | True-label PR-AUC | Automatic precision [exact 95%] | Recall | Band share | Misattributed per 1,000, automatic | With the band's leanings |
|---|---|---|---|---|---|---|---|
| chatbot (INR) | before | 0.951 | 0.92 [0.65, 1.00] | 0.78 | 2.7% | 561.0 | 1,329.6 |
| chatbot (INR) | after | 0.951 | off | 0.00 | 5.5% | 243.2 | 1,384.1 |
| ecommerce (USD) | before | 0.964 | 1.00 [0.82, 1.00] | 0.77 | 8.3% | 9.4 | 268.2 |
| ecommerce (USD) | after | 0.963 | 1.00 [0.83, 1.00] | 0.80 | 11.6% | 6.7 | 88.9 |
| hospital_admin (INR) | before | 0.978 | 1.00 [0.48, 1.00] | 0.95 | 7.3% | 0.0 | 5,819.7 |
| hospital_admin (INR) | after | 0.975 | 1.00 [0.43, 1.00] | 0.81 | 6.5% | 0.0 | 102.6 |
| voice_agent (INR) | before | 0.807 | 1.00 [0.27, 1.00] | 0.24 | 16.9% | 345.8 | 1,807.4 |
| voice_agent (INR) | after | 0.798 | off | 0.00 | 18.1% | 330.1 | 2,216.0 |

hospital_admin's band figure falls most, from 5,820 to 103. The Step 4b artefact has no calibrated twin, so its band leanings fall back to the raw twin at 0.5, the leaning that misfires at a 1.2% share.

**Simulated traffic, before and after** (scale 1, November; `before-metrics.json` against `models/metrics.json`):

| Industry | | Automatic wrong calls right / calls | Band leanings to wrong right / calls | EM, November (95%) | True share | EM on held-out templates (their true share) |
|---|---|---|---|---|---|---|
| chatbot | before | 686 / 704 | 9 / 16 | 7.9% (7.6% to 8.3%) | 4.6% | 4.5% (4.8%) |
| chatbot | after | off | 576 / 584 | 6.0% (5.7% to 6.3%) | 4.6% | 3.8% (5.2%) |
| ecommerce | before | 22 / 22 | 0 / 1 | 5.7% (3.9% to 7.4%) | 7.1% | 0.0% (2.2%) |
| ecommerce | after | 22 / 22 | 1 / 5 | 6.8% (4.9% to 8.7%) | 7.1% | 0.0% (2.2%) |
| hospital_admin | before | 21 / 21 | 0 / 0 | 1.0% (0.6% to 1.4%) | 1.1% | 1.2% (1.3%) |
| hospital_admin | after | 19 / 19 | 0 / 0 | 0.8% (0.5% to 1.2%) | 1.1% | 1.0% (1.5%) |
| voice_agent | before | 10 / 10 | 16 / 21 | 4.0% (2.9% to 5.1%) | 2.3% | 1.5% (1.6%) |
| voice_agent | after | off | 14 / 15 | 2.1% (1.2% to 2.9%) | 2.3% | 0.8% (2.1%) |

- **Automatic calls hold where they are on.** In ecommerce and hospital_admin, the traffic precision is inside the test split's exact interval.
- **EM is within its 2-point check in every month and industry.** The worst gap is chatbot's, 1.2 points beyond its interval on all traffic. Review shows each estimate, and warns only where the check says EM is reliable.
- **The stop lines held:** calls are off in 2 of 4 industries.

## Part B, step 6: Flows

**What it is.** The seventh tab, second in the design's order. It shows a Sankey from the channel a customer used, through the journey, to how it ended.
- **Sizing:** by cost to serve, net return (width |net|, losses in the signal colour, tooltips signed) or transactions, kept in the URL.
- **The leaks table:** below it, the biggest leaks: journey and outcome segments that lose money, ranked by net loss, with share bars.
- **Drill-down:** every link, node and row opens Transactions with the same filters.

**One query, shaped in the browser.** `GET /roi/flows` returns one SQL GROUP BY over current results: channel × journey × outcome, with each combination's totals and how many are provisional. The page sums the two stages and the leaks from those rows, at most a few hundred.
- **Checked:** `test_flows_sql_matches_engine` compares the SQL with the engine's new reference `aggregate.flows` on the same data.
- **Trade-off:** the two stages are summed in the browser rather than by SQL. That keeps one endpoint and one round trip, and the rows are few.

**Provisional outcomes count, and say so.** As on every page, a transaction decided but waiting for the judge or a person counts at its provisional outcome.
- **On the chart:** each link's tooltip and the chart's note say how many are provisional.
- **In the leaks table:** a column counts them and opens Transactions filtered to them (status needs_review). Transactions now states the outcome too when a drill-down asks for both.
- **Why:** chatbot's band stays large until the judge clears it. In November, all 266 of Orders' wrong outcomes are provisional leanings, which matches order_answers#13 leaning wrong in the band.

**Speed.** On the deploy image (`docker run -m 512m --cpus 0.1`), `/roi/flows` answers warm in 0.6 s for chatbot and 0.8 s for ecommerce (`docs/measurements/deploy-step6.txt`). That is under Compare's 2.2 s, so nothing is precomputed.

## Part B, step 7: Live mode

**One shared simulator per industry, through the normal ingest path.** `GET /stream?industry=` is server-sent events.
- **The simulator:** the first viewer starts the industry's simulator. It makes `LIVE_RATE` transactions a second from the industry's live config's `simulation` block, read from the database, so an industry published from YAML a minute ago streams too.
- **Scoring:** each transaction goes through `scoring.ingest`, as an API client's would. History is kept, the judge answers from its committed cache only, and the uncertain band goes to review. Tests check all three.
- **Sharing:** every viewer of an industry gets the same transactions. The simulator stops two minutes after the last viewer leaves, so a reload does not restart it.
- **Scoring one at a time:** ingests are serialised by one lock. The demo's SQLite takes one writer, and one scoring at a time keeps a 0.1 CPU instance answering pages.
- **No backlog:** if scoring falls behind the rate, the simulator does not queue up a backlog. It records how far behind it fell, and `/health` shows that.
- **Trade-off:** live traffic is not reproducible, by design. Seeded data stays pinned.

**What the browser gets.** A `hello` event, then per transaction its id, time, outcome, status, cost to serve, net return and ROI, and a heartbeat every 15 s. `retry: 3000` lets EventSource reconnect on its own.
- **The toggle:** the top bar's Live toggle is a URL parameter, so it stays on across tabs.
- **On Overview:** a strip shows this session's count, net return and ROI, and the latest five with receipt links. It refetches the page's figures at most every 5 s.
- **Dates:** live transactions are dated now, so the strip says which month they count in, and offers that month when another one is shown.

**The stream does not go through Render's rewrite.** The static site's `/api/*` rewrite could not be tested with a long-lived response before pushing, so the deploy does not rely on it.
- **On the deploy:** the client opens the stream on the API's own URL, `VITE_STREAM_BASE` in `render.yaml`. CORS already allows the static site's origin, and a test checks it on `/stream`.
- **Under docker compose:** it stays same-origin `/api/stream`, through an nginx location with buffering off and a one-hour read timeout. The API also sends `X-Accel-Buffering: no`. Checked: events arrive through nginx as they are made, about 1 s apart at compose's default rate of 1.0.

**The deploy's rate, measured** (`docs/measurements/live-deploy.txt`, `scripts/measure_live.py`, the deploy image under `docker run -m 512m --cpus 0.1`, one viewer for each of the 7 industries, 4 minutes):

| LIVE_RATE (per industry) | Delivered after warm-up | CPU mean (limit 10% of a core) | Memory peak | Warm November summary while live |
|---|---|---|---|---|
| 0.1 (chosen) | 0.700 a second, all 7 at 0.100 | 4.3% | 315 MiB | 2.30 s |
| 0.2 | 1.417 a second | 9.1%, saturated | 332 MiB | 5.00 s |

0.1 keeps up with CPU to spare and stays under the 450 MB ceiling. The Dockerfile's deploy stage sets it; docker compose keeps the default of 1.0.

## Part B, 20 Dec: a local deliverable, and the judge at run time

**The scope changed: no deployment.** The deliverables are the repo, a one-page approach document and a 5-minute recorded demo of the local stack (docker compose: Postgres, the API, the web app).
- **Kept as reference:** the Dockerfile's deploy stage and `render.yaml` stay as a tested free-plan setup, not a running site. The deploy stage is also the self-contained image CI and the end-to-end tests use. The live URLs are gone from the docs.
- **The model choice is not reopened.** The free plan's memory ceiling is what set A+X aside, but its gain (+0.0082 ± 0.0028 in cross-validation, most of it in chatbot) changes no decision: automatic wrong calls would be off in the same two industries. Adopting it now would mean re-seeding and re-judging.

**The first judge run, and a fix to its evaluation** (20 Dec, `models/judge_metrics.json`):
- **The run:** 660 verdicts, all from nvidia/nemotron-3.5-super-vl:free (480 for the evaluation sample, 180 for the band).
- **The fix:** `evaluate_judge.py` compared the classifier's thresholds with its probability before the shift to the expected share, so at hospital_admin's 1.2% it showed automatic wrong calls right only 22% of the time. It now reads p' at the share and leans as the model does, as training's test evaluation always did.

On the 120-item evaluation sample in each industry, at the expected share:

| Industry | Judge accuracy | F1 on wrong | Decided without a person: classifier alone, then with the judge | Left for a person |
|---|---|---|---|---|
| chatbot | 0.983 | 0.981 | 92.6%, then 98.8% | 1.2% |
| ecommerce | 1.000 | 1.000 | 87.6%, then 99.0% | 1.0% |
| hospital_admin | 1.000 | 1.000 | 87.2%, then 99.9% | 0.1% |
| voice_agent | 1.000 | 1.000 | 83.7%, then 98.8% | 1.2% |

**The judge at run time.** New band items, from Live mode or any ingest, are judged by the API itself, by the same cache key, prompt, policy, free models and JSON schema as `judge_day.py`:
- **Batching:** up to five items of one policy per request, flushed every 15 s, with a 30 s timeout.
- **Storage:** each verdict is stored with its provenance (model, time, latency, live) and its transactions are re-scored like any judge decision. Live mode sends an `update`, so the strip turns "waiting" into "decided by the judge".
- **On request:** "Ask the judge now" makes one request for one waiting transaction.
- **Provenance everywhere:** batch answers carry theirs too (older ones only the date). Receipts say "judged in the 20 Dec batch by ..." or "judged live at 14:02 by ... in 3.4 s", and Review counts batch and live decisions apart.
- **Budget:** the 50 free requests a day are per account and shared with judge-day. Before each call the API reads the remaining count from `/key` (cached for a minute and counted down per request), and stops at `JUDGE_RESERVE` (3) left or `JUDGE_MAX_PER_HOUR` (20). Stopped, failed or timed out, an item stays waiting for the judge or a person; Review shows the requests left today.
- **Kept through resets:** bought verdicts sit in `judge_verdicts` and survive a reseed and `make demo-reset`, since each cost a request and stays valid for any data.

**The key now reaches the local API container,** at run time only, through docker compose's variable substitution from `.env`.
- **Never** baked into an image, logged, returned or sent to the browser, and never given to CI.
- **A fourth network place:** the API's live judge worker joins `llm_status.py`, `judge_day.py` and `summarise_week.py` as a place allowed to call the network, and only with `JUDGE_LIVE` on (docker compose) and a key. Tests and CI use a fake judge.
- **Tested:** a test checks the key never appears in logs or responses.
- **Trade-off:** a local demo that judges live, against the rule that only scripts call the network. The worker's budget rules are the guard.

**Demo tooling.**
- **The demo clock** (`DEMO_CLOCK`, on in docker compose) stamps live transactions on the seeded window's last day at the current time of day, so December reads as one month with no empty days before them. The live strip says so.
- **`make demo`** starts the stack with the key, the seeded data and the judge cache, at `LIVE_RATE` 0.3 a second per industry, so live judging fits in a day's budget. The first time, it snapshots the freshly seeded database (`roi seed --fresh`, then `pg_dump`).
- **`make demo-reset`** restores that snapshot in seconds for a retake, keeping bought verdicts.
- **`make demo-check`** reports the API's health and model version, whether the verdicts are applied, the judge requests left today (from `/key`, not a model request) and whether live judging is on.

## Part B, 21 Dec: fixes from the audit and the site test

**A known verdict is always applied, never asked again.** Restoring a snapshot taken before a verdict was bought put its transaction back in the band, while the verdict stayed in `judge_verdicts`. The worker skipped known keys, so the transaction waited forever, and "Ask the judge now" answered "already known".
- **Now:** a waiting transaction whose verdict is in the batch cache or the database is re-scored with it at once, with no request: in the worker, in Ask now, and at start-up for any left waiting (`WARM_START`, in the background).
- **Trade-off:** a scan of every waiting result at start-up, a few thousand rows, against a demo that never shows a known verdict as waiting.

**The snapshot carries the fingerprint of the files it was built from** (`data/demo-snapshot.json`, from `roi fingerprint`).
- **Why:** the seed fingerprint lived in the database, so it travelled inside the snapshot. After a judge-day run, `make demo` reseeded but kept the old snapshot, every reset restored old data, and the API reseeded for minutes on start.
- **Now:** `make demo` takes a new snapshot when the image's files differ from the snapshot's, `make demo-reset` refuses a stale one, and demo-check says whether the snapshot and the stack are current.
- **Trade-off:** one more file beside the dump.

**Failures cannot burn the budget.** Every attempt counts against the day, failed or not, and a failing batch was sent again at every 15-second flush.
- **Limits:** two attempts per item, then a person (logged). After any failure, a backoff of 60 s, doubling to 10 minutes, reset by a success. A 402, or a 429 when `/key` shows none left (BatchAsker's rule), stops asking for the UTC day.
- **Other changes:** the timeout is 60 s, since one item took 8.6 s and a batch of five can pass 30 s. `/judge/status` and Review report the failures of the last hour. The client turns a connection that breaks mid-answer into an `LLMError`, so Ask now cannot return a 500.
- **Ask now:** it is a person's click, so it skips the backoff and the attempt cap, but not the day's stop, the reserve or the hourly cap.
- **Trade-off:** a model that recovers within a minute waits for the backoff.

**"Ask the judge now" shows only where it can work.**
- **Hidden** where the transaction's config version has no judge (the receipt's `judge_available`).
- **Disabled, with the reason,** when `/judge/status` says asking is blocked (`ask_blocked`). A backoff does not block it, because the click skips the backoff.

**The band's reason names the wait.**
- **No judge:** "this config version has no judge, so it waits for a person".
- **Judge configured:** "the judge has not answered it yet".
- **Review** counts what only a person can settle (`without_judge`). For chatbot, that is September's and October's band under v1 and v2.
- **The seed's code version is bumped,** so the reasons are rewritten at the next reseed.

**Review's rounding.** Accuracy and the automatic shares are shown to one decimal, and "100%" only when the count is n of n. 0.9984 printed as 100% before. A zero judge cost reads "₹0.00 (free models)".

**The page caches are warmed at start-up, after known verdicts are applied.**
- **Why:** a cold chatbot Overview took about 10 s. Like-for-like comparison re-prices the previous month, and the stored re-pricing is unpickled on first use, or scored again when the window changed. Applying verdicts changes it, hence the order.
- **How:** the warm-up makes Overview's and Compare's requests through the API itself, for each industry's default period and the month before. `/health` reports it, and demo-check waits for it and prints the slowest request.
- **Trade-off:** a minute of background work after each start.

**Copy, the idle sweep and the budget check.**
- **The comparison window is named:** a month to date is compared with the same days of the month before, and now says so ("compared with 1 to 15 November").
- **Provenance:** live provenance carries its date.
- **The leaning:** a waiting result reads as a leaning with its chance of wrong, not "Decided by the ML classifier, confidence 0.45".
- **The idle sweep:** a transaction closed by the idle sweep joins live judging like any other.
- **The budget check:** `make llm-status` no longer spends a request (`make llm-probe` does), so checking the budget never costs any.

**The judge's intervals are exact on items.** The cluster bootstrap over templates collapsed to "1.000 (1.000 to 1.000)" whenever the judge made no mistake, which reads as certainty from 120 items.
- **Now:** accuracy, precision and recall carry 95% Clopper-Pearson intervals on items. 120 of 120 is 0.970 to 1.000, and 118 of 120 is 0.941 to 0.998. F1's interval comes from the bounds on precision and recall.
- **Templates:** the report gives how many reply templates the sample covers (22 to 24 an industry) and says why these intervals are optimistic: items from one template are correlated.
- **Trade-off:** honest about n, silent about clustering; the template count is there so a reader can discount it.

**When the judge and the classifier disagree, a person still decides.** A finding from the 21 Dec band; the rule is unchanged.
- **What the band shows:** chatbot has 340 transactions where the judge disagreed with the classifier's leaning (the API's review queue). In 266 of them the judge said success where the classifier leaned wrong; in 74 it said wrong.
- **What the sample says:** every success the judge called on its evaluation sample was right, 67 of 67 (exact 95% interval 0.946 to 1.000, `models/judge_metrics.json`). But only 52 of chatbot's 120 sample items fall in the band, and the judge agreed with the classifier on 69% of those, so about 16 disagreements: too few to set a rule on.
- **Some of the 266 look doubtful.** In cha-7-0028141 the customer asked for delivery by the weekend; the reply gave Tuesday; the judge read that as success ("gives delivery date Tuesday, addressing weekend delivery question").
- **So the rule stays:** two opinions that disagree go to a person. Trusting the judge's success calls is the first thing to test once there are more labels: it would cut chatbot's disagreements waiting for a person from 340 to 74.
- **After the second key's run (21 Dec afternoon),** the same split is 297 of 394 (the API's review queue).
- **Trade-off:** 266 transactions wait for a person that the judge may have settled right, against booking a plausible-sounding wrong reply as a success.

## Part B, step 8: receipts, small screens and the weekly summary

**The receipt traces the decision** (`trail` and `exchange` on `GET /transactions/{id}`).
- **The rule:** which rule matched, and whether it hands the reply to the classifier.
- **The classifier:** its chance of wrong (p', at the industry's wrong share) against the thresholds it was set with, with the model's version and hash. The thresholds are marked when they belong to another model.
- **The judge:** its verdict, reason and provenance (batch or live, model, time, latency), and whether it agreed with the classifier.
- **A person:** their label, or what the transaction still waits for.
- **What was said:** "What was asked" and "What came back" use the config's own field names, through `exchange_of`. The judge's cost line names its tokens and "a free model" at zero.
- **Trade-off:** the API builds the steps and the page writes the sentences, so the receipt and Review word the classifier the same way, at the cost of two places to keep in step.

**Small screens.**
- **Edges:** a row that scrolls sideways (the tabs, wide tables) fades on the side that has more to show (`ScrollX`), so a clipped tab or column never reads as the end of the row.
- **The receipt:** net return and ROI wrap instead of running together.
- **Config:** the diff wraps its long lines.
- **On a phone:** the top bar's selects share a row and Live stays on screen.
- **Checked** at 1280, 1024 and 800 px and Overview at 390, against a keyless API, so no request used the key.
- **Trade-off:** a fade covers the last few pixels of the visible content; the scroll is still there.

**The weekly summary** (`scripts/summarise_week.py`, `make summarise-week`).
- **What it writes:** one paragraph per industry for its latest complete week, Monday to Sunday.
- **Figures:** read from the running API (the week's summary against the week before, the top fix, anomaly days), formatted as the dashboard writes them.
- **The model:** the free models the configs' judges list. Every number in its paragraph must be one of those figures; otherwise the template's paragraph from the same figures is kept, with the reason.
- **Budget:** at most 7 requests, 20 s apart, never below the reserve.
- **Cache:** `models/weekly_summary.json`, committed. A written or rejected week is never asked again; one the model never answered is.
- **Shown:** Overview shows the latest paragraph with who wrote it (`GET /insights/weekly`).
- **Trade-off:** the number check is strict (a model that rounds is rejected), which favours a dull, right paragraph over a fluent, wrong one.

## Part B, 21 Dec afternoon: fixes from the audit, and Step 9 as changed

**When the allowance can't be read, say so and block asking.** The API container lost DNS; every `/judge/status` spent 8 s on a failed `/key` read and returned nulls, so Review said "on" and Ask now stayed enabled with 3 requests left. A failed read is now cached for the minute like a good one and logged once. The status says "can't reach OpenRouter to read today's allowance" in `stopped` and `ask_blocked`, Review shows it, and demo-check lists it as a problem. Trade-off: after the network comes back, asking waits up to a minute.

**The live queue never crosses into a new day.** Sunday's leftovers went out at 08:02 on Monday, as soon as the new allowance appeared, ahead of judge-day. Items now expire after `JUDGE_PENDING_MAX_AGE` (30 minutes), and everything pending is dropped when the UTC day changes; they wait for the next batch run or a person. `/judge/status` and demo-check show what waits and for how long. Trade-off: a band item that arrives during a pause is asked by the batch run, not live.

**Receipts and Review say what they hold.**
- **A disagreement:** it reads "Booked as the judge's verdict (success, 0.95) until a person decides", not "Decided by the judge".
- **Close figures:** the chance of wrong and the thresholds get three decimals when two would print the same.
- **A version without a judge:** the receipt says so ("chatbot v2 has no judge").
- **Review's queue** splits its count: not read by the judge yet, read and disagreed, no judge in its version, left to the fallback. A disagreement row shows both opinions: the judge's verdict, and the classifier's leaning with its chance of wrong.
- **One choice:** the rows use a semicolon and a second line rather than the middle dot in the brief, which the design rules forbid.

**The weekly summary's check reads signs and units.** Comparing digits alone let a loss pass as a gain, a percentage as a plain number, and a change in the wrong direction. Each number is now compared with its sign, currency symbol and unit (%, L, K), and a sentence holding the net change must use a word for the given direction and none for the other. Otherwise the template's paragraph is kept.

**Step 9 as changed:**
- **CI unchanged:** lint, unit tests, the Postgres API tests, the bench and the docker build, with no key. There is no Playwright suite and no end-to-end job.
- **Screenshots:** `make screenshots` captures every tab at 1280x800 and Overview at 390 px. It drives the installed Chrome through Playwright, as a capture tool only, against the keyless self-contained image (the Dockerfile's deploy stage, seeded at build time with the committed judge cache) served behind `vite preview`.
- **The GIF:** it waits for Step 10, cut from the recording.
- **Trade-off:** the screenshots are not checked by CI, so they are retaken by hand when the pages change.

## Part B, 21 Dec: everything finishes today

**The plan changed: the recording is today, not Wednesday.** The user is not available from 22 Dec. Tuesday's and Wednesday's judge runs are replaced by one run today with a second free key, so today has a fresh 50 requests: the weekly summary (7), judge-day (20), and 23 left for rehearsing and recording (20 for live judging, a reserve of 3). The key is in `.env` only, as before.

**The API container resolves the outside world through public DNS.** Docker's embedded DNS forwards external lookups to the host's resolver as it was when the container was created (10.76.0.192). The laptop had since moved to another network (192.168.0.1), so every lookup timed out after 8 s and live judging stopped, until a restart picked up the new resolver. A restart would only last until the next change of network. The api service now names public resolvers (`dns:` 1.1.1.1, then 8.8.8.8, from `API_DNS_1`/`API_DNS_2`); service names such as `db` still resolve through Docker. demo-check resolves openrouter.ai inside the API container and reports it. Trade-off: the demo depends on Cloudflare's or Google's resolver being reachable, which on this network they are (0.6 s from the image).

**The receipt says when the guard blocked a call.** When behaviour pulls the score across a threshold the text alone does not cross, the classifier passes the reply on and leans as the text does. The trail used to call that "in between", which was false: 0.070 is below 0.072. The guard is now kept with each result: which line was crossed, the text-only twin's probability, and its p' in traffic. The receipt says it plainly, with as many decimals (up to four) as it takes for the figures to differ. The waiting line leans by the same figure Review shows. Trade-off: a new column and a reseed for the demo data.

**Flows keeps small labels apart** (nodes at least a two-line label apart, room for the last label), and **the weekly summary's direction check knows more words** (rise, gain, grew, growth, climbed; drop, decline, slipped).

**Recording-day settings.**
- **A short linger:** `make demo` stops a live simulator 15 s after its last viewer leaves (`LIVE_LINGER`, 120 s by default). A lingering simulator kept making band items after the stream closed, and each cost a request: that was this morning's leftover.
- **The /key lag:** OpenRouter's count ran about 6 requests behind right after the second key's runs (it said 24 left when 18 were), then caught up within the hour. `JUDGE_KEY_LAG` takes a given number off it, so the reserve holds when it lags; `make demo` leaves it at 0 now that it has caught up, and demo-check reads /key's count as an upper bound.
- **A warm snapshot:** the snapshot now includes the stored re-pricing (`roi precompute` before the dump), so after `make demo-reset` the first Overview does not re-score a month (56 s for chatbot's November before; 0.5 s now).
- **The demo's new industry** is `examples/new_industry.yaml` (field service): rules only and no judge block, so streaming it spends no judge requests. It is tested to publish and stream as is.
- **Config can show what any version changed** (`?diff=N`, or "Show what vN changed" in the version list), so the README's screenshot can show a penalty change rather than a comment-only diff.
- **The weekly paragraphs:** today's verdicts changed chatbot's week after its paragraph was written, so the template rewrote it from the reseeded figures, with no request. The other six are the model's, and still match.

**Transactions: a full-width table and the receipt in a docked panel.** At 1280x800 the receipt was a 379 px column 1,914 px tall beside a table whose ROI column was cut off: most of its height was wrapping.
- **Now:** the table takes the full width, and every column fits. The receipt opens in a panel docked on the right from 1024 px: min(640 px, 50vw), under the top bar, the full remaining height, with its own scroll and a pinned header. Below 1024 px it stays in the page after the table.
- **Not modal:** another row swaps it, the open row stays highlighted, and Esc or close shuts it. Focus moves to its heading and back to the row, and `?txn=` keeps it in the URL. It opens only when asked for (a row, the URL, or a Transaction ID search with one match), never over the table by itself.
- **Inside:** a summary row (ended as, net return, ROI, cost to serve); two-column details; what was asked and what came back side by side; one row per cost line, with what it measured, its source and its owner on a muted line; signals collapsed.
- **Result:** 640 px wide and 1,260 px of content in a 735 px scrolling panel, with the table 1,152 px wide.
- **Trade-off:** the panel covers the table's right-hand columns while it is open; the transaction ids stay clickable on the left.

**Transactions v2: a money strip over a full-width ledger, receipts in place** (`design/Coral-Transactions-v2.dc.html`, `ledger.css`). It replaces the side dock.
- **The ledger:** 20 rows a page, ordered newest, biggest losses or biggest returns. Each row shows its time, the path of deciders (rule, classifier, judge, person, with the decider filled and a wait ringed) and a worth/cost/net bar on the strip's p1 to p99 scale. A row opens its receipt under itself, one at a time; Esc or Close shuts it, and a deep link off the page is pinned first.
- **The receipt:** the money band, then three columns: where the money went (a waterfall from the value or penalty down to net), how it was decided (four steps with the classifier's scale, the judge's quote and provenance, Ask the judge now), and what was said (bubbles and chips).
- **The chips** read behaviour through the config's own signal names (`features.behaviour`, now on the receipt API) and the engine's derived signals, never a chatbot signal by name. "Timed out" is left out: no general signal says it.
- **The money strip** (`GET /transactions/bands`): the period's closed transactions in bands of net return. The width is a nice step that keeps the band count at or under 44 over min(0, p0.5) to max(0, p99.5); edges are multiples of it, so 0 is always one, and the ends are open. A band click filters the ledger (`net_min`/`net_max` on the shared filters).
- **Trade-off:** P3 (Live rows in the ledger, row and band hover links, an "around" page for deep links) is not built; a deep link is pinned above the newest page instead.

**Config v2: one picture of a config, a draft bar, a version timeline** (`design/Coral-Config-v2.dc.html`, `pages-v2.css`). It replaces the defines list, the long version list and the impact panel.
- **The picture:** how it ends (the resolved rules in plain words, `lib/rules.ts`), what each ending is worth (a price board of success prices by type and column, failures under it, each chip with its count and a bar for what it added up to), and what serving it costs (drivers with their rates, pool bills and an inherited mark). The month's sum sits under it.
- **Words, not names:** a few common fields have their own wording; any other field reads "{Field} {op} {value}", and columns, labels and units come from the config. The board's columns are the config's success outcome and its custom labels mapped to success, so the design's "The bot answered" and "A person resolved it" read "Success" and the custom label's own name.
- **The draft bar:** clicking a price opens it. Several prices can be changed in one draft; the estimate is the sum of count x change (`fastPathMany`), Check re-scores the edited YAML, and Publish saves and publishes it with a re-score, with a rollback one click away.
- **Versions:** `GET /configs/{industry}/versions` now gives each version's summary (the first sentence of its own `# vN:` header) and its price changes against the version before, so the timeline marks the versions that re-priced and words what changed. The diff opens on request.
- **Trade-off:** the summary depends on the header convention; a version published from the page falls back to its change note.

**Review v2: a funnel, an inbox one card at a time, ribbons** (`design/Coral-Review-v2.dc.html`, `pages-v2.css`). It replaces the who-decided stat rows and the queue table.
- **The funnel:** rules, then the classifier (its decisions less the band still waiting), then the judge (what it read less what it disputed), then a person, with the hands between them and one bar of who settled what.
- **The card:** what was said, the classifier's leaning on its meter (the text-only reading when the guard held it), the judge's verdict in its own words or Ask the judge now, and two big answers, each with the value or penalty it would apply. The API prices both answers with scoring's own value-rule matcher, so a formula price is right, and `at_stake` sums the swing over the whole queue, not just the page.
- **Labelling:** an answer posts the label and says what it moved; Undo (`DELETE /review/{id}`) deletes the label and re-scores, so the item waits again. Y, N and S answer while focus is inside the card, from a listener on the card, never the page.
- **Accuracy:** one ribbon per outcome, right against missed; the classifier's table, the per-class metrics and the confusion matrix stay, behind Show the full evaluation.
- **Trade-off:** one card at a time is slower for a reviewer who wants to scan, so Up next lists the next four with both leanings and the swing.

**Repo cleanup before submission (21 Dec).** The walkthrough is recorded, so the recording tooling is gone: `make demo`, `demo-reset`, `demo-check` and `gif`, their scripts (`scripts/demo.sh`, `scripts/demo_check.py`, `scripts/gif.sh`), `tests/test_demo_check.py` and `docs/demo-script.md`. The design folder keeps only the Coral design that was built (its v2 Transactions, Config and Review pages); Dusk, Wayfind, the replaced v1 pages and the reference images are gone. The README's Run it locally section, checked from a fresh clone, replaces the recording commands: `docker compose up` is the way to run it. Trade-off: re-recording needs the snapshot tooling back from git history.
