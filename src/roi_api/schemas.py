"""Response and request models. They drive the OpenAPI document and, from it,
the frontend's generated types."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, Field

from roi_engine.aggregate import Totals


class Problem(BaseModel):
    detail: str
    problems: list[str] = Field(default_factory=list)


# ------------------------------------------------------------------ configs


class OutcomeCategory(BaseModel):
    label: str
    outcome: str
    """The canonical outcome this label maps onto (itself for canonical ones)."""
    custom: bool


class ConfigSummary(BaseModel):
    industry: str
    label: str
    published: bool
    live_version: int | None
    latest_version: int
    has_draft: bool
    currency: str | None
    locale: str | None
    timezone: str | None
    transaction_types: list[str]
    channels: list[str]
    outcomes: list[OutcomeCategory]
    labels: dict[str, str]
    baseline_outcome: str | None
    team_value_split: str | None
    counts: dict[str, int]
    """What the live version defines: transaction types, outcome categories, cost drivers
    and value rules."""


class PriceChangeOut(BaseModel):
    kind: str
    """value_rule, pool, driver or pricing."""
    what: str
    old: float | str | None
    new: float | str | None
    label: str | None = None
    rule: dict[str, Any] | None = None


class VersionInfo(BaseModel):
    version: int
    status: str
    effective_from: date | None
    hash: str | None
    author: str | None
    change_note: str | None
    rolled_back_from: int | None
    created_at: datetime
    live: bool
    rescored: int | None = None
    """Transactions re-scored by this publish or rollback, when asked for."""
    summary: str | None = None
    """The first sentence of the version's own `# v{n}: ...` header, else its change note."""
    price_changes: list[PriceChangeOut] = []
    """Prices that differ from the version before: value rules, pool estimates, driver
    rates and the shared pricing pin (every price, for a first version)."""


class ValueRuleUsage(BaseModel):
    id: str
    type: str
    outcome: str
    channel: str | None
    journey: str | None
    modality: str | None
    value: float | str
    constant: bool
    """A fixed number, which the slider can move; a formula needs the full preview."""
    count: int
    """Closed transactions in the window this rule priced."""
    total: float
    """The value or penalty they carry under it."""


class VersionDetail(VersionInfo):
    industry: str
    yaml: str
    resolved: dict[str, Any] | None
    lineage: list[str]
    inherited_drivers: list[str] = []
    """Cost drivers whose definition comes from an extends file."""


class DiffChange(BaseModel):
    path: str
    kind: str
    old: Any = None
    new: Any = None


class ConfigDiff(BaseModel):
    industry: str
    a: int
    b: int
    text: str
    changes: list[DiffChange]


class NewConfig(BaseModel):
    name: str = Field(description="The industry name, e.g. a new folder name under configs/.")
    yaml: str
    author: str | None = None
    change_note: str | None = None


class PublishRequest(BaseModel):
    version: int
    author: str | None = None
    change_note: str | None = None
    rescore: bool = Field(
        default=False, description="Re-score stored transactions from its effective date."
    )


class RollbackRequest(BaseModel):
    author: str | None = None
    change_note: str | None = None
    rescore: bool = False


# ------------------------------------------------------------------ ingestion


class RejectedEvent(BaseModel):
    event_id: str | None
    reason: str
    line: int | None = None


class ResultBrief(BaseModel):
    transaction_id: str
    industry: str
    outcome: str
    custom_label: str | None
    status: str
    method: str
    cost_to_serve: float
    outcome_value: float
    net_value: float
    roi: float | None
    config_version: int


class IngestResponse(BaseModel):
    accepted: int
    """New events stored."""
    duplicates: int
    """Events whose event_id was already stored: ignored, never double-counted."""
    transactions: int
    """Transactions re-scored."""
    rejected: list[RejectedEvent]
    results: list[ResultBrief]
    """The touched transactions' new results (first 100)."""


# ------------------------------------------------------------------ actuals


class ActualIn(BaseModel):
    industry: str
    period: str = Field(description="YYYY-MM, in the industry's timezone.")
    pool: str
    amount: float = Field(ge=0)
    currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")
    capacity_units: float | None = Field(default=None, gt=0)


class PoolReconciliation(BaseModel):
    pool: str
    label: str | None
    category: str
    method: str
    driver_signals: list[str]
    """What the pool is shared by (capacity, by_driver) or measured from (measured pools)."""
    driver_labels: list[str]
    """The config's names for the cost drivers that draw on the pool."""
    actual: float | None
    attributed: float
    estimated: float
    idle: float | None
    """Unused capacity (allocated pools) or the unattributed gap (measured pools)."""
    coverage: float | None
    rate: float | None
    driver_units: float | None
    capacity_units: float | None
    trued_up: bool


class PeriodReconciliationOut(BaseModel):
    period: str
    actual: float
    attributed: float
    idle: float
    pools: list[PoolReconciliation]


class ReconciliationOut(BaseModel):
    industry: str
    currency: str
    periods: list[PeriodReconciliationOut]


# ------------------------------------------------------------------ transactions


class TransactionRowOut(BaseModel):
    transaction_id: str
    tenant: str
    industry: str
    ts: datetime
    day: str
    journey: str | None
    channel: str | None
    transaction_type: str
    handling_mode: str | None
    modality: str | None
    primary_team: str | None
    state: str
    outcome: str
    custom_label: str | None
    method: str
    confidence: float
    status: str
    cost_to_serve: float
    outcome_value: float
    net_value: float
    roi: float | None
    waste: float
    config_version: int


class TransactionPage(BaseModel):
    items: list[TransactionRowOut]
    total: int
    next_cursor: str | None


class CostLineOut(BaseModel):
    driver: str
    label: str | None
    category: str
    provenance: str
    owner_team: str | None
    pool: str | None
    units: float | None
    signal: str | None
    """The signal the units count (e.g. l1_minutes), so a receipt can name the unit."""
    rate: float | None
    amount: float
    original_amount: float | None
    original_currency: str | None


class EvidenceOut(BaseModel):
    field: str
    op: str
    value: Any
    """The rule's value."""
    actual: Any
    """What the transaction had."""
    held: bool
    text: str = ""
    """In words, with the value it had: `similarity between turns 0.91, at least 0.85 needed`."""


class RuleOut(BaseModel):
    id: str | None
    text: str
    """The rule in words, from the config's labels: `similarity between turns of at least 0.85`."""
    condition: str = ""
    """The rule as written: `loop_score >= 0.85`."""
    position: int | None = None
    """Its place in the ordered rules (1-based): the first match wins."""
    of: int | None = None
    evidence: list[EvidenceOut] = Field(default_factory=list)
    """The rule's conditions with the values this transaction actually had."""


class ValueRuleOut(BaseModel):
    id: str
    type: str
    outcome: str
    channel: str | None
    journey: str | None
    modality: str | None
    value: float | str


class HistoryEntry(BaseModel):
    seq: int
    trigger: str
    outcome: str
    custom_label: str | None
    method: str
    status: str
    cost_to_serve: float
    net_value: float
    roi: float | None
    config_version: int
    created_at: datetime


class JudgeProvenance(BaseModel):
    model: str
    at: str | None
    """An ISO time, or only the date for older batch answers."""
    live: bool
    """Asked by the API (live judging or "Ask the judge now"), not in a batch run."""
    latency_s: float | None


class ExchangeOut(BaseModel):
    """What was asked and what came back, by the config's own field names."""

    request_field: str | None
    request: str | None
    context: list[str] = Field(default_factory=list)
    """The other messages, after the request."""
    reply_field: str | None
    reply: str | None


class GuardOut(BaseModel):
    """The guard blocked the classifier's automatic call: the score crossed a line only
    because of how the person behaved afterwards; the text alone does not cross it."""

    crossed: str
    """success (below the success line) or wrong (at or above the wrong line)."""
    line: float
    text_p: float
    """The text-only twin's probability of wrong at the balanced prior."""
    text_prime: float | None
    """The twin's p' in traffic."""
    leans: str
    text_side: float


class ClassifierStep(BaseModel):
    """The classifier's reading: its chance of wrong (p', at the industry's wrong share)
    against the thresholds it was set with."""

    p_wrong: float
    lo: float | None
    """Below this it calls a reply a success on its own."""
    hi: float | None
    """From this it calls a reply wrong on its own (when automatic wrong calls are on)."""
    share: float | None
    """The share of wrong replies the thresholds were set at."""
    automatic_wrong: bool
    decided: bool
    """It decided on its own: outside the band."""
    leans: str
    model_version: str | None
    model_hash: str | None
    thresholds_known: bool
    """The thresholds are those of the model that read it (the current model)."""
    guard: GuardOut | None = None
    """When the guard blocked an automatic call: why it passed the reply on anyway."""


class JudgeStep(BaseModel):
    model: str
    at: str | None
    live: bool
    latency_s: float | None
    label: str
    confidence: float
    reason: str
    agreed: bool
    """It agreed with the classifier's leaning, so it decided; otherwise a person does."""


class PersonStep(BaseModel):
    label: str
    source: str
    author: str | None
    at: datetime
    reason: str | None


class TrailOut(BaseModel):
    """How the outcome was decided, step by step: a rule, the classifier, the judge, a
    person. Each present step happened; the last one present decided, unless it waits."""

    rule_decided: bool
    """A rule decided it (no classifier after it)."""
    hands_over: bool
    """The reply went to the classifier: the matched rule says verify_with_ml, or no rule
    matched and there was text."""
    classifier: ClassifierStep | None = None
    judge: JudgeStep | None = None
    person: PersonStep | None = None
    fallback: bool = False
    waiting_for: str | None = None
    """judge_or_person, person, or None when decided."""


class WeeklyOut(BaseModel):
    """The latest weekly summary for an industry."""

    industry: str
    week_from: date
    week_to: date
    text: str
    written_by: str
    """model (a free model wrote it, every number checked) or figures (the template)."""
    model: str | None
    note: str | None
    """Why the template's paragraph is shown, when it is."""


class JudgeStatusOut(BaseModel):
    """Live judging and the day's budget. The key itself is never returned."""

    live: bool
    """Whether the API asks the judge about new band items now."""
    key_set: bool
    remaining: int | None
    """Free model requests left today: OpenRouter's count less the requests it has not
    counted yet (key_lag), shared with judge-day."""
    key_remaining: int | None = None
    """What OpenRouter's /key says is left: an overestimate while it lags."""
    key_lag: int = 0
    """Requests taken off /key's count because it runs behind (JUDGE_KEY_LAG)."""
    limit: int | None
    used: int | None
    reserve: int
    max_per_hour: int
    sent_last_hour: int
    oldest_pending_s: float | None = None
    """How long the oldest item has waited to be asked: items expire after
    JUDGE_PENDING_MAX_AGE (30 min) and when the UTC day changes."""
    failed_last_hour: int = 0
    """Requests in the last hour that failed (an error, a timeout, a malformed answer):
    they count against the day like any other."""
    pending: int
    stopped: str | None
    """Why asking has stopped, if it has (the reserve, the hourly cap, a backoff after a
    failure, the day's limit)."""
    ask_blocked: str | None = None
    """Why "Ask the judge now" cannot work now, or None. A backoff after a failure stops
    automatic asking but not a person's click."""


class JudgeNowOut(BaseModel):
    status: str
    """judged, or waiting (the judge is off, stopped, failed or timed out)."""
    detail: str | None = None
    receipt: Receipt | None = None


class Receipt(TransactionRowOut):
    currency: str
    locale: str
    infra: float
    labour: float
    reason: str
    rule: RuleOut | None
    value_rule: ValueRuleOut | None
    cost_lines: list[CostLineOut]
    signals: dict[str, Any]
    missing_signals: list[str]
    event_count: int
    closed_by: str | None
    last_ts: datetime | None
    config_name: str
    config_hash: str
    model_version: str | None = None
    """The trained model that scored it, when the classifier was asked."""
    model_hash: str | None = None
    judge: JudgeProvenance | None = None
    """When the judge was asked: which model, when, how fast, batch or live."""
    p_wrong: float | None = None
    """The classifier's chance that the reply is wrong, when it read one: for a result
    still waiting, its leaning, not a decision."""
    trail: TrailOut | None = None
    """How the outcome was decided, step by step."""
    behaviour: dict[str, Any] = Field(default_factory=dict)
    """What the person did after the reply (rephrased, escalated, negative, recontacted),
    read through the config's own signal names (classification.ml.features.behaviour)."""
    exchange: ExchangeOut | None = None
    """What was asked and what came back, when the config names the fields."""
    judge_available: bool = False
    """Whether the judge can be asked about it: its config version has a judge (with a
    free model) and there is a reply to judge. Without one it waits for a person."""
    lineage: list[str]
    history: list[HistoryEntry]


class OutcomeChange(BaseModel):
    outcome: str = Field(description="A canonical outcome or one of the industry's custom labels.")
    reason: str | None = None
    author: str | None = None


class TotalsOut(BaseModel):
    count: int
    infra: float
    labour: float
    cost: float
    value: float
    """Signed: values less penalties."""
    gains: float
    """The value created: the sum of positive values."""
    penalties: float
    """The sum of penalties, as a negative number."""
    net: float
    roi: float | None
    successes: int
    open: int
    """Still open: they carry their cost so far but no outcome, value or penalty yet."""
    cost_per_success: float | None
    net_per_transaction: float | None
    waste: float


class RescoreOut(BaseModel):
    industry: str
    transactions: int
    before: TotalsOut
    after: TotalsOut


# ------------------------------------------------------------------ aggregates


class DimensionsOut(BaseModel):
    journeys: list[str]
    channels: list[str]
    teams: list[str]
    """Owner teams of cost lines plus primary teams."""
    primary_teams: list[str]
    transaction_types: list[str]
    modalities: list[str]
    handling_modes: list[str]
    outcomes: list[str]
    custom_labels: list[str]
    weeks: list[str]
    months: list[str]
    config_versions: list[int]
    """The config versions that scored these transactions."""
    last_day: str | None
    """The latest day with transactions: a month that ends before its last day is to date."""
    first_day: str | None = None
    """The earliest day with transactions: a month that starts after its first day says so."""


class GroupRow(BaseModel):
    key: dict[str, str | None]
    totals: TotalsOut
    previous: TotalsOut | None = None
    """The previous window like for like (see `SummaryOut.previous_basis`)."""
    previous_as_booked: TotalsOut | None = None


class PreviousBasis(BaseModel):
    """How the previous window is priced for the comparison."""

    version: int | None
    """The config version it is priced at: the one that priced the current window."""
    repriced: bool
    """True when it was booked under other versions and has been re-scored at `version`."""
    versions_as_booked: list[int]


class BandOutcome(BaseModel):
    count: int
    net: float


class BandOut(BaseModel):
    lo: float
    """Net return from this (inclusive)."""
    hi: float
    """Up to this (exclusive)."""
    count: int
    net: float
    by_outcome: dict[str, BandOutcome]
    open_low: bool = False
    """The first band also holds the transactions below its edge."""
    open_high: bool = False
    """The last band also holds the transactions above its edge."""


class BandSide(BaseModel):
    count: int
    net: float
    successes: int


class BandLeak(BaseModel):
    outcome: str
    net: float
    share: float | None
    """Of the money lost."""


class BandsOut(BaseModel):
    """The period's closed transactions in bands of net return: where money was made
    (above the line) and lost (below it)."""

    industry: str | None
    currency: str
    width: float | None
    bands: list[BandOut]
    made: BandSide
    lost: BandSide
    leak: BandLeak | None
    net: float
    cost: float
    roi: float | None
    p1: float | None
    """1st and 99th percentiles of net return: the ledger's row bars share this scale."""
    p99: float | None


class SummaryOut(BaseModel):
    industry: str | None
    currency: str | None
    group_by: list[str]
    period: str
    total: TotalsOut
    previous: TotalsOut | None
    """The same filters over the window just before (when from and to are set), like for
    like: at the prices of the version that priced the current window."""
    previous_as_booked: TotalsOut | None = None
    """The previous window as its results were booked, under their own versions."""
    previous_basis: PreviousBasis | None = None
    rows: list[GroupRow]


class TimeseriesPoint(BaseModel):
    bucket: str
    totals: TotalsOut
    loop_rate: float | None
    cost_per_transaction: float | None


class TimeseriesOut(BaseModel):
    industry: str | None
    currency: str | None
    period: str
    points: list[TimeseriesPoint]


class OutcomeEconomicsRow(BaseModel):
    outcome: str
    count: int
    share: float
    avg_cost: float
    avg_value: float
    avg_net: float
    total_cost: float
    total_net: float
    net_multiple: float | None
    """Average net per transaction over the baseline's: how many times worse."""
    value_multiple: float | None
    """Average value or penalty over the baseline's, e.g. a loop's penalty is 5x an error's."""


class OpenOut(BaseModel):
    count: int
    share: float
    cost: float
    """Their cost so far; no value or penalty until they close."""


class FlowRow(BaseModel):
    channel: str | None
    journey: str | None
    outcome: str
    """One of the five canonical outcomes, or "open" (no outcome yet)."""
    totals: TotalsOut
    provisional: int
    """Of `totals.count`, how many are provisional: decided but waiting for the judge or a
    person. They count like every other transaction, as on every page."""


class FlowsOut(BaseModel):
    """Channel to journey to outcome, one row per combination seen in the data."""

    industry: str | None
    currency: str | None
    total: TotalsOut
    provisional: int
    rows: list[FlowRow]


class OutcomesOut(BaseModel):
    industry: str | None
    currency: str | None
    baseline: str
    rows: list[OutcomeEconomicsRow]
    """Closed transactions, by outcome. Shares are of every transaction, open included."""
    open: OpenOut


class HandlingModeRow(BaseModel):
    handling_mode: str | None
    totals: TotalsOut
    success_rate: float | None
    recommended: bool
    """The mode with the best net return per transaction in this segment."""


class HandlingModesOut(BaseModel):
    industry: str | None
    currency: str | None
    rows: list[HandlingModeRow]


class TeamRow(BaseModel):
    team: str | None
    totals: TotalsOut


class TeamsOut(BaseModel):
    industry: str | None
    currency: str | None
    split: str
    """How a transaction's value is shared: cost_share or primary."""
    rows: list[TeamRow]
    total: TotalsOut


class DriverRow(BaseModel):
    driver: str
    label: str | None
    category: str
    amount: float


class DriversOut(BaseModel):
    industry: str | None
    currency: str | None
    rows: list[DriverRow]
    """Largest first."""


class DataQualityOut(BaseModel):
    transactions: int
    cost_by_provenance: dict[str, float]
    """Measured (from signals), estimated (no bill yet) and allocated (from real bills)."""
    missing_signals: int
    open: int
    fallback: int
    needs_review: int
    unknown_types: dict[str, int]
    unknown_channels: dict[str, int]
    duplicates_ignored: int


# ------------------------------------------------------------------ ml


class ClassMetric(BaseModel):
    precision: float
    recall: float
    f1: float
    support: int


class AutomaticCalls(BaseModel):
    """The classifier's automatic wrong calls on held-out simulated traffic, which is
    already at the real share of wrong replies (scripts/evaluate.py)."""

    calls: int
    right: int
    precision: float | None
    interval: list[float] | None = None
    """95% Wilson interval."""
    recall: float | None = None
    source: str = "held-out simulated traffic"


class TrafficChecks(BaseModel):
    automatic: AutomaticCalls
    test_interval_at_prior: list[float] | None = None
    inside: bool | None = False
    """Whether the traffic precision is inside the test split's interval; None where the
    industry's automatic wrong calls are off, so there is nothing to check."""


class Evaluation(BaseModel):
    """The whole classification chain on the held-out set (scripts/evaluate.py)."""

    transactions: int
    accuracy: float
    macro_f1: float
    per_class: dict[str, ClassMetric]
    confusion: dict[str, dict[str, int]]
    """Rows are the true outcome, columns what was decided."""
    decided_by: dict[str, float]
    model: str
    loop_similarity: str
    held_out_templates: int
    checks: TrafficChecks | None = None


class Figure(BaseModel):
    """One evaluation figure with its 95% bootstrap interval (resampling templates)."""

    value: float | None
    low: float | None = None
    high: float | None = None


class JudgeEval(BaseModel):
    """The LLM judge on the same held-out test split (scripts/evaluate_judge.py)."""

    model: str
    f1_wrong: float
    agreement_in_band: float | None
    automatic_with_judge: float
    accuracy_with_judge: float | None
    review_share: float
    cost_per_call: float | None
    currency: str


class NestedCheck(BaseModel):
    """Automatic wrong calls on templates the thresholds never saw: per training fold,
    the calibrator and thresholds fitted on the other folds and applied to it, pooled
    over folds and draws, at the expected share."""

    precision: float | None
    """None when nothing was called wrong."""
    recall: float | None
    calls: int
    right_calls: int
    min_precision: float
    on: bool
    """Whether automatic wrong calls are on for this industry."""


class ClassifierEval(BaseModel):
    """The wrong classifier on held-out templates, for one industry (docs/ml.md)."""

    version: str
    chosen: str
    examples: int
    templates: int
    calibration: str
    lo: float
    hi: float
    """Below `lo` it calls success, at or above `hi` wrong; between goes to the judge."""
    pr_auc: Figure
    brier: Figure
    precision_wrong: Figure
    """Precision of the automatic wrong calls."""
    recall_wrong: Figure
    automatic: Figure
    """Share decided without the judge or a person."""
    misattributed_per_1000: Figure
    """Money the automatic mistakes misattribute, per 1,000 transactions, in `currency`."""
    misattributed_with_band_per_1000: Figure | None = None
    """The same, also counting the band's provisional leanings (booked before the judge or
    a person decides). No interval."""
    currency: str
    judge: JudgeEval | None = None
    expected_wrong_share: float | None = None
    """The share of wrong replies the figures are stated at (the config's assumption)."""
    roc_auc: Figure | None = None
    automatic_wrong: bool = True
    """False when automatic wrong calls are off: the nested check failed, or no
    threshold reached the minimum precision. Nothing is called wrong automatically, and
    every reply that leans wrong goes to the judge or a person."""
    nested: NestedCheck | None = None
    """The nested precision check that switches automatic wrong calls per industry."""
    precision_exact: Figure | None = None
    """On the corpus test split: the automatic wrong calls' precision at the expected
    share, with an exact (Clopper-Pearson) interval that holds when no success was
    called wrong."""


class PriorMonth(BaseModel):
    """The month's wrong share as the scored replies themselves suggest it (EM), next to
    the share the config assumes."""

    month: str
    replies: int
    """Replies the classifier read."""
    assumed: float | None
    estimated: float | None
    low: float | None = None
    high: float | None = None
    """The estimate's 95% interval (Fisher information)."""
    differs: bool
    """The assumption lies more than 2 points outside the interval: it may need a new
    config version."""
    checked: bool = True
    """False when, on simulated traffic, EM missed the true share for this industry by
    more than 2 points: the estimate is shown, but never warns."""


class MlMetricsOut(BaseModel):
    industry: str
    evaluation: Evaluation | None
    """None until a model is trained and evaluated for the industry."""
    classifier: ClassifierEval | None = None
    decided_by: dict[str, int]
    """Live: how many current results each method decided (rule, ml, judge, human, fallback)."""
    judged_live: int = 0
    """Of the judge's decisions, how many it made live (the API asked as the transaction
    arrived, or on request); the rest come from batch runs (scripts/judge_day.py)."""
    waiting: dict[str, int] = {}
    """Of `decided_by`, the results still provisional (status needs_review), by method: the
    classifier's leanings in the band wait here for the judge or a person."""
    needs_review: int
    labels: int
    """People's labels so far: each one re-scores ROI and joins the training set."""
    judge_cost: float = 0.0
    """The judge's own cost on the filtered transactions, in the reporting currency."""
    prior: list[PriorMonth] = []
    """Each month's estimated wrong share against the assumption, oldest first."""


class ReviewItem(BaseModel):
    transaction_id: str
    tenant: str
    ts: datetime
    journey: str | None
    channel: str | None
    transaction_type: str
    outcome: str
    """The decision so far: what the classifier leans to (or the fallback's outcome)."""
    custom_label: str | None
    method: str
    confidence: float
    reason: str
    request: str | None
    """The message the reply answers, as the classifier and the judge read it: the first
    item of `classification.ml.features.request`."""
    context: list[str] = []
    """The person's other messages, in order, for context."""
    reply: str | None
    """What came back, from `signals.ml_text`."""
    p_wrong: float | None = None
    """The classifier's chance of wrong, when it read the reply."""
    classifier_leaned: str | None = None
    """When the judge decided and disagreed (method judge): the classifier's leaning, the
    other opinion a person weighs against the judge's (`outcome`, `confidence`)."""
    value_now: float = 0.0
    """The value or penalty it carries now, from its provisional outcome."""
    value_if_answered: float | None = None
    """The value or penalty the config would apply with the outcome set to success."""
    value_if_wrong: float | None = None
    """The same, with the outcome set to wrong."""
    judge_reason: str | None = None
    """The judge's own words, when it read the reply."""
    p_wrong_text: float | None = None
    """When the guard held it in the band: the text-only reading as a chance of wrong."""


class ReviewQueue(BaseModel):
    items: list[ReviewItem]
    total: int
    without_judge: int = 0
    """Of them, the classifier's band under config versions with no judge: these wait for
    a person whatever the judge's budget."""
    judge_disagreed: int = 0
    """Of them, read by the judge, which disagreed with the classifier's leaning."""
    not_read: int = 0
    """Of them, the classifier's band the judge has not read yet (its config has a judge)."""
    fallback: int = 0
    """Of them, left to the fallback by the rules."""
    at_stake: float = 0.0
    """Sum over every waiting item (not just this page) of |answered - wrong|: how much
    net return the labels can still move."""
    threshold: float | None
    """The industry's review_threshold: decisions below it wait here."""
    next_cursor: str | None


class ReviewLabel(BaseModel):
    outcome: str = Field(description="A canonical outcome or one of the industry's custom labels.")
    tenant: str = "default"
    author: str | None = None
    reason: str | None = None


# ------------------------------------------------------------------ insights


class ScenarioOut(BaseModel):
    id: str
    title: str
    segment: str
    """The segment in words, placed after a noun: `in the Billing journey`."""
    trigger: str | None
    """What the triggered transactions do, in words: `repeat a step twice or more`."""
    segment_filters: dict[str, str] | None
    """List filters for the segment's transactions, when the segment is that simple."""
    segment_count: int
    segment_net: float
    triggered: int
    trigger_share: float
    actual_net: float
    assumed: dict[str, str]
    assumed_net_per_transaction: float | None
    comparable: int
    saving: float


class AnomalyOut(BaseModel):
    day: str
    metric: str
    """net, loop_rate or cost_per_transaction."""
    value: float
    baseline: float
    z: float
    cause: str | None
    cause_share: float | None
    cause_baseline: float | None


class InsightsOut(BaseModel):
    industry: str
    currency: str
    scenarios: list[ScenarioOut]
    """The config's fixes, largest saving first."""
    anomalies: list[AnomalyOut]
    """Days that broke their trailing pattern, strongest first."""


# ------------------------------------------------------------------ preview


class PreviewRequest(BaseModel):
    yaml: str | None = Field(default=None, description="A draft's YAML, not yet saved.")
    version: int | None = Field(default=None, description="Or a saved draft version.")
    date_from: date | None = Field(default=None, alias="from")
    date_to: date | None = Field(default=None, alias="to")


class OutcomeImpactOut(BaseModel):
    outcome: str
    current: TotalsOut
    draft: TotalsOut


class ImpactOut(BaseModel):
    industry: str
    draft_version: int
    date_from: date
    date_to: date
    current: TotalsOut
    draft: TotalsOut
    changed: int
    by_outcome: list[OutcomeImpactOut]


def totals_out(t: Totals) -> TotalsOut:
    return TotalsOut(
        count=t.count,
        infra=t.infra,
        labour=t.labour,
        cost=t.cost,
        value=t.value,
        gains=t.gains,
        penalties=t.penalties,
        net=t.net,
        roi=t.roi,
        successes=t.successes,
        open=t.open,
        cost_per_success=t.cost_per_success,
        net_per_transaction=t.net_per_transaction,
        waste=t.waste,
    )
