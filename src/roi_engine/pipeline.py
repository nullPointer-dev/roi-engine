"""`score(events, config) -> results`: the whole engine in one call.

For each transaction (events sharing a transaction_id):
  merge signals -> lifecycle -> derived signals (loops) -> derived dimensions
  -> handling mode -> classify (or a person's label) -> cost lines -> value
  -> ROI and waste.
If actuals are given, allocated pools are then re-costed per period from the real
bills, estimated lines become allocated lines, and a reconciliation is produced.
If only stored allocation rates are given (a period reconciled earlier), they are
applied to the transactions in that period.

`score()` prices everything under one config. `score_batch()` takes every
industry's published versions and prices each transaction with its own
industry's config, picking the version in effect at its first event.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

from roi_engine.allocation import (
    Actual,
    ReconciliationLine,
    allocate,
    measured_line,
    reconciliation_line,
)
from roi_engine.classify import (
    AbstainingClassifier,
    Classifier,
    Judge,
    classify,
    human_classification,
    ml_text_of,
    reaches_classifier,
    request_of,
)
from roi_engine.compiled import CompiledConfig, compile_config
from roi_engine.config.resolve import ResolvedConfig
from roi_engine.config.select import select_version
from roi_engine.costs import cost_lines as build_cost_lines
from roi_engine.costs import make_line, pool_units
from roi_engine.derive import derive_dimensions, handling_mode
from roi_engine.fx import to_reporting
from roi_engine.lifecycle import lifecycle_state
from roi_engine.loops import Similarity, difflib_similarity
from roi_engine.loops.embedding import prepare as prepare_similarity
from roi_engine.loops.text import normalise
from roi_engine.merge import merge_signals, sort_events
from roi_engine.models import (
    DERIVED_SIGNALS,
    Category,
    Classification,
    CostLine,
    Event,
    Provenance,
    Result,
    State,
    Status,
    Transaction,
    Verdict,
    as_utc,
)
from roi_engine.roi import roi, split_costs, waste
from roi_engine.signals import derived_signals, detect_loops, loop_sequence
from roi_engine.value import Priced, price


@dataclass(slots=True)
class ScoreReport:
    results: list[Result]
    reconciliation: list[ReconciliationLine] = field(default_factory=list)
    duplicates_ignored: int = 0


@dataclass(slots=True)
class BatchReport:
    results: list[Result]
    reconciliation: dict[str, list[ReconciliationLine]] = field(default_factory=dict)
    """Per industry."""
    duplicates_ignored: int = 0
    unscored: list[Unscored] = field(default_factory=list)


@dataclass(slots=True, frozen=True)
class Unscored:
    tenant: str
    transaction_id: str
    industry: str
    reason: str


@dataclass(slots=True, frozen=True)
class HumanLabel:
    """An outcome a person decided (review, or a late outcome). Overrides classification."""

    outcome: str
    """A canonical outcome or one of the config's custom labels."""
    reason: str = "decided by a person"


TxnKey = tuple[str, str]
"""(tenant, transaction_id)."""
RateKey = tuple[str, str]
"""(pool, period)."""


@dataclass(slots=True)
class _Scored:
    txn: Transaction
    ctx: dict[str, Any]
    classification: Classification
    loop_length: int
    lines: list[CostLine]
    cc: CompiledConfig
    period: str


def _as_event(e: Event | Mapping[str, Any]) -> Event:
    return e if isinstance(e, Event) else Event.model_validate(e)


def group_events(
    events: Iterable[Event | Mapping[str, Any]],
) -> tuple[dict[tuple[str, str], list[Event]], int]:
    """Group by (tenant, transaction_id). A repeated event_id is ignored, never double-counted."""
    seen: set[str] = set()
    duplicates = 0
    groups: dict[tuple[str, str], list[Event]] = defaultdict(list)
    for raw in events:
        e = _as_event(raw)
        if e.event_id in seen:
            duplicates += 1
            continue
        seen.add(e.event_id)
        groups[(e.tenant, e.transaction_id)].append(e)
    return groups, duplicates


def _first(events: Sequence[Event], attr: str) -> Any:
    for e in events:
        v = getattr(e, attr)
        if v is not None:
            return v
    return None


def build_transaction(
    events: Sequence[Event],
    cc: CompiledConfig,
    now: datetime,
    similarity: Similarity = difflib_similarity,
) -> tuple[Transaction, dict[str, Any], int]:
    """Merge a transaction's events into one view. Returns (transaction, context, loop length)."""
    cfg = cc.cfg
    ordered = sort_events(events)
    merged = merge_signals(ordered, cfg.signals.merge)
    state, closed_by = lifecycle_state(ordered, cc.terminal, cc.idle_seconds, now)
    ld = cfg.signals.loop_detection
    items = loop_sequence(ordered, merged, ld) if ld else []
    loops = detect_loops(items, ld, similarity)
    signals = {k: v for k, v in merged.items() if k not in DERIVED_SIGNALS}
    signals.update(derived_signals(ordered, closed_by, loops))

    head = ordered[0]
    txn = Transaction(
        transaction_id=head.transaction_id,
        tenant=head.tenant,
        industry=head.industry,
        modality=_first(ordered, "modality"),
        transaction_type=head.transaction_type,
        journey=_first(ordered, "journey"),
        channel=_first(ordered, "channel"),
        team=_first(ordered, "team"),
        first_ts=head.timestamp,
        last_ts=ordered[-1].timestamp,
        event_count=len(ordered),
        signals=signals,
        state=state,
        closed_by=closed_by,
    )
    ctx = txn.context()
    derive_dimensions(ctx, cc.derive)
    txn.journey, txn.channel, txn.team = ctx["journey"], ctx["channel"], ctx["team"]
    txn.handling_mode = handling_mode(ctx, cc.handling)
    ctx["handling_mode"] = txn.handling_mode
    txn.unknown_type = txn.transaction_type not in cc.known_types
    txn.unknown_channel = (
        bool(cc.known_channels)
        and txn.channel is not None
        and (txn.channel not in cc.known_channels)
    )
    return txn, ctx, len(items)


def period_of(ts: datetime, tz: str) -> str:
    """The YYYY-MM month a timestamp falls in, in the config's timezone."""
    return ts.astimezone(ZoneInfo(tz)).strftime("%Y-%m")


def _pool_owner(cc: CompiledConfig, pool_name: str) -> tuple[Any, Any] | None:
    pool = cc.pools.get(pool_name)
    driver = cc.pool_driver.get(pool_name)
    if pool is None or driver is None:
        return None
    return pool, driver


def _allocated_line(
    s: _Scored,
    pool_name: str,
    amount: float,
    units: float,
    rate: float | None,
    provenance: Provenance = Provenance.ALLOCATED,
) -> CostLine | None:
    found = _pool_owner(s.cc, pool_name)
    if found is None or not amount:
        return None
    pool, driver = found
    return make_line(
        s.cc,
        driver=driver.name,
        category=driver.category,
        provenance=provenance,
        owner=driver.owner_team or pool.owner_team or s.txn.team,
        amount=amount,
        currency=None,
        units=units,
        rate=rate,
        pool=pool_name,
    )


def _replace_pool_line(s: _Scored, pool_name: str, line: CostLine | None) -> None:
    kept = [ln for ln in s.lines if ln.pool != pool_name]
    if line is not None:
        kept.append(line)
    s.lines = kept


def _apply_actuals(
    scored: Sequence[_Scored], actuals: Sequence[Actual], true_up: bool
) -> tuple[list[ReconciliationLine], set[RateKey]]:
    """Allocate each bill over every transaction of the industry in its period.

    The transactions may have been priced by different config versions. The pool's
    definition (method, capacity) comes from the newest version in the period, and
    each transaction's driver units come from its own version.
    """
    latest: dict[RateKey, Actual] = {}
    for a in actuals:
        latest[(a.pool, a.period)] = a  # later uploads win
    by_period: dict[str, list[_Scored]] = defaultdict(list)
    for item in scored:
        by_period[item.period].append(item)

    report: list[ReconciliationLine] = []
    done: set[RateKey] = set()
    for (pool_name, period), actual in sorted(latest.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        members = by_period.get(period, [])
        owners = [m.cc for m in members if pool_name in m.cc.pools]
        if not owners:
            continue
        cc = max(owners, key=lambda c: c.resolved.version)
        pool = cc.pools[pool_name]
        cfg = cc.cfg
        amount, _, _ = to_reporting(
            actual.amount, actual.currency or pool.currency, cfg.currency, cfg.fx
        )
        done.add((pool_name, period))
        if pool.method == "measured":
            measured = sum(
                line.amount
                for m in members
                for line in m.lines
                if line.pool == pool_name and line.provenance is Provenance.MEASURED
            )
            report.append(measured_line(pool, period, amount, measured))
            continue
        units = {
            str(i): pool_units(m.cc.pools[pool_name], m.ctx) if pool_name in m.cc.pools else 0.0
            for i, m in enumerate(members)
        }
        run = allocate(
            pool,
            amount,
            units,
            period=period,
            capacity_units=actual.capacity_units,
            true_up=true_up,
        )
        report.append(reconciliation_line(pool, run))
        for i, m in enumerate(members):
            if pool_name in m.cc.pool_driver:
                line = _allocated_line(
                    m, pool_name, run.shares.get(str(i), 0.0), units[str(i)], run.rate
                )
                _replace_pool_line(m, pool_name, line)
    return report, done


def _apply_rates(
    scored: Sequence[_Scored], rates: Mapping[RateKey, float], skip: set[RateKey]
) -> None:
    """Price allocated lines from stored rates.

    A period reconciled earlier prices its late arrivals at its own rate (allocated).
    A period with no bill yet is estimated at the pool's latest reconciled rate from an
    earlier period, which tracks what the bills actually say far better than the
    config's estimate; the config estimate stays only for a pool never billed."""
    by_pool: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (pool_name, period), rate in rates.items():
        by_pool[pool_name].append((period, rate))
    for history in by_pool.values():
        history.sort()
    for m in scored:
        for pool_name in m.cc.pool_driver:
            key = (pool_name, m.period)
            if key in skip:
                continue
            if key in rates:
                rate, provenance = rates[key], Provenance.ALLOCATED
            else:
                earlier = [r for period, r in by_pool.get(pool_name, []) if period < m.period]
                if not earlier:
                    continue  # never billed: keep the config estimate
                rate, provenance = earlier[-1], Provenance.ESTIMATED
            units = pool_units(m.cc.pools[pool_name], m.ctx)
            _replace_pool_line(
                m,
                pool_name,
                _allocated_line(m, pool_name, units * rate, units, rate, provenance),
            )


def judge_line(v: Verdict, cc: CompiledConfig) -> CostLine:
    """The judge's own cost on the transaction it judged: its tokens at the configured
    price, converted into the reporting currency."""
    cfg = cc.cfg
    jc = cfg.classification.ml.judge
    amount, original, currency = to_reporting(v.cost, v.currency, cfg.currency, cfg.fx)
    return CostLine(
        driver="judge",
        category=Category.INFRA,
        provenance=Provenance.MEASURED,
        owner_team=jc.owner_team if jc else None,
        amount=amount,
        units=float(v.tokens_in + v.tokens_out),
        original_amount=original,
        original_currency=currency,
    )


def _status(state: State, c: Classification, lines: Sequence[CostLine]) -> Status:
    if state is State.OPEN:
        return Status.OPEN
    if c.needs_review:
        return Status.NEEDS_REVIEW
    if c.provisional or any(ln.provenance is Provenance.ESTIMATED for ln in lines):
        return Status.PROVISIONAL
    return Status.FINAL


def _result(s: _Scored) -> Result:
    cc = s.cc
    cfg = cc.cfg
    c = s.classification
    infra, labour = split_costs(s.lines)
    cost = infra + labour
    txn = s.txn
    # An open transaction has no outcome yet: it carries its cost so far, but no value,
    # penalty or waste until it closes.
    is_open = txn.state is State.OPEN
    priced = (
        Priced(value=0.0, rule_id=None) if is_open else price(s.ctx, c.outcome, c.custom_label, cc)
    )
    net = priced.value - cost
    return Result(
        transaction_id=txn.transaction_id,
        tenant=txn.tenant,
        industry=txn.industry,
        modality=txn.modality,
        transaction_type=txn.transaction_type,
        journey=txn.journey,
        channel=txn.channel,
        handling_mode=txn.handling_mode,
        ts=txn.first_ts,
        state=txn.state,
        closed_by=txn.closed_by,
        outcome=c.outcome,
        custom_label=c.custom_label,
        method=c.method,
        confidence=c.confidence,
        status=_status(txn.state, c, s.lines),
        rule_id=c.rule_id,
        reason=c.reason,
        value_rule_id=priced.rule_id,
        infra=infra,
        labour=labour,
        cost_to_serve=cost,
        outcome_value=priced.value,
        net_value=net,
        roi=roi(net, cost),
        waste=0.0
        if is_open
        else waste(
            c.outcome,
            cost,
            s.ctx,
            cfg.signals.turn_tokens,
            txn.signals.get("loop_start"),
            s.loop_length,
        ),
        primary_team=txn.team,
        config_name=cc.resolved.name,
        config_version=cc.resolved.version,
        config_hash=cc.resolved.hash,
        cost_lines=s.lines,
        model_version=c.model.version if c.model else None,
        model_hash=c.model.hash if c.model else None,
        p_wrong=c.p_wrong,
        guard=c.guard,
        verdict=c.verdict,
        signals=txn.signals,
        missing_signals=list(priced.missing),
        unknown_type=txn.unknown_type,
        unknown_channel=txn.unknown_channel,
        last_ts=txn.last_ts,
    )


def _score_groups(
    groups: Mapping[TxnKey, Sequence[Event]],
    pick: Callable[[Event], ResolvedConfig | None],
    *,
    now: datetime | None,
    classifier: Classifier | None,
    similarity: Similarity,
    labels: Mapping[TxnKey, HumanLabel],
    judge: Judge | None = None,
) -> tuple[list[_Scored], list[Unscored]]:
    clf = classifier or AbstainingClassifier()
    at = as_utc(now) if now else datetime.now(UTC)
    built = []
    unscored: list[Unscored] = []
    for key, group in groups.items():
        head = min(group, key=lambda e: (e.timestamp, e.event_id))
        config = pick(head)
        if config is None:
            unscored.append(
                Unscored(key[0], key[1], head.industry, "no published config for this industry")
            )
            continue
        cc = compile_config(config)
        built.append((key, cc, *build_transaction(group, cc, at, similarity)))

    prepare = getattr(clf, "prepare", None)
    if prepare is not None:  # only what a rule hands to the classifier
        texts = [
            (t, ctx)
            for key, cc, _, ctx, _ in built
            if key not in labels and (t := ml_text_of(ctx, cc)) and reaches_classifier(ctx, cc)
        ]
        if texts:
            prepare(texts)
    _prepare_judge(judge, clf, built, labels)

    scored: list[_Scored] = []
    for key, cc, txn, ctx, loop_length in built:
        label = labels.get(key)
        c = (
            human_classification(label.outcome, label.reason, cc)
            if label
            else classify(ctx, cc, clf, judge)
        )
        lines = build_cost_lines(ctx, cc, txn.team)
        if c.verdict is not None:
            lines.append(judge_line(c.verdict, cc))
        scored.append(
            _Scored(
                txn,
                ctx,
                c,
                loop_length,
                lines,
                cc,
                period_of(txn.first_ts, cc.cfg.timezone),
            )
        )
    return scored, unscored


def _prepare_judge(
    judge: Judge | None,
    clf: Classifier,
    built: Sequence[tuple[TxnKey, CompiledConfig, Transaction, dict[str, Any], int]],
    labels: Mapping[TxnKey, HumanLabel],
) -> None:
    """Hand a judge every transaction that will land in the classifier's uncertain
    band, so it can ask about them together rather than one at a time."""
    hook = getattr(judge, "prepare", None)
    if hook is None:
        return
    band = []
    for key, cc, _, ctx, _ in built:
        text = ml_text_of(ctx, cc)
        if (
            text is None
            or key in labels
            or cc.cfg.classification.ml.judge is None
            or not reaches_classifier(ctx, cc)
        ):
            continue
        p = clf.predict(text, ctx)
        if p is not None and p.decided is False:
            band.append((request_of(ctx, cc), text, ctx, cc))
    if band:
        hook(band)


def _prime(
    similarity: Similarity,
    groups: Mapping[TxnKey, Sequence[Event]],
    pick: Callable[[Event], ResolvedConfig | None],
) -> None:
    """Hand an embedding similarity every text it will compare, so it encodes them in
    batches rather than one at a time. Field names come from each config."""
    if not hasattr(similarity, "prepare"):
        return
    texts: set[str] = set()
    for events in groups.values():
        rc = pick(events[0]) if events else None
        ld = rc.config.signals.loop_detection if rc else None
        if ld is None or ld.method != "embedding":
            continue
        for e in events:
            value = e.signals.get(ld.source)
            for t in value if isinstance(value, list) else [value]:
                if t is not None and str(t).strip():
                    texts.add(normalise(str(t)))
    prepare_similarity(similarity, sorted(texts))


def score_batch(
    events: Iterable[Event | Mapping[str, Any]],
    versions: Mapping[str, Sequence[ResolvedConfig]],
    *,
    now: datetime | None = None,
    actuals: Mapping[str, Sequence[Actual]] | None = None,
    rates: Mapping[str, Mapping[RateKey, float]] | None = None,
    labels: Mapping[TxnKey, HumanLabel] | None = None,
    classifier: Classifier | None = None,
    similarity: Similarity = difflib_similarity,
    true_up: bool = False,
    judge: Judge | None = None,
) -> BatchReport:
    """Score transactions from any number of industries.

    Each transaction is priced by its own industry's config (from the first event),
    in the version in effect at its first event. A transaction from before the first
    version uses the earliest version. One with no config at all is returned in
    `unscored`, never silently dropped.
    """

    def pick(head: Event) -> ResolvedConfig | None:
        candidates = versions.get(head.industry)
        if not candidates:
            return None
        chosen = select_version(candidates, head.timestamp)
        return chosen or min(candidates, key=lambda v: (v.config.effective_from, v.version))

    groups, duplicates = group_events(events)
    _prime(similarity, groups, pick)
    scored, unscored = _score_groups(
        groups,
        pick,
        now=now,
        classifier=classifier,
        similarity=similarity,
        labels=labels or {},
        judge=judge,
    )
    by_industry: dict[str, list[_Scored]] = defaultdict(list)
    for item in scored:
        by_industry[item.cc.resolved.name].append(item)
    reconciliation: dict[str, list[ReconciliationLine]] = {}
    for industry, items in by_industry.items():
        done: set[RateKey] = set()
        industry_actuals = (actuals or {}).get(industry, ())
        if industry_actuals:
            reconciliation[industry], done = _apply_actuals(items, industry_actuals, true_up)
        industry_rates = (rates or {}).get(industry)
        if industry_rates:
            _apply_rates(items, industry_rates, done)
    return BatchReport(
        results=[_result(s) for s in scored],
        reconciliation=reconciliation,
        duplicates_ignored=duplicates,
        unscored=unscored,
    )


def score_report(
    events: Iterable[Event | Mapping[str, Any]],
    config: ResolvedConfig,
    *,
    now: datetime | None = None,
    actuals: Sequence[Actual] = (),
    classifier: Classifier | None = None,
    similarity: Similarity = difflib_similarity,
    true_up: bool = False,
    labels: Mapping[TxnKey, HumanLabel] | None = None,
    judge: Judge | None = None,
) -> ScoreReport:
    """Score every transaction in `events` under one config, whatever industry the
    events name."""
    groups, duplicates = group_events(events)
    _prime(similarity, groups, lambda _head: config)
    scored, _ = _score_groups(
        groups,
        lambda _head: config,
        now=now,
        classifier=classifier,
        similarity=similarity,
        labels=labels or {},
        judge=judge,
    )
    report, _ = _apply_actuals(scored, actuals, true_up) if actuals else ([], set())
    return ScoreReport(
        results=[_result(s) for s in scored],
        reconciliation=report,
        duplicates_ignored=duplicates,
    )


def score(
    events: Iterable[Event | Mapping[str, Any]],
    config: ResolvedConfig,
    *,
    now: datetime | None = None,
    actuals: Sequence[Actual] = (),
    classifier: Classifier | None = None,
    true_up: bool = False,
    judge: Judge | None = None,
) -> list[Result]:
    """Score every transaction in `events` under one resolved config."""
    return score_report(
        events,
        config,
        now=now,
        actuals=actuals,
        classifier=classifier,
        true_up=true_up,
        judge=judge,
    ).results
