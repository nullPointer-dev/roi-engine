"""`score(events, config) -> results`: the whole engine in one call.

For each transaction (events sharing a transaction_id):
  merge signals -> lifecycle -> derived signals (loops) -> derived dimensions
  -> handling mode -> classify -> cost lines -> value -> ROI and waste.
If actuals are given, allocated pools are then re-costed per period from the real
bills, estimated lines become allocated lines, and a reconciliation is produced.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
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
from roi_engine.classify import AbstainingClassifier, Classifier, classify
from roi_engine.compiled import CompiledConfig, compile_config
from roi_engine.config.resolve import ResolvedConfig
from roi_engine.costs import cost_lines as build_cost_lines
from roi_engine.costs import make_line, pool_units
from roi_engine.derive import derive_dimensions, handling_mode
from roi_engine.fx import to_reporting
from roi_engine.lifecycle import lifecycle_state
from roi_engine.loops import Similarity, difflib_similarity
from roi_engine.merge import merge_signals, sort_events
from roi_engine.models import (
    DERIVED_SIGNALS,
    Classification,
    CostLine,
    Event,
    Provenance,
    Result,
    State,
    Status,
    Transaction,
    as_utc,
)
from roi_engine.roi import roi, split_costs, waste
from roi_engine.signals import derived_signals, detect_loops, loop_sequence
from roi_engine.value import price


@dataclass(slots=True)
class ScoreReport:
    results: list[Result]
    reconciliation: list[ReconciliationLine] = field(default_factory=list)
    duplicates_ignored: int = 0


@dataclass(slots=True)
class _Scored:
    txn: Transaction
    ctx: dict[str, Any]
    classification: Classification
    loop_length: int
    lines: list[CostLine]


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


def _apply_actuals(
    scored: list[_Scored], cc: CompiledConfig, actuals: Sequence[Actual], true_up: bool
) -> list[ReconciliationLine]:
    cfg = cc.cfg
    latest: dict[tuple[str, str], Actual] = {}
    for a in actuals:
        latest[(a.pool, a.period)] = a  # later uploads win
    by_period: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(scored):
        by_period[period_of(s.txn.first_ts, cfg.timezone)].append(i)

    report: list[ReconciliationLine] = []
    for (pool_name, period), actual in sorted(latest.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        pool = cc.pools.get(pool_name)
        if pool is None:
            continue
        amount, _, _ = to_reporting(
            actual.amount, actual.currency or pool.currency, cfg.currency, cfg.fx
        )
        members = by_period.get(period, [])
        if pool.method == "measured":
            measured = sum(
                line.amount
                for i in members
                for line in scored[i].lines
                if line.pool == pool.name and line.provenance is Provenance.MEASURED
            )
            report.append(measured_line(pool, period, amount, measured))
            continue
        driver = cc.pool_driver.get(pool.name)
        units = {str(i): pool_units(pool, scored[i].ctx) for i in members}
        run = allocate(
            pool,
            amount,
            units,
            period=period,
            capacity_units=actual.capacity_units,
            true_up=true_up,
        )
        report.append(reconciliation_line(pool, run))
        if driver is None:
            continue
        for i in members:
            s = scored[i]
            kept = [ln for ln in s.lines if ln.pool != pool.name]
            share = run.shares.get(str(i), 0.0)
            if share:
                kept.append(
                    make_line(
                        cc,
                        driver=driver.name,
                        category=driver.category,
                        provenance=Provenance.ALLOCATED,
                        owner=driver.owner_team or pool.owner_team or s.txn.team,
                        amount=share,
                        currency=None,
                        units=units[str(i)],
                        rate=run.rate,
                        pool=pool.name,
                    )
                )
            s.lines = kept
    return report


def _status(state: State, c: Classification, lines: Sequence[CostLine]) -> Status:
    if state is State.OPEN:
        return Status.OPEN
    if c.needs_review:
        return Status.NEEDS_REVIEW
    if c.provisional or any(ln.provenance is Provenance.ESTIMATED for ln in lines):
        return Status.PROVISIONAL
    return Status.FINAL


def _result(s: _Scored, cc: CompiledConfig) -> Result:
    cfg = cc.cfg
    c = s.classification
    infra, labour = split_costs(s.lines)
    cost = infra + labour
    priced = price(s.ctx, c.outcome, c.custom_label, cc)
    net = priced.value - cost
    txn = s.txn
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
        waste=waste(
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
        signals=txn.signals,
        missing_signals=list(priced.missing),
        unknown_type=txn.unknown_type,
        unknown_channel=txn.unknown_channel,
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
) -> ScoreReport:
    cc = compile_config(config)
    clf = classifier or AbstainingClassifier()
    at = as_utc(now) if now else datetime.now(UTC)
    groups, duplicates = group_events(events)
    scored: list[_Scored] = []
    for group in groups.values():
        txn, ctx, loop_length = build_transaction(group, cc, at, similarity)
        c = classify(ctx, cc, clf)
        scored.append(_Scored(txn, ctx, c, loop_length, build_cost_lines(ctx, cc, txn.team)))
    report = _apply_actuals(scored, cc, actuals, true_up) if actuals else []
    return ScoreReport(
        results=[_result(s, cc) for s in scored],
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
) -> list[Result]:
    """Score every transaction in `events` under one resolved config."""
    return score_report(
        events, config, now=now, actuals=actuals, classifier=classifier, true_up=true_up
    ).results
