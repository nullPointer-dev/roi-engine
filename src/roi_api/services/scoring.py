"""Scoring with history: load a transaction's events, score them with the engine,
and write a new result version.

- Every event_id is stored once. A re-sent event is counted as a duplicate and
  ignored, so nothing is ever double-counted.
- A transaction is re-scored from all of its stored events whenever a new one
  arrives (multi-step merge), and on actuals, late outcomes, re-score requests
  and the idle sweep.
- While a transaction is open its provisional result is overwritten in place;
  once closed, every re-score inserts a new row (seq + 1) and keeps the old one.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, func, insert, select, tuple_, update
from sqlalchemy.orm import Session

from roi_api.db.bulk import bulk_insert, is_postgres, next_ids
from roi_api.db.tables import (
    AllocationRow,
    CostLineRow,
    EventRow,
    IngestCounterRow,
    LabelRow,
    ResultRow,
    TransactionRow,
    table,
)
from roi_api.services.configs import DbSource
from roi_api.services.judge import stored_answers
from roi_api.services.ml import classifier, judge, similarity
from roi_engine.aggregate import bucket
from roi_engine.config.resolve import ResolvedConfig
from roi_engine.models import Event, Result, State
from roi_engine.pipeline import BatchReport, HumanLabel, RateKey, TxnKey, period_of, score_batch

CHUNK = 500
Versions = Mapping[str, Sequence[ResolvedConfig]]


@dataclass(slots=True)
class Rejected:
    event_id: str | None
    reason: str
    line: int | None = None


@dataclass(slots=True)
class IngestSummary:
    accepted: int = 0
    duplicates: int = 0
    transactions: int = 0
    rejected: list[Rejected] = field(default_factory=list)
    results: list[Result] = field(default_factory=list)


def _chunks(items: Sequence[Any], size: int = CHUNK) -> Iterable[Sequence[Any]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


# ---------------------------------------------------------------- loading


def load_events(session: Session, keys: Sequence[TxnKey]) -> list[Event]:
    out: list[Event] = []
    for part in _chunks(list(keys)):
        rows = session.scalars(
            select(EventRow).where(tuple_(EventRow.tenant, EventRow.transaction_id).in_(part))
        )
        out.extend(
            Event.model_construct(
                event_id=r.event_id,
                transaction_id=r.transaction_id,
                tenant=r.tenant,
                industry=r.industry,
                modality=r.modality,
                transaction_type=r.transaction_type,
                journey=r.journey,
                channel=r.channel,
                team=r.team,
                timestamp=r.timestamp,
                signals=r.signals,
            )
            for r in rows
        )
    return out


def load_labels(session: Session, keys: Sequence[TxnKey]) -> dict[TxnKey, HumanLabel]:
    labels: dict[TxnKey, HumanLabel] = {}
    for part in _chunks(list(keys)):
        rows = session.scalars(
            select(LabelRow)
            .where(tuple_(LabelRow.tenant, LabelRow.transaction_id).in_(part))
            .order_by(LabelRow.id)
        )
        for r in rows:  # later labels win
            labels[(r.tenant, r.transaction_id)] = HumanLabel(
                r.label, r.reason or f"decided by a person ({r.source})"
            )
    return labels


def load_rates(session: Session, industries: Iterable[str]) -> dict[str, dict[RateKey, float]]:
    """The latest allocation rate per pool and period: how a reconciled period prices
    a transaction that arrives after its bill."""
    rates: dict[str, dict[RateKey, float]] = defaultdict(dict)
    rows = session.scalars(
        select(AllocationRow)
        .where(AllocationRow.industry.in_(list(industries)))
        .order_by(AllocationRow.id)
    )
    for r in rows:
        if r.rate is not None and r.method != "measured":
            rates[r.industry][(r.pool, r.period)] = r.rate
    return dict(rates)


# ---------------------------------------------------------------- persisting


def _tz_by_config(versions: Versions) -> dict[tuple[str, int], str]:
    return {(v.name, v.version): v.config.timezone for vs in versions.values() for v in vs}


def persist(session: Session, results: Sequence[Result], versions: Versions, trigger: str) -> None:
    """Write new result versions, their cost lines, and the merged transaction view."""
    if not results:
        return
    tz = _tz_by_config(versions)
    keys = [(r.tenant, r.transaction_id) for r in results]
    current: dict[TxnKey, tuple[int, int, str]] = {}
    for part in _chunks(keys):
        for rid, tenant, txn, seq, state in session.execute(
            select(
                ResultRow.id,
                ResultRow.tenant,
                ResultRow.transaction_id,
                ResultRow.seq,
                ResultRow.state,
            ).where(
                ResultRow.is_current, tuple_(ResultRow.tenant, ResultRow.transaction_id).in_(part)
            )
        ):
            current[(tenant, txn)] = (rid, seq, state)

    overwrite = [v[0] for v in current.values() if v[2] == State.OPEN.value]
    retire = [v[0] for v in current.values() if v[2] != State.OPEN.value]
    for part in _chunks(overwrite):
        session.execute(delete(CostLineRow).where(CostLineRow.result_id.in_(part)))
        session.execute(delete(ResultRow).where(ResultRow.id.in_(part)))
    for part in _chunks(retire):
        session.execute(update(ResultRow).where(ResultRow.id.in_(part)).values(is_current=False))

    result_rows: list[dict[str, Any]] = []
    txn_rows: list[dict[str, Any]] = []
    for r in results:
        key = (r.tenant, r.transaction_id)
        prev = current.get(key)
        seq = 1 if prev is None else (prev[1] if prev[2] == State.OPEN.value else prev[1] + 1)
        zone = tz[(r.config_name, r.config_version)]
        result_rows.append(
            {
                "tenant": r.tenant,
                "transaction_id": r.transaction_id,
                "is_current": True,
                "seq": seq,
                "trigger": trigger,
                "industry": r.industry,
                "modality": r.modality,
                "transaction_type": r.transaction_type,
                "journey": r.journey,
                "channel": r.channel,
                "handling_mode": r.handling_mode,
                "primary_team": r.primary_team,
                "ts": r.ts,
                "day": bucket(r.ts, "day", zone),
                "week": bucket(r.ts, "week", zone),
                "month": bucket(r.ts, "month", zone),
                "state": r.state.value,
                "closed_by": r.closed_by.value if r.closed_by else None,
                "outcome": r.outcome.value,
                "custom_label": r.custom_label,
                "method": r.method.value,
                "confidence": r.confidence,
                "status": r.status.value,
                "rule_id": r.rule_id,
                "reason": r.reason,
                "value_rule_id": r.value_rule_id,
                "infra": r.infra,
                "labour": r.labour,
                "cost_to_serve": r.cost_to_serve,
                "outcome_value": r.outcome_value,
                "net_value": r.net_value,
                "roi": r.roi,
                "waste": r.waste,
                "config_name": r.config_name,
                "config_version": r.config_version,
                "config_hash": r.config_hash,
                "model_version": r.model_version,
                "p_wrong": r.p_wrong,
                "guard": asdict(r.guard) if r.guard else None,
                "judge_model": r.verdict.model if r.verdict else None,
                "judge_at": r.verdict.at if r.verdict else None,
                "judge_live": r.verdict.live if r.verdict else None,
                "judge_latency_s": r.verdict.latency_s if r.verdict else None,
                "model_hash": r.model_hash,
                "missing_signals": r.missing_signals,
                "unknown_type": r.unknown_type,
                "unknown_channel": r.unknown_channel,
            }
        )
        txn_rows.append(
            {
                "tenant": r.tenant,
                "transaction_id": r.transaction_id,
                "industry": r.industry,
                "modality": r.modality,
                "transaction_type": r.transaction_type,
                "journey": r.journey,
                "channel": r.channel,
                "team": r.primary_team,
                "handling_mode": r.handling_mode,
                "first_ts": r.ts,
                "last_ts": r.last_ts or r.ts,
                "period": period_of(r.ts, zone),
                "event_count": int(r.signals.get("event_count", 1)),
                "signals": _json_safe(r.signals),
                "state": r.state.value,
                "closed_by": r.closed_by.value if r.closed_by else None,
                "unknown_type": r.unknown_type,
                "unknown_channel": r.unknown_channel,
            }
        )

    for part in _chunks(keys):
        session.execute(
            delete(TransactionRow).where(
                tuple_(TransactionRow.tenant, TransactionRow.transaction_id).in_(part)
            )
        )
    bulk_insert(session, table(TransactionRow), txn_rows)
    if is_postgres(session):
        ids = next_ids(session, table(ResultRow), len(result_rows))
        for rid, row in zip(ids, result_rows, strict=True):
            row["id"] = rid
        bulk_insert(session, table(ResultRow), result_rows)
    else:
        ids = list(
            session.scalars(
                insert(table(ResultRow)).returning(
                    table(ResultRow).c.id, sort_by_parameter_order=True
                ),
                result_rows,
            )
        )
    line_rows = [
        {
            "result_id": rid,
            "driver": ln.driver,
            "category": ln.category.value,
            "provenance": ln.provenance.value,
            "owner_team": ln.owner_team,
            "pool": ln.pool,
            "units": ln.units,
            "rate": ln.rate,
            "amount": ln.amount,
            "original_amount": ln.original_amount,
            "original_currency": ln.original_currency,
        }
        for rid, r in zip(ids, results, strict=True)
        for ln in r.cost_lines
    ]
    bulk_insert(session, table(CostLineRow), line_rows)


def _json_safe(signals: Mapping[str, Any]) -> dict[str, Any]:
    return {k: (v if not isinstance(v, datetime) else v.isoformat()) for k, v in signals.items()}


# ---------------------------------------------------------------- scoring


def rescore(
    session: Session,
    keys: Sequence[TxnKey],
    *,
    trigger: str,
    now: datetime | None = None,
    source: DbSource | None = None,
) -> BatchReport:
    """Re-score transactions from their stored events and persist new versions."""
    source = source or DbSource(session)
    versions = source.all_published()
    report = BatchReport(results=[])
    for part in _chunks(list(dict.fromkeys(keys)), 5000):
        events = load_events(session, part)
        industries = {e.industry for e in events}
        batch = score_batch(
            events,
            versions,
            now=now,
            rates=load_rates(session, industries),
            labels=load_labels(session, part),
            similarity=similarity(),
            classifier=classifier(),
            judge=judge().with_answers(stored_answers(session)),
        )
        persist(session, batch.results, versions, trigger)
        report.results.extend(batch.results)
        report.unscored.extend(batch.unscored)
    session.commit()
    return report


def ingest(
    session: Session, events: Sequence[Event], *, now: datetime | None = None
) -> IngestSummary:
    """Store new events (idempotently) and re-score every transaction they touch."""
    summary = IngestSummary()
    source = DbSource(session)
    known = set(source.industries())
    fresh: dict[str, Event] = {}
    dup_by_day: dict[tuple[str, str], int] = defaultdict(int)
    for e in events:
        if e.industry not in known:
            summary.rejected.append(
                Rejected(e.event_id, f"no published config for industry {e.industry!r}")
            )
        elif e.event_id in fresh:
            dup_by_day[(e.industry, e.timestamp.date().isoformat())] += 1
        else:
            fresh[e.event_id] = e
    for part in _chunks(list(fresh)):
        for (event_id,) in session.execute(
            select(EventRow.event_id).where(EventRow.event_id.in_(part))
        ):
            e = fresh.pop(event_id)
            dup_by_day[(e.industry, e.timestamp.date().isoformat())] += 1
    summary.duplicates = sum(dup_by_day.values())
    _count_duplicates(session, dup_by_day)
    if fresh:
        bulk_insert(
            session,
            table(EventRow),
            [
                {
                    "event_id": e.event_id,
                    "tenant": e.tenant,
                    "transaction_id": e.transaction_id,
                    "industry": e.industry,
                    "modality": e.modality,
                    "transaction_type": e.transaction_type,
                    "journey": e.journey,
                    "channel": e.channel,
                    "team": e.team,
                    "timestamp": e.timestamp,
                    "signals": e.signals,
                }
                for e in fresh.values()
            ],
        )
    summary.accepted = len(fresh)
    keys = list(dict.fromkeys((e.tenant, e.transaction_id) for e in fresh.values()))
    report = rescore(session, keys, trigger="ingest", now=now, source=source)
    # new band items join live judging, when it runs (a late import: it uses rescore)
    from roi_api.services import judge_live

    judge_live.notice(report.results)
    summary.transactions = len(report.results)
    summary.results = report.results
    return summary


def _count_duplicates(session: Session, counts: Mapping[tuple[str, str], int]) -> None:
    for (industry, day), n in counts.items():
        row = session.get(IngestCounterRow, (industry, day))
        if row is None:
            session.add(IngestCounterRow(industry=industry, day=day, duplicates=n))
        else:
            row.duplicates += n
    session.flush()


def sweep_idle(session: Session, *, now: datetime | None = None) -> int:
    """Re-score open transactions that may have passed their idle timeout.

    The engine decides whether each one closes; this only finds candidates. Seeded demo
    data is left alone: the seed already judged its idleness against the demo's end
    (DEMO_END_DATE), so results never depend on when the demo is run. A seeded
    transaction that receives a new event is judged by the clock from then on."""
    at = now or datetime.now(UTC)
    source = DbSource(session)
    keys: list[TxnKey] = []
    for industry, versions in source.all_published().items():
        idle = [
            v.config.lifecycle.idle_seconds for v in versions if v.config.lifecycle.idle_seconds
        ]
        if not idle:
            continue
        cutoff = at - timedelta(seconds=min(idle))
        keys += [
            (t, x)
            for t, x in session.execute(
                select(TransactionRow.tenant, TransactionRow.transaction_id)
                .join(
                    ResultRow,
                    (ResultRow.tenant == TransactionRow.tenant)
                    & (ResultRow.transaction_id == TransactionRow.transaction_id)
                    & ResultRow.is_current,
                )
                .where(
                    TransactionRow.industry == industry,
                    TransactionRow.state == State.OPEN.value,
                    TransactionRow.last_ts <= cutoff,
                    ResultRow.trigger != "seed",
                )
            )
        ]
    if not keys:
        return 0
    report = rescore(session, keys, trigger="idle", now=at, source=source)
    # a transaction closed by the idle timeout can land in the band like any other:
    # it joins live judging too
    from roi_api.services import judge_live

    judge_live.notice(report.results)
    return sum(1 for r in report.results if r.state is State.CLOSED)


def open_count(session: Session) -> int:
    return session.scalar(select(func.count()).where(TransactionRow.state == State.OPEN.value)) or 0
