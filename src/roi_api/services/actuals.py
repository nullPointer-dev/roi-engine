"""Actuals (real monthly bills) and reconciliation.

Recording a bill re-allocates its whole period: every transaction of that industry
whose first event falls in the period is re-scored with the period's latest bills,
estimated lines become allocated lines, and the allocation run is stored. Its rate
then prices transactions that arrive later in that period.

Reconciliation is computed live from the current cost lines, so it always matches
what the transactions actually carry: actual vs attributed, coverage, and the idle
(or unattributed) remainder on its own line.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from roi_api.db.tables import ActualRow, AllocationRow, CostLineRow, ResultRow, TransactionRow
from roi_api.services.configs import ConflictError, DbSource, NotFoundError, live_version
from roi_api.services.ml import classifier, judge, similarity
from roi_api.services.scoring import load_events, load_labels, load_rates, persist
from roi_engine.allocation import Actual
from roi_engine.config import ConfigError
from roi_engine.config.schema import PerUnitDriver
from roi_engine.pipeline import score_batch

PERIOD = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


@dataclass(slots=True, frozen=True)
class ActualIn:
    industry: str
    period: str
    pool: str
    amount: float
    currency: str | None = None
    capacity_units: float | None = None


def record(
    session: Session, items: list[ActualIn], *, true_up: bool = False, now: datetime | None = None
) -> list[tuple[str, str]]:
    """Store bills and re-allocate every (industry, period) they touch."""
    source = DbSource(session)
    problems: list[str] = []
    for i, a in enumerate(items):
        versions = source.published(a.industry)
        if not versions:
            problems.append(f"[{i}] unknown industry {a.industry!r}")
            continue
        if not PERIOD.match(a.period):
            problems.append(f"[{i}] period must look like 2026-11, not {a.period!r}")
        pools = {p.name: p for v in versions for p in v.config.cost_pools}
        pool = pools.get(a.pool)
        if pool is None:
            problems.append(f"[{i}] {a.industry} has no cost pool {a.pool!r}")
            continue
        cfg = versions[-1].config
        currency = a.currency or pool.currency or cfg.currency
        if currency != cfg.currency and currency not in cfg.fx:
            problems.append(f"[{i}] no fx rate from {currency} into {cfg.currency}")
        if a.amount < 0:
            problems.append(f"[{i}] amount cannot be negative")
    if problems:
        raise ConfigError("actuals", problems)
    for a in items:
        session.add(
            ActualRow(
                industry=a.industry,
                period=a.period,
                pool=a.pool,
                amount=a.amount,
                currency=a.currency,
                capacity_units=a.capacity_units,
            )
        )
    session.flush()
    touched = sorted({(a.industry, a.period) for a in items})
    for industry, period in touched:
        reallocate(session, industry, period, true_up=true_up, now=now, source=source)
    # Later months without bills are estimated from the latest reconciled rates: re-estimate them.
    for industry in sorted({i for i, _ in touched}):
        first = min(p for i, p in touched if i == industry)
        for period in unbilled_after(session, industry, first):
            reallocate(session, industry, period, now=now, source=source)
    return touched


def unbilled_after(session: Session, industry: str, period: str) -> list[str]:
    """Periods after `period` that hold transactions but no bills yet."""
    billed = {
        p
        for (p,) in session.execute(select(ActualRow.period).where(ActualRow.industry == industry))
    }
    held = session.execute(
        select(TransactionRow.period)
        .where(TransactionRow.industry == industry, TransactionRow.period > period)
        .distinct()
    )
    return sorted(p for (p,) in held if p and p not in billed)


def latest_actuals(session: Session, industry: str, period: str) -> list[Actual]:
    latest: dict[str, ActualRow] = {}
    for row in session.scalars(
        select(ActualRow)
        .where(ActualRow.industry == industry, ActualRow.period == period)
        .order_by(ActualRow.id)
    ):
        latest[row.pool] = row
    return [
        Actual(
            period=r.period,
            pool=r.pool,
            amount=r.amount,
            currency=r.currency,
            capacity_units=r.capacity_units,
        )
        for r in latest.values()
    ]


def reallocate(
    session: Session,
    industry: str,
    period: str,
    *,
    true_up: bool = False,
    now: datetime | None = None,
    source: DbSource | None = None,
) -> int:
    """Re-score every transaction of an industry in a period against its bills."""
    source = source or DbSource(session)
    keys = [
        (t, x)
        for t, x in session.execute(
            select(TransactionRow.tenant, TransactionRow.transaction_id).where(
                TransactionRow.industry == industry, TransactionRow.period == period
            )
        )
    ]
    versions = source.all_published()
    actuals = latest_actuals(session, industry, period)
    batch = score_batch(
        load_events(session, keys),
        versions,
        now=now,
        actuals={industry: actuals},
        rates=load_rates(session, [industry]),
        labels=load_labels(session, keys),
        true_up=true_up,
        similarity=similarity(),
        classifier=classifier(),
        judge=judge(),
    )
    persist(session, batch.results, versions, "actuals")
    for line in batch.reconciliation.get(industry, []):
        session.add(
            AllocationRow(
                industry=industry,
                period=line.period,
                pool=line.pool,
                category=line.category,
                method=line.method,
                actual=line.actual,
                driver_units=line.driver_units,
                capacity_units=line.capacity_units,
                rate=line.rate,
                attributed=line.attributed,
                idle=line.idle,
                trued_up=line.trued_up,
            )
        )
    session.commit()
    return len(batch.results)


def true_up(session: Session, industry: str, period: str, *, on: bool = True) -> int:
    """Re-run a period's allocation against the bills already stored, scaled to match
    them exactly (`on`) or not. No bill is recorded again."""
    if not latest_actuals(session, industry, period):
        raise ConflictError(f"{industry} has no bills for {period} to true up against")
    return reallocate(session, industry, period, true_up=on)


# ---------------------------------------------------------------- reconciliation


@dataclass(slots=True)
class PoolLine:
    pool: str
    label: str | None
    category: str
    method: str
    driver_signals: list[str]
    driver_labels: list[str]
    actual: float | None
    """None until a bill arrives for the period."""
    attributed: float
    estimated: float
    """Still-estimated cost on transactions (no bill yet)."""
    idle: float | None
    coverage: float | None
    rate: float | None
    driver_units: float | None
    capacity_units: float | None
    trued_up: bool


@dataclass(slots=True)
class PeriodReconciliation:
    period: str
    pools: list[PoolLine] = field(default_factory=list)

    @property
    def actual(self) -> float:
        return sum(p.actual or 0.0 for p in self.pools)

    @property
    def attributed(self) -> float:
        return sum(p.attributed for p in self.pools if p.actual is not None)

    @property
    def idle(self) -> float:
        return sum(p.idle or 0.0 for p in self.pools)


def reconciliation(
    session: Session, industry: str, period: str | None = None
) -> tuple[str, list[PeriodReconciliation]]:
    source = DbSource(session)
    versions = source.published(industry)
    live = live_version(versions)
    if live is None:
        raise NotFoundError(f"unknown industry {industry!r}")
    pools = {p.name: p for v in versions for p in v.config.cost_pools}
    signals: dict[str, list[str]] = defaultdict(list)
    for pool in pools.values():
        if pool.driver_signal:
            signals[pool.name].append(pool.driver_signal)
    labels: dict[str, list[str]] = defaultdict(list)
    for d in live.config.cost_drivers:
        if (
            isinstance(d, PerUnitDriver)
            and d.reconcile_pool
            and d.signal not in signals[d.reconcile_pool]
        ):
            signals[d.reconcile_pool].append(d.signal)
        target = d.reconcile_pool if isinstance(d, PerUnitDriver) else getattr(d, "pool", None)
        if target:
            labels[target].append(d.label or d.name.replace("_", " ").capitalize())

    runs: dict[tuple[str, str], AllocationRow] = {}
    q = select(AllocationRow).where(AllocationRow.industry == industry).order_by(AllocationRow.id)
    if period:
        q = q.where(AllocationRow.period == period)
    for row in session.scalars(q):
        runs[(row.period, row.pool)] = row

    sums: dict[tuple[str, str, str], float] = defaultdict(float)
    q2 = (
        select(
            ResultRow.month, CostLineRow.pool, CostLineRow.provenance, func.sum(CostLineRow.amount)
        )
        .join(CostLineRow, CostLineRow.result_id == ResultRow.id)
        .where(ResultRow.industry == industry, ResultRow.is_current, CostLineRow.pool.is_not(None))
        .group_by(ResultRow.month, CostLineRow.pool, CostLineRow.provenance)
    )
    if period:
        q2 = q2.where(ResultRow.month == period)
    for month, pool_name, provenance, amount in session.execute(q2):
        sums[(month, str(pool_name), provenance)] += float(amount or 0.0)

    periods = sorted({p for p, _ in runs} | {m for m, _, _ in sums})
    out = []
    for per in periods:
        rec = PeriodReconciliation(per)
        for name, pool in pools.items():
            run = runs.get((per, name))
            measured = pool.method == "measured"
            attributed = sums.get((per, name, "measured" if measured else "allocated"), 0.0)
            estimated = sums.get((per, name, "estimated"), 0.0)
            if run is None and attributed == 0 and estimated == 0:
                continue
            actual = run.actual if run else None
            rec.pools.append(
                PoolLine(
                    pool=name,
                    label=pool.label,
                    category=pool.category.value,
                    method=pool.method,
                    driver_signals=signals.get(name, []),
                    driver_labels=labels.get(name, []),
                    actual=actual,
                    attributed=attributed,
                    estimated=estimated,
                    idle=(actual - attributed) if actual is not None else None,
                    coverage=(attributed / actual) if actual else None,
                    rate=run.rate if run else None,
                    driver_units=run.driver_units if run else None,
                    capacity_units=run.capacity_units if run else None,
                    trued_up=run.trued_up if run else False,
                )
            )
        out.append(rec)
    return live.config.currency, out
