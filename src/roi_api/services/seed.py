"""Seeding the demo: configs, 90 days of generated traffic, bills, and scored results.

The window ends on a fixed date (`DEMO_END_DATE`, at the end of that day in each
industry's timezone), not today, so the same seed gives the same data and the same
stories whenever it runs.

Every industry whose latest published version has a `simulation:` block gets data,
so an industry added from YAML alone is seeded with no code change. Each month is
scored on its own: a first pass measures what the month used, `plan_actuals` turns
that into the month's bills (completed months only), and a second pass allocates
those bills and is persisted. Events go in with bulk inserts.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import exists, select
from sqlalchemy.orm import Session

from roi_api.db.bulk import bulk_insert
from roi_api.db.tables import ActualRow, AllocationRow, EventRow, table
from roi_api.services import fingerprint
from roi_api.services.configs import DbSource, seed_from_dir
from roi_api.services.judge import stored_answers
from roi_api.services.ml import classifier, judge, similarity
from roi_api.services.scoring import persist
from roi_api.settings import get_settings
from roi_engine.config.resolve import ResolvedConfig
from roi_engine.pipeline import score_batch
from roi_engine.simulate import completed_periods, day_end, plan_actuals, simulate

CHUNK = 5000


@dataclass(slots=True)
class SeedSummary:
    skipped: bool = False
    rebuilt: bool = False
    """An earlier seed was wiped because its fingerprint no longer matched."""
    configs: list[str] = field(default_factory=list)
    industries: dict[str, int] = field(default_factory=dict)
    """Transactions per industry."""
    events: int = 0
    bills: int = 0
    labelled: int = 0
    seconds: float = 0.0


def has_data(session: Session) -> bool:
    return bool(session.scalar(select(exists().where(EventRow.event_id.is_not(None)))))


def insert_events(session: Session, events: Sequence[dict[str, Any]]) -> None:
    for i in range(0, len(events), CHUNK):
        bulk_insert(
            session,
            table(EventRow),
            [
                {
                    "event_id": e["event_id"],
                    "tenant": e.get("tenant", "default"),
                    "transaction_id": e["transaction_id"],
                    "industry": e["industry"],
                    "modality": e.get("modality"),
                    "transaction_type": e["transaction_type"],
                    "journey": e.get("journey"),
                    "channel": e.get("channel"),
                    "team": e.get("team"),
                    "timestamp": datetime.fromisoformat(e["timestamp"]),
                    "signals": e["signals"],
                }
                for e in events[i : i + CHUNK]
            ],
        )


def _latest_with_simulation(versions: Sequence[ResolvedConfig]) -> ResolvedConfig | None:
    for v in sorted(versions, key=lambda v: v.version, reverse=True):
        if v.config.simulation is not None:
            return v
    return None


def seed(
    session: Session,
    *,
    config_dir: Path,
    scale: float,
    days: int = 90,
    seed_value: int = 7,
    end_date: date | None = None,
    if_empty: bool = False,
    if_stale: bool = False,
    labelled_path: Path | None = None,
    industries: Sequence[str] | None = None,
) -> SeedSummary:
    started = time.perf_counter()
    summary = SeedSummary()
    settings = get_settings()
    last_day = end_date or settings.demo_end_date
    wanted = fingerprint.current(config_dir, settings.models_dir, scale, last_day, days)
    if if_stale:
        if has_data(session) and not fingerprint.is_stale(fingerprint.stored(session), wanted):
            summary.skipped = True
            return summary
        if has_data(session) or fingerprint.stored(session) is not None:
            fingerprint.wipe(session)
            summary.rebuilt = True
    summary.configs = seed_from_dir(session, config_dir)
    if if_empty and has_data(session):
        summary.skipped = True
        return summary
    versions = DbSource(session).all_published()
    labelled: list[dict[str, Any]] = []
    for industry, vs in sorted(versions.items()):
        if industries and industry not in industries:
            continue
        latest = _latest_with_simulation(vs)
        if latest is None:
            continue
        cfg = latest.config
        end = day_end(last_day, cfg.timezone)
        generated = simulate(industry, cfg, end=end, days=days, scale=scale, seed=seed_value)
        insert_events(session, generated.events)
        zone = ZoneInfo(cfg.timezone)
        by_txn: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in generated.events:
            by_txn[e["transaction_id"]].append(e)
        by_period: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for events in by_txn.values():
            first = min(datetime.fromisoformat(e["timestamp"]) for e in events)
            by_period[first.astimezone(zone).strftime("%Y-%m")].extend(events)
        rates: dict[tuple[str, str], float] = {}
        start = (end - timedelta(days=days - 1)).astimezone(zone).date()
        completed = completed_periods(start, end.astimezone(zone).date())
        for period, events in sorted(by_period.items()):
            bills = []
            if period in completed:
                measured = score_batch(
                    events,
                    {industry: vs},
                    now=end,
                    similarity=similarity(),
                    classifier=classifier(),
                    judge=judge().with_answers(stored_answers(session)),
                )
                bills = plan_actuals(
                    measured.results,
                    cfg,
                    periods={period: completed[period]},
                    scale=scale,
                    seed=seed_value,
                )
                for b in bills:
                    session.add(
                        ActualRow(
                            industry=industry,
                            period=b.period,
                            pool=b.pool,
                            amount=b.amount,
                            currency=b.currency,
                            capacity_units=b.capacity_units,
                        )
                    )
            # A month without bills is estimated from the rates of the months billed before it.
            report = score_batch(
                events,
                {industry: vs},
                now=end,
                actuals={industry: bills} if bills else None,
                rates={industry: dict(rates)},
                similarity=similarity(),
                classifier=classifier(),
                judge=judge().with_answers(stored_answers(session)),
            )
            persist(session, report.results, versions, "seed")
            for line in report.reconciliation.get(industry, []):
                if line.rate is not None and line.method != "measured":
                    rates[(line.pool, line.period)] = line.rate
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
            summary.bills += len(bills)
        session.commit()
        summary.industries[industry] = generated.transactions
        summary.events += len(generated.events)
        labelled.extend(generated.labelled)
    if labelled_path is not None:
        labelled_path.parent.mkdir(parents=True, exist_ok=True)
        labelled_path.write_text("".join(json.dumps(row) + "\n" for row in labelled))
        summary.labelled = len(labelled)
    if industries is None:  # a partial seed is not the demo the fingerprint describes
        stamp = getattr(classifier(), "stamp", None)
        fingerprint.save(
            session, {**wanted, "model_version": stamp.version if stamp is not None else None}
        )
    summary.seconds = time.perf_counter() - started
    return summary
