"""Like-for-like period comparison: the previous window at the current window's prices.

Comparing November with October as booked mixes two things: what the business did
and what the config says it is worth. When a new version changes a penalty, a rate
or a rule, October's results still carry the old prices. So the previous window is
re-scored, without saving, under the version that priced the current window, and the
change is read from that. The as-booked figures are kept alongside for the detail.

The previous window's transactions are chosen by the filters as booked, then
re-priced: the same transactions, at today's prices. Allocation rates and human
labels are the stored ones, as in the impact preview. The whole window is re-priced
once and stored (`repriced`, filled at image build by `roi precompute`); any filter on
it reads from that. A stored window goes stale when any result in it changes.
"""

from __future__ import annotations

import gzip
import pickle
from collections import OrderedDict, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from roi_api.db.tables import RepricedRow, ResultRow
from roi_api.services.aggregates import Key, group, totals
from roi_api.services.configs import DbSource
from roi_api.services.filters import Filters
from roi_api.services.ml import classifier, judge, similarity
from roi_api.services.scoring import load_events, load_labels, load_rates
from roi_engine.aggregate import Period, Totals, key_fn, total
from roi_engine.aggregate import group as engine_group
from roi_engine.config.resolve import ResolvedConfig
from roi_engine.models import Outcome, Result, State
from roi_engine.pipeline import score_batch


@dataclass(slots=True)
class Previous:
    """The previous window, as booked and at the current window's prices."""

    total: Totals
    """At `version`'s prices: equal to `as_booked` when nothing needed re-pricing."""
    rows: dict[Key, Totals]
    as_booked: Totals
    as_booked_rows: dict[Key, Totals]
    version: int | None
    """The version the previous window is priced at here (the current window's)."""
    versions_as_booked: list[int]
    repriced: bool


_CACHE: OrderedDict[str, dict[tuple[str, str], Result]] = OrderedDict()
_CACHE_SIZE = 4


def current_version(session: Session, f: Filters) -> int | None:
    """The version that priced the current window: the latest one among its results."""
    if f.industry is None:
        return None  # several industries have no one version
    return session.scalar(f.apply(select(func.max(ResultRow.config_version))))


def previous(
    session: Session, f: Filters, by: Sequence[str] = (), period: Period = "day"
) -> Previous | None:
    prev_f = f.previous()
    if prev_f is None:
        return None
    booked = totals(session, prev_f)
    booked_rows = group(session, prev_f, by, period) if by and "period" not in by else {}
    versions = sorted(
        v for (v,) in session.execute(prev_f.apply(select(ResultRow.config_version).distinct()))
    )
    version = current_version(session, f)
    if version is None or not versions or versions == [version]:
        return Previous(booked, booked_rows, booked, booked_rows, version, versions, False)

    results = _rescored(session, prev_f, version)
    rows: dict[Key, Totals] = {}
    if booked_rows:
        others = [d for d in by if d != "team"]
        tz = DbSource(session).resolve(str(f.industry), version).config.timezone
        rows = (
            _team_rows(results, others, period, tz)
            if "team" in by
            else engine_group(results, by, period=period, tz=tz)
        )
    return Previous(total(results), rows, booked, booked_rows, version, versions, True)


def _rescored(session: Session, prev_f: Filters, version: int) -> list[Result]:
    """The filtered previous window at `version`'s prices: its transactions are chosen
    by the filters as booked, then read from the whole window's re-pricing."""
    if prev_f.industry is None or prev_f.date_from is None or prev_f.date_to is None:
        raise ValueError("a like-for-like window needs an industry and dates")
    window = repriced_window(session, prev_f.industry, prev_f.date_from, prev_f.date_to, version)
    keys = session.execute(prev_f.apply(select(ResultRow.tenant, ResultRow.transaction_id)))
    return [window[(t, x)] for t, x in keys if (t, x) in window]


def repriced_window(
    session: Session, industry: str, date_from: date, date_to: date, version: int
) -> dict[tuple[str, str], Result]:
    """Every transaction of the window, re-priced at `version`: from memory, else from
    the `repriced` table, else scored now and stored there. One scoring of the whole
    window serves every filter on it, which is what lets a small server answer any
    page without re-scoring a month."""
    base = Filters(industry=industry, date_from=date_from, date_to=date_to)
    count, last = session.execute(
        base.apply(select(func.count(ResultRow.id), func.max(ResultRow.id)))
    ).one()
    key = f"{industry}|{date_from}|{date_to}|v{version}|{count}|{last}"
    hit = _CACHE.get(key)
    if hit is not None:
        _CACHE.move_to_end(key)
        return hit
    row = session.get(RepricedRow, key)
    if row is not None:
        # Written by this application into its own database (roi precompute, or a
        # first use below): not data from outside.
        window: dict[tuple[str, str], Result] = pickle.loads(gzip.decompress(row.data))  # noqa: S301
    else:
        keys = [
            (t, x)
            for t, x in session.execute(
                base.apply(select(ResultRow.tenant, ResultRow.transaction_id))
            )
        ]
        config = DbSource(session).resolve(industry, version)
        window = {
            (r.tenant, r.transaction_id): _slim(r) for r in _score(session, industry, keys, config)
        }
        try:
            session.add(
                RepricedRow(
                    key=key,
                    industry=industry,
                    data=gzip.compress(pickle.dumps(window, protocol=pickle.HIGHEST_PROTOCOL)),
                )
            )
            session.commit()
        except SQLAlchemyError:  # another request stored it first, or a read-only store
            session.rollback()
    _CACHE[key] = window
    while len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    return window


def _slim(r: Result) -> Result:
    """What the comparison reads: everything but the raw signals."""
    r.signals = {}
    return r


def _score(
    session: Session, industry: str, keys: list[tuple[str, str]], config: ResolvedConfig
) -> list[Result]:
    report = score_batch(
        load_events(session, keys),
        {industry: [config]},
        rates=load_rates(session, [industry]),
        labels=load_labels(session, keys),
        similarity=similarity(),
        classifier=classifier(),
        judge=judge(),
    )
    return report.results


def _team_rows(
    results: Sequence[Result], others: Sequence[str], period: Period, tz: str
) -> dict[Key, Totals]:
    """Owner-team rows with the value split by cost share, as the SQL team grouping does:
    money by each cost line's team, counts by the primary team."""
    keyers = [key_fn(d, period, tz) for d in others]
    out: dict[Key, Totals] = defaultdict(Totals)
    for r in results:
        extra = tuple(k(r) for k in keyers)
        head = out[(r.primary_team, *extra)]
        head.count += 1
        if r.state is State.OPEN:
            head.open += 1
        else:
            head.successes += r.outcome is Outcome.SUCCESS
        cost = r.cost_to_serve
        if cost <= 0:
            head.value += r.outcome_value
            head.penalties += min(r.outcome_value, 0.0)
            continue
        for line in r.cost_lines:
            t = out[(line.owner_team, *extra)]
            share = line.amount / cost
            if line.category.value == "infra":
                t.infra += line.amount
            else:
                t.labour += line.amount
            t.value += r.outcome_value * share
            t.penalties += min(r.outcome_value, 0.0) * share
            t.waste += r.waste * share
    return dict(out)


def precompute(session: Session) -> list[str]:
    """Store the re-pricing behind every month a page can ask for: each industry's
    months, the last one to its last day of data, as the period select offers them.
    Run at image build, so the deployed server never re-scores a month on a page load."""
    from calendar import monthrange

    from roi_api.services.aggregates import dimensions

    done = []
    for (industry,) in session.execute(select(ResultRow.industry).distinct()):
        dims = dimensions(session, Filters(industry=industry))
        months = sorted(
            m
            for (m,) in session.execute(
                select(ResultRow.month).where(ResultRow.industry == industry).distinct()
            )
        )
        for m in months:
            y, mo = (int(x) for x in m.split("-"))
            start = date(y, mo, 1)
            end = date(y, mo, monthrange(y, mo)[1])
            last = date.fromisoformat(dims.last_day) if dims.last_day else None
            if last is not None and last < end:
                end = last
            prev = previous(session, Filters(industry=industry, date_from=start, date_to=end))
            if prev is not None and prev.repriced:
                done.append(f"{industry} {m}: previous window at v{prev.version}")
    return done
