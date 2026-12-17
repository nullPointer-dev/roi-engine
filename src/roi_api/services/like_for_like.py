"""Like-for-like period comparison: the previous window at the current window's prices.

Comparing November with October as booked mixes two things: what the business did
and what the config says it is worth. When a new version changes a penalty, a rate
or a rule, October's results still carry the old prices. So the previous window is
re-scored, without saving, under the version that priced the current window, and the
change is read from that. The as-booked figures are kept alongside for the detail.

The previous window's transactions are chosen by the filters as booked, then
re-priced: the same transactions, at today's prices. Allocation rates and human
labels are the stored ones, as in the impact preview. Re-scored results are cached
until any result in that window changes or a new version prices the current one.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Sequence
from dataclasses import astuple, dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from roi_api.db.tables import ResultRow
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


_CACHE: OrderedDict[tuple[object, ...], list[Result]] = OrderedDict()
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
    industry = str(prev_f.industry)
    stamp = session.execute(
        prev_f.apply(select(func.count(ResultRow.id), func.max(ResultRow.id)))
    ).one()
    key = (astuple(prev_f), version, tuple(stamp))
    hit = _CACHE.get(key)
    if hit is not None:
        _CACHE.move_to_end(key)
        return hit
    keys = [
        (t, x)
        for t, x in session.execute(
            prev_f.apply(select(ResultRow.tenant, ResultRow.transaction_id))
        )
    ]
    config = DbSource(session).resolve(industry, version)
    batch = _score(session, industry, keys, config)
    _CACHE[key] = batch
    while len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    return batch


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
