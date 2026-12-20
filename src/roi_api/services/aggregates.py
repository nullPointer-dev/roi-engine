"""Aggregates as SQL GROUP BYs over current results, in the engine's own types.

The engine's `aggregate` module is the reference implementation; a test checks that
these queries give the same numbers on the same data. Sums come from SQL, and the
ratios (ROI as sum(net) / sum(cost), cost per success) come from the engine's Totals.

Teams: cost groups by each cost line's owner team. With `cost_share`, a
transaction's value (and waste) is split in proportion to each team's share of its
cost; a transaction with no cost gives its value to its primary team. With
`primary`, the primary team gets all of it. Counts always use the primary team.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from sqlalchemy import ColumnElement, case, func, select
from sqlalchemy.orm import InstrumentedAttribute, Session

from roi_api.db.tables import CostLineRow, IngestCounterRow, ResultRow
from roi_api.services.filters import Filters
from roi_engine.aggregate import Totals

Period = Literal["day", "week", "month"]
Key = tuple[str | None, ...]
Col = ColumnElement[Any] | InstrumentedAttribute[Any]
GROUPABLE = (
    "journey",
    "channel",
    "transaction_type",
    "outcome",
    "custom_label",
    "modality",
    "handling_mode",
    "industry",
    "primary_team",
    "status",
    "method",
    "period",
    "team",
)

PENALTY = case((ResultRow.outcome_value < 0, ResultRow.outcome_value), else_=0.0)
IS_OPEN = ResultRow.status == "open"
SUCCESS = case(((ResultRow.outcome == "success") & ~IS_OPEN, 1), else_=0)
"""Open transactions have no outcome yet: never a success, grouped under "open"."""
OUTCOME = case((IS_OPEN, "open"), else_=ResultRow.outcome)
SUMS = (
    func.count(ResultRow.id),
    func.coalesce(func.sum(ResultRow.infra), 0.0),
    func.coalesce(func.sum(ResultRow.labour), 0.0),
    func.coalesce(func.sum(ResultRow.outcome_value), 0.0),
    func.coalesce(func.sum(PENALTY), 0.0),
    func.coalesce(func.sum(ResultRow.waste), 0.0),
    func.coalesce(func.sum(SUCCESS), 0),
    func.coalesce(func.sum(case((IS_OPEN, 1), else_=0)), 0),
)


def to_totals(row: Sequence[Any]) -> Totals:
    count, infra, labour, value, penalties, waste, successes, open_ = row
    return Totals(
        count=int(count),
        infra=float(infra),
        labour=float(labour),
        value=float(value),
        penalties=float(penalties),
        waste=float(waste),
        successes=int(successes),
        open=int(open_),
    )


def totals(session: Session, f: Filters) -> Totals:
    return to_totals(session.execute(f.apply(select(*SUMS))).one())


def _column(dim: str, period: Period) -> Col:
    if dim == "period":
        return {"day": ResultRow.day, "week": ResultRow.week, "month": ResultRow.month}[period]
    if dim not in GROUPABLE or dim == "team":
        raise ValueError(f"cannot group by {dim!r}; choose from {', '.join(GROUPABLE)}")
    if dim == "outcome":
        return OUTCOME
    col: Col = getattr(ResultRow, dim)
    return col


def group(
    session: Session, f: Filters, by: Sequence[str], period: Period = "day"
) -> dict[Key, Totals]:
    """Totals per combination of up to two dimensions (team goes through `team_group`)."""
    if len(by) > 2:
        raise ValueError("group by at most two dimensions")
    if "team" in by:
        return team_group(session, f, [d for d in by if d != "team"], period)
    cols = [_column(d, period) for d in by]
    q = f.apply(select(*cols, *SUMS)).group_by(*cols)
    return {tuple(row[: len(cols)]): to_totals(row[len(cols) :]) for row in session.execute(q)}


WAITING = case((ResultRow.status == "needs_review", 1), else_=0)


def flows(session: Session, f: Filters) -> list[tuple[Key, Totals, int]]:
    """Totals per channel, journey and outcome (open under "open"), with how many are
    provisional (waiting for the judge or a person): one GROUP BY over current results.
    The engine's `aggregate.flows` is the reference."""
    cols = [ResultRow.channel, ResultRow.journey, OUTCOME]
    q = f.apply(select(*cols, *SUMS, func.coalesce(func.sum(WAITING), 0))).group_by(*cols)
    return [(tuple(row[:3]), to_totals(row[3:-1]), int(row[-1])) for row in session.execute(q)]


def team_group(
    session: Session,
    f: Filters,
    other: Sequence[str],
    period: Period = "day",
    split: Literal["cost_share", "primary"] = "cost_share",
) -> dict[Key, Totals]:
    """Totals per owner team (and optionally one more dimension). Keys put team first."""
    extra = [_column(d, period) for d in other]
    out: dict[Key, Totals] = defaultdict(Totals)
    cost = func.nullif(ResultRow.cost_to_serve, 0.0)
    share = CostLineRow.amount / cost
    lines = f.apply(
        select(
            CostLineRow.owner_team,
            *extra,
            func.sum(case((CostLineRow.category == "infra", CostLineRow.amount), else_=0.0)),
            func.sum(case((CostLineRow.category == "labour", CostLineRow.amount), else_=0.0)),
            func.sum(ResultRow.outcome_value * share),
            func.sum(PENALTY * share),
            func.sum(ResultRow.waste * share),
        ).join(CostLineRow, CostLineRow.result_id == ResultRow.id)
    ).group_by(CostLineRow.owner_team, *extra)
    for team, *rest in session.execute(lines):
        keys, (infra, labour, value, penalties, waste) = rest[: len(extra)], rest[len(extra) :]
        t = out[(team, *keys)]
        t.infra += float(infra or 0.0)
        t.labour += float(labour or 0.0)
        if split == "cost_share":
            t.value += float(value or 0.0)
            t.penalties += float(penalties or 0.0)
            t.waste += float(waste or 0.0)

    primary = f.apply(
        select(
            ResultRow.primary_team,
            *extra,
            func.count(ResultRow.id),
            func.coalesce(func.sum(SUCCESS), 0),
            func.coalesce(func.sum(case((IS_OPEN, 1), else_=0)), 0),
            func.coalesce(func.sum(ResultRow.outcome_value), 0.0),
            func.coalesce(func.sum(PENALTY), 0.0),
            func.coalesce(func.sum(ResultRow.waste), 0.0),
            func.coalesce(
                func.sum(case((ResultRow.cost_to_serve <= 0, ResultRow.outcome_value), else_=0.0)),
                0.0,
            ),
            func.coalesce(func.sum(case((ResultRow.cost_to_serve <= 0, PENALTY), else_=0.0)), 0.0),
        )
    ).group_by(ResultRow.primary_team, *extra)
    for team, *rest in session.execute(primary):
        keys = rest[: len(extra)]
        count, successes, open_, value, penalties, waste, free_value, free_penalties = rest[
            len(extra) :
        ]
        t = out[(team, *keys)]
        t.count += int(count)
        t.successes += int(successes)
        t.open += int(open_)
        if split == "primary":
            t.value += float(value)
            t.penalties += float(penalties)
            t.waste += float(waste)
        else:  # a transaction with no cost has no cost to share its value by
            t.value += float(free_value)
            t.penalties += float(free_penalties)
    return dict(out)


@dataclass(slots=True)
class Dimensions:
    journeys: list[str]
    channels: list[str]
    teams: list[str]
    primary_teams: list[str]
    transaction_types: list[str]
    modalities: list[str]
    handling_modes: list[str]
    outcomes: list[str]
    custom_labels: list[str]
    weeks: list[str]
    months: list[str]
    config_versions: list[int]
    last_day: str | None
    first_day: str | None = None
    """The earliest day with transactions: where the data starts."""


def dimensions(session: Session, f: Filters) -> Dimensions:
    def distinct_values(col: Col) -> list[str]:
        q = f.apply(select(col).distinct()).where(col.is_not(None))
        return sorted(str(v) for (v,) in session.execute(q))

    owner = f.apply(
        select(CostLineRow.owner_team)
        .distinct()
        .join(ResultRow, CostLineRow.result_id == ResultRow.id)
    )
    owners = {str(v) for (v,) in session.execute(owner) if v is not None}
    primary = distinct_values(ResultRow.primary_team)
    return Dimensions(
        journeys=distinct_values(ResultRow.journey),
        channels=distinct_values(ResultRow.channel),
        teams=sorted(owners | set(primary)),
        primary_teams=primary,
        transaction_types=distinct_values(ResultRow.transaction_type),
        modalities=distinct_values(ResultRow.modality),
        handling_modes=distinct_values(ResultRow.handling_mode),
        outcomes=distinct_values(ResultRow.outcome),
        custom_labels=distinct_values(ResultRow.custom_label),
        weeks=distinct_values(ResultRow.week),
        months=distinct_values(ResultRow.month),
        last_day=session.scalar(f.apply(select(func.max(ResultRow.day)))),
        first_day=session.scalar(f.apply(select(func.min(ResultRow.day)))),
        config_versions=sorted(
            int(v) for (v,) in session.execute(f.apply(select(ResultRow.config_version).distinct()))
        ),
    )


def loop_counts(session: Session, f: Filters, period: Period) -> dict[str, int]:
    col = _column("period", period)
    q = f.apply(
        select(col, func.sum(case(((ResultRow.outcome == "looped") & ~IS_OPEN, 1), else_=0)))
    ).group_by(col)
    return {str(k): int(v or 0) for k, v in session.execute(q)}


@dataclass(slots=True)
class DataQuality:
    transactions: int
    cost_by_provenance: dict[str, float]
    missing_signals: int
    open: int
    fallback: int
    needs_review: int
    unknown_types: dict[str, int]
    unknown_channels: dict[str, int]
    duplicates_ignored: int


def data_quality(session: Session, f: Filters) -> DataQuality:
    prov = f.apply(
        select(CostLineRow.provenance, func.sum(CostLineRow.amount)).join(
            ResultRow, CostLineRow.result_id == ResultRow.id
        )
    ).group_by(CostLineRow.provenance)
    by_prov = {"measured": 0.0, "estimated": 0.0, "allocated": 0.0}
    for p, amount in session.execute(prov):
        by_prov[p] = float(amount or 0.0)

    dialect = session.get_bind().dialect.name
    length = func.jsonb_array_length if dialect == "postgresql" else func.json_array_length

    def count(*conditions: ColumnElement[bool]) -> int:
        return int(
            session.scalar(f.apply(select(func.count(ResultRow.id))).where(*conditions)) or 0
        )

    def unknown(flag: Col, col: Col) -> dict[str, int]:
        q = f.apply(select(col, func.count(ResultRow.id))).where(flag).group_by(col)
        return {str(k): int(v) for k, v in session.execute(q)}

    dup = select(func.coalesce(func.sum(IngestCounterRow.duplicates), 0))
    if f.industry:
        dup = dup.where(IngestCounterRow.industry == f.industry)
    if f.date_from:
        dup = dup.where(IngestCounterRow.day >= f.date_from.isoformat())
    if f.date_to:
        dup = dup.where(IngestCounterRow.day <= f.date_to.isoformat())
    return DataQuality(
        transactions=count(),
        cost_by_provenance=by_prov,
        missing_signals=count(length(ResultRow.missing_signals) > 0),
        open=count(ResultRow.state == "open"),
        fallback=count(ResultRow.method == "fallback"),
        needs_review=count(ResultRow.status == "needs_review"),
        unknown_types=unknown(ResultRow.unknown_type, ResultRow.transaction_type),
        unknown_channels=unknown(ResultRow.unknown_channel, ResultRow.channel),
        duplicates_ignored=int(session.scalar(dup) or 0),
    )
