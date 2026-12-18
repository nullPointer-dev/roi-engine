"""Aggregates: dimensions, ROI summaries, time series, outcome economics, handling
modes, teams and data quality. Every endpoint takes the shared filters."""

from __future__ import annotations

from dataclasses import asdict
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import func, select

from roi_api.db.tables import CostLineRow, ResultRow
from roi_api.deps import SessionDep
from roi_api.routers.transactions import FiltersDep
from roi_api.schemas import (
    DataQualityOut,
    DimensionsOut,
    DriverRow,
    DriversOut,
    FlowRow,
    FlowsOut,
    GroupRow,
    HandlingModeRow,
    HandlingModesOut,
    OpenOut,
    OutcomeEconomicsRow,
    OutcomesOut,
    PreviousBasis,
    SummaryOut,
    TeamRow,
    TeamsOut,
    TimeseriesOut,
    TimeseriesPoint,
    totals_out,
)
from roi_api.services import aggregates as agg
from roi_api.services import like_for_like
from roi_api.services.configs import DbSource, live_version
from roi_engine.aggregate import OPEN, Totals, outcome_rows
from roi_engine.config.schema import IndustryConfig
from roi_engine.models import Outcome

router = APIRouter(tags=["roi"])
PeriodQ = Annotated[Literal["day", "week", "month"], Query()]


def _config(session: SessionDep, industry: str | None) -> IndustryConfig | None:
    if industry is None:
        return None
    live = live_version(DbSource(session).published(industry))
    if live is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"unknown industry {industry!r}")
    return live.config


def _bad(exc: ValueError) -> HTTPException:
    return HTTPException(status.HTTP_400_BAD_REQUEST, str(exc))


@router.get("/dimensions", response_model=DimensionsOut)
def dimensions(session: SessionDep, f: FiltersDep) -> DimensionsOut:
    """The journeys, channels, teams, types and modalities seen in the data, for the
    filters and pivots."""
    return DimensionsOut(**asdict(agg.dimensions(session, f)))


@router.get("/roi/summary", response_model=SummaryOut)
def summary(
    session: SessionDep,
    f: FiltersDep,
    group_by: str = Query("", description="Up to two of: " + ", ".join(agg.GROUPABLE)),
    period: PeriodQ = "day",
) -> SummaryOut:
    """Totals and ROI (sum of net over sum of cost) for any two dimensions, including
    owner team and time period, with the previous window for deltas. The previous
    window is compared like for like: re-priced under the version that priced the
    current one, with the as-booked figures alongside."""
    cfg = _config(session, f.industry)
    by = [d for d in group_by.split(",") if d]
    try:
        rows = agg.group(session, f, by, period) if by else {}
    except ValueError as exc:
        raise _bad(exc) from None
    prev = like_for_like.previous(session, f, by, period)
    ordered = sorted(rows.items(), key=lambda kv: -kv[1].cost)
    if "team" in by:
        by = ["team", *[d for d in by if d != "team"]]
    return SummaryOut(
        industry=f.industry,
        currency=cfg.currency if cfg else None,
        group_by=by,
        period=period,
        total=totals_out(agg.totals(session, f)),
        previous=totals_out(prev.total) if prev else None,
        previous_as_booked=totals_out(prev.as_booked) if prev else None,
        previous_basis=PreviousBasis(
            version=prev.version, repriced=prev.repriced, versions_as_booked=prev.versions_as_booked
        )
        if prev
        else None,
        rows=[
            GroupRow(
                key=dict(zip(by, key, strict=True)),
                totals=totals_out(t),
                previous=totals_out(prev.rows[key]) if prev and key in prev.rows else None,
                previous_as_booked=totals_out(prev.as_booked_rows[key])
                if prev and key in prev.as_booked_rows
                else None,
            )
            for key, t in ordered
        ],
    )


@router.get("/roi/flows", response_model=FlowsOut)
def flows(session: SessionDep, f: FiltersDep) -> FlowsOut:
    """Channel to journey to outcome: totals for every combination (open transactions
    under "open"), and how many of each are provisional, waiting for the judge or a
    person. The Flows page draws its Sankey and its biggest leaks from these rows."""
    cfg = _config(session, f.industry)
    rows = agg.flows(session, f)
    return FlowsOut(
        industry=f.industry,
        currency=cfg.currency if cfg else None,
        total=totals_out(agg.totals(session, f)),
        provisional=sum(w for _, _, w in rows),
        rows=[
            FlowRow(
                channel=k[0],
                journey=k[1],
                outcome=str(k[2]),
                totals=totals_out(t),
                provisional=w,
            )
            for k, t, w in sorted(rows, key=lambda r: -r[1].cost)
        ],
    )


@router.get("/roi/timeseries", response_model=TimeseriesOut)
def timeseries(session: SessionDep, f: FiltersDep, period: PeriodQ = "day") -> TimeseriesOut:
    """Per day, week or month in the industry's timezone: totals, loop rate and cost
    per transaction."""
    cfg = _config(session, f.industry)
    rows = agg.group(session, f, ["period"], period)
    loops = agg.loop_counts(session, f, period)
    points = [
        TimeseriesPoint(
            bucket=str(key[0]),
            totals=totals_out(t),
            loop_rate=loops.get(str(key[0]), 0) / t.count if t.count else None,
            cost_per_transaction=t.cost / t.count if t.count else None,
        )
        for key, t in sorted(rows.items(), key=lambda kv: str(kv[0][0]))
    ]
    return TimeseriesOut(
        industry=f.industry, currency=cfg.currency if cfg else None, period=period, points=points
    )


@router.get("/roi/outcomes", response_model=OutcomesOut)
def outcomes(session: SessionDep, f: FiltersDep, baseline: Outcome | None = None) -> OutcomesOut:
    """Outcome economics: per outcome the average cost, value or penalty and net, and
    multiples of a baseline outcome (default: the config's comparison.baseline_outcome)."""
    cfg = _config(session, f.industry)
    base = baseline or (cfg.comparison.baseline_outcome if cfg else Outcome.ERRORED)
    raw = {str(k[0]): t for k, t in agg.group(session, f, ["outcome"]).items()}
    still_open = raw.pop(OPEN, Totals())
    grouped = {Outcome(k): t for k, t in raw.items()}
    everything = sum(t.count for t in grouped.values()) + still_open.count
    return OutcomesOut(
        industry=f.industry,
        currency=cfg.currency if cfg else None,
        baseline=base.value,
        rows=[
            OutcomeEconomicsRow(
                outcome=row.outcome.value,
                count=row.count,
                share=row.share,
                avg_cost=row.avg_cost,
                avg_value=row.avg_value,
                avg_net=row.avg_net,
                total_cost=grouped[row.outcome].cost,
                total_net=grouped[row.outcome].net,
                net_multiple=row.net_multiple,
                value_multiple=row.value_multiple,
            )
            for row in outcome_rows(grouped, base, everything)
        ],
        open=OpenOut(
            count=still_open.count,
            share=still_open.count / everything if everything else 0.0,
            cost=still_open.cost,
        ),
    )


@router.get("/roi/handling-modes", response_model=HandlingModesOut)
def handling_modes(session: SessionDep, f: FiltersDep) -> HandlingModesOut:
    """AI only, AI then a person, or a person only: cost per success and net return per
    transaction for the same segment (filter by journey to compare like with like)."""
    cfg = _config(session, f.industry)
    rows = {k[0]: t for k, t in agg.group(session, f, ["handling_mode"]).items()}
    best = max(
        (m for m, t in rows.items() if m is not None and t.net_per_transaction is not None),
        key=lambda m: rows[m].net_per_transaction or 0.0,
        default=None,
    )
    return HandlingModesOut(
        industry=f.industry,
        currency=cfg.currency if cfg else None,
        rows=[
            HandlingModeRow(
                handling_mode=m,
                totals=totals_out(t),
                success_rate=t.successes / t.count if t.count else None,
                recommended=m == best and len(rows) > 1,
            )
            for m, t in sorted(rows.items(), key=lambda kv: str(kv[0]))
        ],
    )


@router.get("/roi/teams", response_model=TeamsOut)
def teams(
    session: SessionDep,
    f: FiltersDep,
    split: Annotated[Literal["cost_share", "primary"] | None, Query()] = None,
) -> TeamsOut:
    """Net return and ROI by owner team. Teams add up exactly to the overall total."""
    cfg = _config(session, f.industry)
    rule = split or (cfg.aggregation.team_value_split if cfg else "cost_share")
    rows = agg.team_group(session, f, [], split=rule)
    total = Totals()
    for t in rows.values():
        total.count += t.count
        total.infra += t.infra
        total.labour += t.labour
        total.value += t.value
        total.penalties += t.penalties
        total.waste += t.waste
        total.successes += t.successes
        total.open += t.open
    return TeamsOut(
        industry=f.industry,
        currency=cfg.currency if cfg else None,
        split=rule,
        rows=[
            TeamRow(team=k[0], totals=totals_out(t))
            for k, t in sorted(rows.items(), key=lambda kv: -kv[1].cost)
        ],
        total=totals_out(total),
    )


@router.get("/roi/drivers", response_model=DriversOut)
def drivers(session: SessionDep, f: FiltersDep) -> DriversOut:
    """Cost by cost driver (infra and labour lines), named by the config's labels."""
    cfg = _config(session, f.industry)
    names = {d.name: d.label for d in cfg.cost_drivers} if cfg else {}
    q = f.apply(
        select(CostLineRow.driver, CostLineRow.category, func.sum(CostLineRow.amount))
        .select_from(ResultRow)
        .join(CostLineRow, CostLineRow.result_id == ResultRow.id)
    ).group_by(CostLineRow.driver, CostLineRow.category)
    rows = [
        DriverRow(driver=d, label=names.get(d), category=c, amount=float(a or 0.0))
        for d, c, a in session.execute(q)
    ]
    return DriversOut(
        industry=f.industry,
        currency=cfg.currency if cfg else None,
        rows=sorted(rows, key=lambda r: -r.amount),
    )


@router.get("/data-quality", response_model=DataQualityOut)
def data_quality(session: SessionDep, f: FiltersDep) -> DataQualityOut:
    """How much cost is measured, estimated or allocated, and what needs attention."""
    return DataQualityOut(**asdict(agg.data_quality(session, f)))
