"""Insights from SQL rows: the config's scenarios with their savings, and anomalies."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import astuple, dataclass
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from roi_api.db.tables import ResultRow, TransactionRow
from roi_api.services import aggregates as agg
from roi_api.services.filters import Filters
from roi_engine.config.schema import IndustryConfig
from roi_engine.dsl import Condition
from roi_engine.insights import Anomaly, Record, ScenarioResult, anomalies, scenario

DIMS = ("journey", "channel", "transaction_type", "handling_mode", "modality", "primary_team")
DIRECTIONS = {"net": "low", "loop_rate": "high", "cost_per_transaction": "high"}


def records(session: Session, f: Filters) -> list[Record]:
    """Closed transactions in the filters, with their signals and dimensions."""
    cols = [getattr(ResultRow, d) for d in DIMS]
    q = f.apply(
        select(
            *cols,
            ResultRow.outcome,
            ResultRow.custom_label,
            ResultRow.net_value,
            ResultRow.cost_to_serve,
            TransactionRow.signals,
        ).join(
            TransactionRow,
            (TransactionRow.tenant == ResultRow.tenant)
            & (TransactionRow.transaction_id == ResultRow.transaction_id),
        )
    ).where(ResultRow.status != "open")
    out = []
    n = len(DIMS)
    for row in session.execute(q):
        outcome, custom, net, cost, signals = row[n:]
        ctx: dict[str, Any] = dict(signals or {})
        ctx.update(zip(DIMS, row[:n], strict=True))
        ctx.update(outcome=outcome, custom_label=custom)
        out.append(Record(ctx=ctx, net=net, cost=cost, outcome=outcome))
    return out


def segment_filters(cond: Condition) -> dict[str, str] | None:
    """A segment that is only `dim eq value` leaves (or all of them) as list filters,
    so a fix can link to its transactions; anything richer has no link."""
    leaves = cond.all_ if cond.all_ else [cond]
    out: dict[str, str] = {}
    for leaf in leaves:
        if leaf.field not in DIMS or leaf.op != "eq" or not isinstance(leaf.value, str):
            return None
        out[leaf.field] = leaf.value
    return out


_SCENARIOS: OrderedDict[tuple[object, ...], list[ScenarioResult]] = OrderedDict()


def scenarios(session: Session, f: Filters, cfg: IndustryConfig) -> list[ScenarioResult]:
    """Each scenario's saving. Kept per filters, config and the results' stamp (count and
    latest id), because re-reading a month of signals is the slowest page call on a
    small server, and the answer only changes when a result does."""
    if not cfg.insights.scenarios:
        return []
    stamp = tuple(
        session.execute(f.apply(select(func.count(ResultRow.id), func.max(ResultRow.id)))).one()
    )
    key = (astuple(f), cfg.model_dump_json(include={"insights"}), stamp)
    hit = _SCENARIOS.get(key)
    if hit is not None:
        _SCENARIOS.move_to_end(key)
        return hit
    rows = records(session, f)
    results = sorted((scenario(rows, s) for s in cfg.insights.scenarios), key=lambda r: -r.saving)
    _SCENARIOS[key] = results
    while len(_SCENARIOS) > 16:
        _SCENARIOS.popitem(last=False)
    return results


@dataclass(slots=True)
class Series:
    net: list[tuple[str, float]]
    loop_rate: list[tuple[str, float]]
    cost_per_transaction: list[tuple[str, float]]
    shares: dict[str, dict[str, float]]


def daily(session: Session, industry: str) -> Series:
    """Every day of the industry's history: the trailing windows reach before a period."""
    f = Filters(industry=industry)
    days = agg.group(session, f, ["period"], "day")
    loops = agg.loop_counts(session, f, "day")
    by_outcome = agg.group(session, f, ["period", "outcome"], "day")
    counts: dict[str, dict[str, int]] = defaultdict(dict)
    for (day, outcome), t in by_outcome.items():
        if outcome != "open":
            counts[str(day)][str(outcome)] = t.count
    ordered = sorted((str(k[0]), t) for k, t in days.items())
    return Series(
        net=[(d, t.net) for d, t in ordered],
        loop_rate=[(d, loops.get(d, 0) / t.count) for d, t in ordered if t.count],
        cost_per_transaction=[(d, t.cost / t.count) for d, t in ordered if t.count],
        shares={d: {o: n / sum(c.values()) for o, n in c.items()} for d, c in counts.items() if c},
    )


def find_anomalies(
    session: Session, f: Filters, cfg: IndustryConfig, industry: str
) -> list[Anomaly]:
    s = daily(session, industry)
    days = {d for d, _ in s.net}
    if f.date_from is not None:
        days = {d for d in days if d >= f.date_from.isoformat()}
    if f.date_to is not None:
        days = {d for d in days if d <= f.date_to.isoformat()}
    return anomalies(
        {"net": s.net, "loop_rate": s.loop_rate, "cost_per_transaction": s.cost_per_transaction},
        DIRECTIONS,  # type: ignore[arg-type]
        s.shares,
        window=cfg.insights.anomalies.window_days,
        z=cfg.insights.anomalies.z,
        days=days,
    )
