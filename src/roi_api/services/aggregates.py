"""Aggregates as SQL GROUP BYs over current results, in the engine's own types.

The engine's `aggregate` module is the reference implementation; a test checks that
these queries give the same numbers on the same data. Sums come from SQL, and the
ratios (ROI as sum(net) / sum(cost), cost per success) come from the engine's Totals.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from roi_api.db.tables import ResultRow
from roi_api.services.filters import Filters
from roi_engine.aggregate import Totals

SUMS = (
    func.count(ResultRow.id),
    func.coalesce(func.sum(ResultRow.infra), 0.0),
    func.coalesce(func.sum(ResultRow.labour), 0.0),
    func.coalesce(func.sum(ResultRow.outcome_value), 0.0),
    func.coalesce(func.sum(ResultRow.waste), 0.0),
    func.coalesce(func.sum(case((ResultRow.outcome == "success", 1), else_=0)), 0),
)


def to_totals(row: Any) -> Totals:
    count, infra, labour, value, waste, successes = row
    return Totals(
        count=int(count),
        infra=float(infra),
        labour=float(labour),
        value=float(value),
        waste=float(waste),
        successes=int(successes),
    )


def totals(session: Session, f: Filters) -> Totals:
    return to_totals(session.execute(f.apply(select(*SUMS))).one())
