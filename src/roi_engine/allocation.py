"""Allocating real pooled costs (actuals) down to transactions, and reconciling.

Methods, per pool:
- capacity    time-driven activity-based costing. rate = bill / practical capacity;
              each transaction gets units x rate; unused capacity is the idle line.
              If usage exceeds capacity, the rate uses usage instead, so idle is
              never negative and nothing is over-attributed.
- by_driver   share of a driver signal. Spreads the whole bill: no idle line,
              unless no transaction used the driver at all.
- equal_split the bill / transactions.
- weighted    by per-transaction-type weights (default_weight for the rest).
- measured    never allocated: per_unit costs that name the pool in
              `reconcile_pool` are compared with the bill, and the gap is shown.

By construction attributed + idle = actual for every allocated pool. An optional
true-up scales the transactions' lines so the attributed total equals the bill.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from roi_engine.config.schema import CostPool


@dataclass(slots=True, frozen=True)
class Actual:
    """A period's real total for one pool (a monthly bill or payroll)."""

    period: str
    """YYYY-MM in the config's timezone."""
    pool: str
    amount: float
    currency: str | None = None
    capacity_units: float | None = None


@dataclass(slots=True)
class AllocationRun:
    period: str
    pool: str
    method: str
    actual: float
    """In the reporting currency."""
    driver_units: float
    capacity_units: float | None
    rate: float | None
    """Per driver unit, in the reporting currency."""
    attributed: float
    idle: float
    trued_up: bool
    shares: dict[str, float] = field(default_factory=dict)
    """transaction key -> allocated amount."""

    @property
    def coverage(self) -> float | None:
        return self.attributed / self.actual if self.actual else None


def allocate(
    pool: CostPool,
    actual: float,
    units: Mapping[str, float],
    *,
    period: str = "",
    capacity_units: float | None = None,
    true_up: bool = False,
) -> AllocationRun:
    """Split `actual` (reporting currency) over transactions by `units`."""
    if pool.method == "measured":
        raise ValueError(f"pool {pool.name!r} is measured and is never allocated")
    total_units = float(sum(units.values()))
    capacity: float | None = None
    rate: float | None = None
    shares: dict[str, float]

    if pool.method == "capacity":
        capacity = capacity_units or pool.capacity_units
        denom = max(capacity or 0.0, total_units)
        rate = actual / denom if denom > 0 else 0.0
        shares = {k: u * rate for k, u in units.items() if u}
    else:  # by_driver, equal_split, weighted: shares of the whole bill
        if total_units > 0:
            rate = actual / total_units
            shares = {k: actual * (u / total_units) for k, u in units.items() if u}
        else:
            shares = {}

    attributed = float(sum(shares.values()))
    trued_up = False
    if true_up and attributed > 0 and attributed != actual:
        # each line's share of what was attributed, times the bill: the same as scaling
        # by actual / attributed, without overflowing when attributed is tiny
        shares = {k: actual * (v / attributed) for k, v in shares.items()}
        attributed = float(sum(shares.values()))
        trued_up = True
    return AllocationRun(
        period=period,
        pool=pool.name,
        method=pool.method,
        actual=actual,
        driver_units=total_units,
        capacity_units=capacity,
        rate=rate,
        attributed=attributed,
        idle=actual - attributed,
        trued_up=trued_up,
        shares=shares,
    )


@dataclass(slots=True, frozen=True)
class ReconciliationLine:
    period: str
    pool: str
    category: str
    method: str
    actual: float
    attributed: float
    idle: float
    """Unused capacity for allocated pools; the unattributed gap for measured pools."""
    coverage: float | None
    rate: float | None
    driver_units: float
    capacity_units: float | None
    trued_up: bool


def reconciliation_line(pool: CostPool, run: AllocationRun) -> ReconciliationLine:
    return ReconciliationLine(
        period=run.period,
        pool=pool.name,
        category=pool.category.value,
        method=pool.method,
        actual=run.actual,
        attributed=run.attributed,
        idle=run.idle,
        coverage=run.coverage,
        rate=run.rate,
        driver_units=run.driver_units,
        capacity_units=run.capacity_units,
        trued_up=run.trued_up,
    )


def measured_line(
    pool: CostPool, period: str, actual: float, measured: float
) -> ReconciliationLine:
    return ReconciliationLine(
        period=period,
        pool=pool.name,
        category=pool.category.value,
        method="measured",
        actual=actual,
        attributed=measured,
        idle=actual - measured,
        coverage=measured / actual if actual else None,
        rate=None,
        driver_units=0.0,
        capacity_units=None,
        trued_up=False,
    )
