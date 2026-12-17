"""Cost drivers: turning signals and pooled costs into cost lines.

per_unit     signal x rate / per                    measured
rate_by_key  signal x rates[ctx[key]] / per         measured
fixed        a flat amount per transaction          measured
allocated    a share of a cost pool                 estimated until actuals arrive,
                                                    then allocated (see allocation.py)

A missing, zero or negative driver signal produces no line: negative units are bad
data, never a negative cost. Every line carries an owner team: the driver's, else
the pool's, else the transaction's own team. Amounts are converted into the reporting currency, and
the original amount is kept when a conversion happened.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from roi_engine.compiled import CompiledConfig
from roi_engine.config.schema import (
    AllocatedDriver,
    CostPool,
    FixedDriver,
    PerUnitDriver,
    RateByKeyDriver,
)
from roi_engine.fx import to_reporting
from roi_engine.models import Category, CostLine, Provenance


def _number(v: object) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


def pool_units(pool: CostPool, ctx: Mapping[str, Any]) -> float:
    """How much of a pool's driver this transaction consumed."""
    if pool.method in ("capacity", "by_driver"):
        assert pool.driver_signal is not None
        return max(_number(ctx.get(pool.driver_signal)) or 0.0, 0.0)
    if pool.method == "weighted":
        return pool.weights.get(str(ctx.get("transaction_type")), pool.default_weight)
    return 1.0


def make_line(
    cc: CompiledConfig,
    *,
    driver: str,
    category: Category,
    provenance: Provenance,
    owner: str | None,
    amount: float,
    currency: str | None,
    units: float | None = None,
    rate: float | None = None,
    pool: str | None = None,
) -> CostLine:
    cfg = cc.cfg
    converted, original, original_currency = to_reporting(amount, currency, cfg.currency, cfg.fx)
    return CostLine(
        driver=driver,
        category=category,
        provenance=provenance,
        owner_team=owner,
        amount=converted,
        units=units,
        rate=rate,
        pool=pool,
        original_amount=original,
        original_currency=original_currency,
    )


def estimated_amount(pool: CostPool, units: float) -> tuple[float, float | None]:
    """(amount in the pool's currency, rate per unit) before any actuals arrive."""
    est = pool.estimate_monthly or 0.0
    if pool.method == "capacity":
        assert pool.capacity_units is not None
        rate = est / pool.capacity_units
        return units * rate, rate
    if pool.method == "by_driver" and pool.expected_units:
        rate = est / pool.expected_units
        return units * rate, rate
    per_txn = est / (pool.expected_volume or 1.0)
    if pool.method == "by_driver":
        return per_txn, None
    return per_txn * units, per_txn


def cost_lines(ctx: Mapping[str, Any], cc: CompiledConfig, team: str | None) -> list[CostLine]:
    """Measured lines plus estimated lines for allocated drivers."""
    lines: list[CostLine] = []
    for d in cc.drivers:
        if isinstance(d, PerUnitDriver):
            units = _number(ctx.get(d.signal))
            if units is None or units <= 0:
                continue
            rate = d.rate / d.per
            lines.append(
                make_line(
                    cc,
                    driver=d.name,
                    category=d.category,
                    provenance=Provenance.MEASURED,
                    owner=d.owner_team or team,
                    amount=units * rate,
                    currency=d.currency,
                    units=units,
                    rate=rate,
                    pool=d.reconcile_pool,
                )
            )
        elif isinstance(d, RateByKeyDriver):
            units = _number(ctx.get(d.signal))
            if units is None or units <= 0:
                continue
            key_rate = d.rates.get(str(ctx.get(d.key)), d.default_rate)
            if key_rate is None:
                continue
            rate = key_rate / d.per
            lines.append(
                make_line(
                    cc,
                    driver=d.name,
                    category=d.category,
                    provenance=Provenance.MEASURED,
                    owner=d.owner_team or team,
                    amount=units * rate,
                    currency=d.currency,
                    units=units,
                    rate=rate,
                )
            )
        elif isinstance(d, FixedDriver):
            lines.append(
                make_line(
                    cc,
                    driver=d.name,
                    category=d.category,
                    provenance=Provenance.MEASURED,
                    owner=d.owner_team or team,
                    amount=d.amount,
                    currency=d.currency,
                )
            )
        elif isinstance(d, AllocatedDriver):
            pool = cc.pools[d.pool]
            used = pool_units(pool, ctx)
            amount, est_rate = estimated_amount(pool, used)
            if amount == 0:
                continue
            lines.append(
                make_line(
                    cc,
                    driver=d.name,
                    category=d.category,
                    provenance=Provenance.ESTIMATED,
                    owner=d.owner_team or pool.owner_team or team,
                    amount=amount,
                    currency=pool.currency,
                    units=used,
                    rate=est_rate,
                    pool=pool.name,
                )
            )
    return lines
