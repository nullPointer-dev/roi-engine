"""One test per cost driver type, plus currency conversion through fx."""

from __future__ import annotations

import pytest

from roi_engine import Category, Provenance, Status, score
from roi_engine.fx import FxError, to_reporting
from tests.conftest import T0, config_from_yaml, event

BASE = """
version: 1
effective_from: 2026-01-01
currency: INR
fx: {{USD: 80}}
lifecycle: {{terminal_when: {{field: done, op: eq, value: true}}}}
transaction_types: [ask, big]
classification:
  rules: [{{outcome: success, when: {{field: done, op: eq, value: true}}}}]
cost_drivers:
{drivers}
{pools}
"""


def cost(drivers: str, pools: str = "", **signals):
    cfg = config_from_yaml(BASE.format(drivers=drivers, pools=pools))
    ttype = signals.pop("ttype", "ask")
    return score([event("t", ttype=ttype, done=True, team="crew", **signals)], cfg, now=T0)[0]


def test_per_unit():
    r = cost(
        "  - {name: tok, category: infra, type: per_unit, signal: tokens, rate: 0.6, per: 1000}",
        tokens=2500,
    )
    (line,) = r.cost_lines
    assert line.amount == pytest.approx(1.5)
    assert (line.units, line.rate) == (2500, pytest.approx(0.0006))
    assert line.provenance is Provenance.MEASURED and line.category is Category.INFRA
    assert line.owner_team == "crew"  # no owner on the driver: the transaction's team
    assert (
        cost("  - {name: tok, category: infra, type: per_unit, signal: tokens, rate: 1}").cost_lines
        == []
    )


def test_rate_by_key():
    d = (
        "  - {name: time, category: labour, type: rate_by_key, signal: agent_min, key: role,"
        " rates: {junior: 8.4, senior: 14}, owner_team: support}"
    )
    r = cost(d, agent_min=3.2, role="junior")
    assert r.labour == pytest.approx(26.88)
    assert r.cost_lines[0].owner_team == "support"
    assert cost(d, agent_min=2, role="senior").labour == pytest.approx(28)
    assert cost(d, agent_min=2, role="unknown").cost_lines == []
    with_default = d.replace("owner_team", "default_rate: 5, owner_team")
    assert cost(with_default, agent_min=2, role="unknown").labour == pytest.approx(10)


def test_fixed():
    r = cost("  - {name: fee, category: infra, type: fixed, amount: 2.5}")
    assert r.infra == pytest.approx(2.5)
    assert r.cost_lines[0].provenance is Provenance.MEASURED


def test_allocated_is_estimated_until_actuals_arrive():
    r = cost(
        "  - {name: staff, category: labour, type: allocated, pool: payroll}",
        "cost_pools:\n  - {name: payroll, category: labour, method: capacity, driver_signal: agent_min,"
        " capacity_units: 1000, estimate_monthly: 8400, owner_team: support}",
        agent_min=3,
    )
    (line,) = r.cost_lines
    assert line.provenance is Provenance.ESTIMATED
    assert line.amount == pytest.approx(25.2)
    assert line.owner_team == "support"  # from the pool
    assert r.status is Status.PROVISIONAL  # estimated cost: not final yet


@pytest.mark.parametrize(
    ("pool", "signals", "expected"),
    [
        (
            "{name: p, category: infra, method: by_driver, driver_signal: ms, estimate_monthly: 100, expected_units: 1000}",
            {"ms": 50},
            5.0,
        ),
        (
            "{name: p, category: infra, method: by_driver, driver_signal: ms, estimate_monthly: 100, expected_volume: 50}",
            {"ms": 50},
            2.0,
        ),
        (
            "{name: p, category: infra, method: equal_split, estimate_monthly: 100, expected_volume: 25}",
            {},
            4.0,
        ),
        (
            "{name: p, category: infra, method: weighted, estimate_monthly: 100, expected_volume: 25, weights: {big: 3}}",
            {"ttype": "big"},
            12.0,
        ),
        (
            "{name: p, category: infra, method: weighted, estimate_monthly: 100, expected_volume: 25, weights: {big: 3}}",
            {},
            4.0,
        ),
    ],
)
def test_estimates_per_pool_method(pool, signals, expected):
    r = cost(
        "  - {name: d, category: infra, type: allocated, pool: p}",
        f"cost_pools:\n  - {pool}",
        **signals,
    )
    assert r.infra == pytest.approx(expected)


def test_fx_converts_into_the_reporting_currency():
    r = cost(
        "  - {name: tok, category: infra, type: per_unit, signal: tokens, rate: 0.5, per: 1000, currency: USD}",
        tokens=1000,
    )
    (line,) = r.cost_lines
    assert line.amount == pytest.approx(40.0)  # $0.50 at 80 INR per USD
    assert (line.original_amount, line.original_currency) == (pytest.approx(0.5), "USD")
    assert to_reporting(5, "INR", "INR", {}) == (5, None, None)
    assert to_reporting(5, None, "INR", {}) == (5, None, None)
    with pytest.raises(FxError):
        to_reporting(5, "EUR", "INR", {"USD": 80})


def test_infra_and_labour_add_up_to_cost_to_serve():
    r = cost(
        "  - {name: a, category: infra, type: fixed, amount: 1}\n"
        "  - {name: b, category: labour, type: fixed, amount: 2, owner_team: humans}",
    )
    assert (r.infra, r.labour, r.cost_to_serve) == (1, 2, 3)
