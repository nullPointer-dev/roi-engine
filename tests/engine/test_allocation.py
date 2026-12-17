"""Allocation methods, reconciliation and true-up."""

from __future__ import annotations

import math
from datetime import timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from roi_engine import Actual, Provenance, Status, allocate, score_report
from roi_engine.config.schema import CostPool
from tests.conftest import T0, config_from_yaml, event


def pool(method: str, **kw) -> CostPool:
    base = {
        "name": "p",
        "category": "labour",
        "method": method,
        "estimate_monthly": 1,
        "expected_volume": 1,
    }
    if method in ("capacity", "by_driver"):
        base["driver_signal"] = "m"
    if method == "capacity":
        base["capacity_units"] = kw.pop("capacity_units", 100)
    return CostPool.model_validate({**base, **kw})


def test_capacity_matches_the_labour_example():
    """Payroll 3.10 lakh over ~36,900 paid minutes is 8.40 a minute; 3.2 minutes is 26.88.
    The ~5,800 minutes nobody used stay on their own idle line (about 0.49 lakh)."""
    units = {"t1": 3.2, "rest": 36_900 - 5_800 - 3.2}
    run = allocate(pool("capacity", capacity_units=36_900), 310_000, units)
    assert run.rate == pytest.approx(8.40, abs=0.005)
    assert run.shares["t1"] == pytest.approx(26.88, abs=0.02)
    assert run.idle == pytest.approx(5_800 * 310_000 / 36_900)
    assert round(run.idle / 100_000, 2) == 0.49
    assert run.coverage == pytest.approx(31_100 / 36_900)


def test_capacity_over_usage_never_over_attributes():
    run = allocate(pool("capacity", capacity_units=10), 100, {"a": 15, "b": 5})
    assert run.attributed == pytest.approx(100)
    assert run.idle == pytest.approx(0)
    assert run.shares["a"] == pytest.approx(75)


def test_capacity_sent_with_actuals_overrides_config():
    run = allocate(pool("capacity", capacity_units=10), 100, {"a": 5}, capacity_units=50)
    assert run.capacity_units == 50
    assert run.shares["a"] == pytest.approx(10)


def test_by_driver_spreads_the_whole_bill():
    run = allocate(pool("by_driver", expected_units=1), 90, {"a": 1, "b": 2, "c": 0})
    assert run.shares == {"a": pytest.approx(30), "b": pytest.approx(60)}
    assert run.idle == pytest.approx(0)
    nobody = allocate(pool("by_driver", expected_units=1), 90, {"a": 0})
    assert nobody.attributed == 0 and nobody.idle == 90


def test_equal_split_and_weighted():
    eq = allocate(pool("equal_split"), 90, {"a": 1, "b": 1, "c": 1})
    assert list(eq.shares.values()) == pytest.approx([30, 30, 30])
    w = allocate(pool("weighted"), 100, {"a": 3, "b": 1})
    assert w.shares == {"a": pytest.approx(75), "b": pytest.approx(25)}


def test_true_up_scales_to_the_bill():
    run = allocate(pool("capacity", capacity_units=100), 1000, {"a": 10, "b": 30}, true_up=True)
    assert run.trued_up
    assert run.attributed == pytest.approx(1000)
    assert run.idle == pytest.approx(0)
    assert run.shares["b"] == pytest.approx(750)


def test_measured_pools_are_never_allocated():
    with pytest.raises(ValueError, match="measured"):
        allocate(
            CostPool.model_validate({"name": "m", "category": "infra", "method": "measured"}), 1, {}
        )


@given(
    method=st.sampled_from(["capacity", "by_driver", "equal_split", "weighted"]),
    actual=st.floats(min_value=0, max_value=1e8, allow_nan=False),
    units=st.lists(st.floats(min_value=0, max_value=1e5, allow_nan=False), max_size=60),
    capacity=st.floats(min_value=1, max_value=1e6),
    true_up=st.booleans(),
)
def test_allocated_plus_idle_equals_actual(method, actual, units, capacity, true_up):
    p = (
        pool(method, capacity_units=capacity)
        if method == "capacity"
        else pool(method, expected_units=1)
    )
    run = allocate(p, actual, {str(i): u for i, u in enumerate(units)}, true_up=true_up)
    assert math.isclose(run.attributed + run.idle, actual, rel_tol=1e-9, abs_tol=1e-6)
    assert math.isclose(sum(run.shares.values()), run.attributed, rel_tol=1e-9, abs_tol=1e-6)
    assert run.idle >= -1e-6 * max(1.0, actual)  # never over-attributed
    assert all(v >= 0 for v in run.shares.values())


CFG = """
version: 1
effective_from: 2026-01-01
currency: INR
timezone: Asia/Kolkata
fx: {USD: 80}
lifecycle: {terminal_when: {field: done, op: eq, value: true}}
transaction_types: [ask]
classification:
  rules: [{outcome: success, when: {field: done, op: eq, value: true}}]
cost_drivers:
  - {name: tok, category: infra, type: per_unit, signal: tokens, rate: 1, per: 1000, currency: USD, reconcile_pool: llm_bill}
  - {name: staff, category: labour, type: allocated, pool: payroll, owner_team: support}
cost_pools:
  - {name: llm_bill, category: infra, method: measured, currency: USD}
  - {name: payroll, category: labour, method: capacity, driver_signal: agent_min, capacity_units: 100,
     estimate_monthly: 800}
"""


def test_actuals_turn_estimates_into_allocations_and_reconcile():
    cfg = config_from_yaml(CFG)
    events = [
        event("a", agent_min=10, tokens=1000, done=True),
        event("b", agent_min=30, tokens=3000, done=True),
        event(
            "c", ts=T0 + timedelta(days=40), agent_min=5, done=True
        ),  # next month: stays estimated
    ]
    before = {
        r.transaction_id: r for r in score_report(events, cfg, now=T0 + timedelta(days=41)).results
    }
    assert before["a"].status is Status.PROVISIONAL
    assert before["a"].labour == pytest.approx(80)

    actuals = [
        Actual(period="2026-11", pool="payroll", amount=1500),
        Actual(
            period="2026-11", pool="payroll", amount=1000
        ),  # a later upload replaces the earlier one
        Actual(period="2026-11", pool="llm_bill", amount=5, currency="USD"),
        Actual(period="2026-11", pool="unknown_pool", amount=5),
    ]
    report = score_report(events, cfg, now=T0 + timedelta(days=41), actuals=actuals)
    after = {r.transaction_id: r for r in report.results}
    line = next(ln for ln in after["a"].cost_lines if ln.driver == "staff")
    assert line.provenance is Provenance.ALLOCATED
    assert line.amount == pytest.approx(100)  # 1000 / 100 capacity x 10 minutes
    assert after["a"].status is Status.FINAL
    assert after["c"].status is Status.PROVISIONAL

    recon = {r.pool: r for r in report.reconciliation}
    assert set(recon) == {"payroll", "llm_bill"}
    assert recon["payroll"].actual == pytest.approx(1000)
    assert recon["payroll"].attributed == pytest.approx(400)
    assert recon["payroll"].idle == pytest.approx(600)  # unused capacity, its own line
    assert recon["llm_bill"].attributed == pytest.approx(320)  # 4000 tokens at $1/1k = $4 = 320 INR
    assert recon["llm_bill"].idle == pytest.approx(80)  # the invoice gap, never silently dropped
    assert recon["llm_bill"].coverage == pytest.approx(0.8)

    trued = score_report(
        events, cfg, now=T0 + timedelta(days=41), actuals=actuals[1:2], true_up=True
    )
    total = sum(
        ln.amount
        for r in trued.results
        if r.transaction_id != "c"
        for ln in r.cost_lines
        if ln.driver == "staff"
    )
    assert total == pytest.approx(1000)
    assert trued.reconciliation[0].trued_up
