"""score_batch: many industries and versions in one call."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from roi_engine import Actual, Method, Outcome, Provenance, Status
from roi_engine.pipeline import HumanLabel, score_batch
from tests.conftest import config_from_yaml

TEMPLATE = """
version: {version}
effective_from: {effective}
currency: {currency}
timezone: UTC
lifecycle: {{terminal_when: {{field: done, op: eq, value: true}}}}
transaction_types: [ask]
outcomes: {{custom_labels: {{late_wrong: wrong}}}}
classification:
  rules: [{{id: ok, outcome: success, when: {{field: done, op: eq, value: true}}}}]
cost_drivers:
  - {{name: calls, category: infra, type: per_unit, signal: calls, rate: 1}}
  - {{name: staff, category: labour, type: allocated, pool: payroll, owner_team: crew}}
cost_pools:
  - {{name: payroll, category: labour, method: capacity, driver_signal: minutes_used,
     capacity_units: {capacity}, estimate_monthly: 100}}
value_rules:
  - {{outcome: success, value: {value}}}
  - {{outcome: wrong, value: -50}}
"""


def cfg(
    name: str,
    version: int,
    effective: str,
    *,
    currency: str = "USD",
    value: float = 10,
    capacity: int = 100,
):
    text = TEMPLATE.format(
        version=version, effective=effective, currency=currency, value=value, capacity=capacity
    )
    return config_from_yaml(text, name)


def ev(txn: str, industry: str, day: int, month: int = 11, **signals):
    return {
        "event_id": f"{industry}-{txn}-{day}-{len(signals)}",
        "transaction_id": txn,
        "industry": industry,
        "transaction_type": "ask",
        "timestamp": datetime(2026, month, day, 12, tzinfo=UTC).isoformat(),
        "signals": {"done": True, **signals},
    }


NOW = datetime(2026, 12, 15, tzinfo=UTC)


def test_each_event_is_scored_with_its_own_industrys_config():
    versions = {
        "alpha": [cfg("alpha", 1, "2026-01-01", currency="USD", value=10)],
        "beta": [cfg("beta", 1, "2026-01-01", currency="INR", value=700)],
    }
    events = [
        ev("t1", "alpha", 3, calls=2),
        ev("t3", "beta", 3, calls=5),
        ev("t2", "alpha", 4, calls=1),
    ]
    report = score_batch(events, versions, now=NOW)
    by = {(r.industry, r.transaction_id): r for r in report.results}
    assert set(by) == {("alpha", "t1"), ("beta", "t3"), ("alpha", "t2")}
    assert by[("alpha", "t1")].config_name == "alpha" and by[("alpha", "t1")].outcome_value == 10
    assert by[("beta", "t3")].config_name == "beta" and by[("beta", "t3")].outcome_value == 700
    assert by[("beta", "t3")].config_hash == versions["beta"][0].hash


def test_the_same_transaction_id_in_two_tenants_stays_separate():
    versions = {"alpha": [cfg("alpha", 1, "2026-01-01")]}
    a = ev("t1", "alpha", 3, calls=1) | {"tenant": "one"}
    b = ev("t1", "alpha", 3, calls=3) | {"tenant": "two", "event_id": "other"}
    report = score_batch([a, b], versions, now=NOW)
    assert sorted(r.cost_to_serve for r in report.results) == [pytest.approx(1), pytest.approx(3)]


def test_version_in_effect_at_the_first_event():
    versions = {
        "alpha": [cfg("alpha", 1, "2026-09-01", value=10), cfg("alpha", 2, "2026-11-01", value=20)]
    }
    events = [
        ev("old", "alpha", 20, month=10),
        ev("new", "alpha", 2),
        ev("early", "alpha", 1, month=8),
    ]
    by = {r.transaction_id: r for r in score_batch(events, versions, now=NOW).results}
    assert (by["old"].config_version, by["old"].outcome_value) == (1, 10)
    assert (by["new"].config_version, by["new"].outcome_value) == (2, 20)
    assert by["early"].config_version == 1  # before the first version: the earliest version


def test_unknown_industries_are_reported_not_dropped():
    report = score_batch(
        [ev("t", "nobody", 3)], {"alpha": [cfg("alpha", 1, "2026-01-01")]}, now=NOW
    )
    assert report.results == []
    assert [(u.transaction_id, u.industry) for u in report.unscored] == [("t", "nobody")]


def test_one_bill_is_allocated_across_versions_in_a_period():
    versions = {
        "alpha": [
            cfg("alpha", 1, "2026-09-01", capacity=50),
            cfg("alpha", 2, "2026-11-15", capacity=100),
        ]
    }
    events = [ev("a", "alpha", 10, minutes_used=10), ev("b", "alpha", 20, minutes_used=30)]
    report = score_batch(
        events, versions, now=NOW, actuals={"alpha": [Actual("2026-11", "payroll", 1000)]}
    )
    by = {r.transaction_id: r for r in report.results}
    assert (by["a"].config_version, by["b"].config_version) == (1, 2)
    # the newest version's capacity (100) sets the rate for the whole period: 10 per minute
    assert by["a"].labour == pytest.approx(100) and by["b"].labour == pytest.approx(300)
    (line,) = report.reconciliation["alpha"]
    assert (line.attributed, line.idle) == (pytest.approx(400), pytest.approx(600))
    assert all(r.status is Status.FINAL for r in report.results)


def test_stored_rates_price_a_reconciled_period():
    versions = {"alpha": [cfg("alpha", 1, "2026-01-01")]}
    events = [ev("a", "alpha", 10, minutes_used=4), ev("b", "alpha", 10, month=12, minutes_used=4)]
    rates = {"alpha": {("payroll", "2026-11"): 7.5}}
    by = {r.transaction_id: r for r in score_batch(events, versions, now=NOW, rates=rates).results}
    (staff,) = [ln for ln in by["a"].cost_lines if ln.driver == "staff"]
    assert (staff.provenance, staff.amount, staff.rate) == (
        Provenance.ALLOCATED,
        pytest.approx(30),
        7.5,
    )
    assert by["a"].status is Status.FINAL
    # December has no bill yet: estimated, at November's reconciled rate
    assert by["b"].status is Status.PROVISIONAL
    (dec,) = [ln for ln in by["b"].cost_lines if ln.driver == "staff"]
    assert (dec.provenance, dec.amount, dec.rate) == (Provenance.ESTIMATED, pytest.approx(30), 7.5)
    # actuals for the same period win over a stored rate
    both = score_batch(
        events,
        versions,
        now=NOW,
        rates=rates,
        actuals={"alpha": [Actual("2026-11", "payroll", 200)]},
    ).results
    a = next(r for r in both if r.transaction_id == "a")
    assert a.labour == pytest.approx(4 * 200 / 100)


def test_an_unbilled_month_uses_the_latest_earlier_rate_else_the_config_estimate():
    versions = {"alpha": [cfg("alpha", 1, "2026-01-01")]}
    dec = [ev("d", "alpha", 10, month=12, minutes_used=4)]
    rates = {"alpha": {("payroll", "2026-10"): 5.0, ("payroll", "2026-11"): 7.5}}
    (r,) = score_batch(dec, versions, now=NOW, rates=rates).results
    (line,) = [ln for ln in r.cost_lines if ln.driver == "staff"]
    assert (line.provenance, line.rate) == (Provenance.ESTIMATED, 7.5)  # the latest, not October
    # a later month's rate never prices an earlier month, and a pool never billed keeps the
    # config estimate
    nov = [ev("n", "alpha", 10, minutes_used=4)]
    (early,) = score_batch(
        nov, versions, now=NOW, rates={"alpha": {("payroll", "2026-12"): 99.0}}
    ).results
    (plain,) = score_batch(nov, versions, now=NOW).results
    assert early.labour == pytest.approx(plain.labour)
    assert (
        next(ln for ln in plain.cost_lines if ln.driver == "staff").provenance
        is Provenance.ESTIMATED
    )


def test_a_human_label_overrides_classification():
    versions = {"alpha": [cfg("alpha", 1, "2026-01-01")]}
    labels = {("default", "t"): HumanLabel("late_wrong", "found wrong in an audit")}
    (r,) = score_batch([ev("t", "alpha", 3, calls=1)], versions, now=NOW, labels=labels).results
    assert (r.outcome, r.custom_label, r.method) == (Outcome.WRONG, "late_wrong", Method.HUMAN)
    assert r.reason == "found wrong in an audit" and r.outcome_value == -50
    assert r.last_ts == datetime(2026, 11, 3, 12, tzinfo=UTC)
    assert r.ts + timedelta(0) == r.last_ts
