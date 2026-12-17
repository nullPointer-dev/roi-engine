"""A made-up industry, created in a temp folder from YAML alone, runs end to end.

No code knows about it: the loader discovers it, the resolver pins its library, and
score() classifies, costs, prices and aggregates it.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from roi_engine import Actual, Outcome, Status, load_dir, resolve, score_report, team_totals, total
from roi_engine.config import select_version

LIBRARY = """
version: 3
signals:
  merge: {stage: last}
  loop_detection: {method: sequence, source: stage}
"""

INDUSTRY = """
version: 1
effective_from: 2026-10-01
extends: [_shared/lighthouse_ops@v3]
label: Lighthouse keeping
currency: EUR
locale: de-DE
timezone: Europe/Lisbon
fx: {NOK: 0.085}
lifecycle:
  terminal_when: {field: stage, op: eq, value: lamp_lit}
  close_after_idle: 2h
derive:
  journey:
    - {value: night_watch, when: {field: transaction_type, op: eq, value: lamp_check}}
transaction_types: [lamp_check, fog_signal]
outcomes:
  custom_labels: {lamp_dim: wrong}
classification:
  rules:
    - {id: stuck, outcome: looped, when: {field: step_repeats, op: gte, value: 2}}
    - {id: dim, outcome: lamp_dim, when: {field: lumens, op: lt, value: 500}}
    - {id: lit, outcome: success, when: {field: stage, op: eq, value: lamp_lit}}
    - {id: silent, outcome: no_answer, when: {field: idle_closed, op: eq, value: true}}
cost_drivers:
  - {name: oil, category: infra, type: per_unit, signal: oil_litres, rate: 20, currency: NOK, owner_team: supplies}
  - {name: keeper, category: labour, type: allocated, pool: keepers, owner_team: keepers}
cost_pools:
  - {name: keepers, category: labour, method: capacity, driver_signal: keeper_hours, capacity_units: 400,
     estimate_monthly: 12000}
value_rules:
  - {type: lamp_check, outcome: success, value: "ships_passing * 15"}
  - {outcome: lamp_dim, value: -400}
  - {outcome: looped, value: -60}
  - {outcome: no_answer, value: -250}
aggregation: {team_value_split: cost_share}
comparison: {baseline_outcome: no_answer}
"""


def ev(eid: str, txn: str, hour: int, **signals):
    return {
        "event_id": eid,
        "transaction_id": txn,
        "industry": "lighthouse_keeping",
        "transaction_type": "lamp_check",
        "team": "keepers",
        "timestamp": datetime(2026, 11, 5, hour, tzinfo=UTC).isoformat(),
        "signals": signals,
    }


def test_made_up_industry_runs_end_to_end(tmp_path: Path):
    (tmp_path / "_shared" / "lighthouse_ops").mkdir(parents=True)
    (tmp_path / "_shared" / "lighthouse_ops" / "v3.yaml").write_text(LIBRARY)
    (tmp_path / "lighthouse_keeping").mkdir()
    (tmp_path / "lighthouse_keeping" / "v1.yaml").write_text(INDUSTRY)

    source = load_dir(tmp_path)
    assert source.industries() == ["lighthouse_keeping"]
    rc = resolve("lighthouse_keeping", 1, source)
    assert select_version([rc], datetime(2026, 11, 5, tzinfo=UTC)) is rc

    events = [
        ev("1", "night1", 18, stage="climb", oil_litres=2, keeper_hours=1),
        ev("2", "night1", 19, stage="lamp_lit", ships_passing=6, lumens=900),
        ev("3", "night2", 18, stage="climb", keeper_hours=2),
        ev("4", "night2", 19, stage="trim", keeper_hours=1),
        ev("5", "night2", 20, stage="climb", keeper_hours=1),
        ev("6", "night2", 21, stage="trim", lumens=900),
        ev("7", "night3", 18, stage="lamp_lit", lumens=200, oil_litres=1),
        ev("8", "night4", 1, stage="climb"),
    ]
    report = score_report(
        events,
        rc,
        now=datetime(2026, 11, 6, tzinfo=UTC),
        actuals=[Actual(period="2026-11", pool="keepers", amount=10000)],
    )
    r = {x.transaction_id: x for x in report.results}
    assert r["night1"].outcome is Outcome.SUCCESS and r["night1"].journey == "night_watch"
    assert r["night1"].outcome_value == pytest.approx(90)
    assert r["night1"].infra == pytest.approx(2 * 20 * 0.085)  # NOK converted into EUR
    assert r["night2"].outcome is Outcome.LOOPED and r["night2"].signals["step_repeats"] == 2
    assert (r["night3"].outcome, r["night3"].custom_label) == (Outcome.WRONG, "lamp_dim")
    assert r["night4"].outcome is Outcome.NO_ANSWER and r["night4"].signals["idle_closed"]
    assert all(x.status is Status.FINAL for x in report.results)
    assert report.reconciliation[0].idle == pytest.approx(10000 - 5 * 25)
    overall = total(report.results)
    assert sum(t.net for t in team_totals(report.results).values()) == pytest.approx(overall.net)
