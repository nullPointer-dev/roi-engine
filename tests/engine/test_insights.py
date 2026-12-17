from __future__ import annotations

import pytest

from roi_engine.config.schema import Scenario
from roi_engine.insights import Record, anomalies, rolling_z, scenario


def rec(journey: str, mode: str, net: float, repeats: int = 0, channel: str = "web") -> Record:
    ctx = {"journey": journey, "handling_mode": mode, "step_repeats": repeats, "channel": channel}
    return Record(ctx=ctx, net=net, cost=1.0, outcome="success")


def test_a_scenario_reprices_triggered_transactions_at_the_alternatives_economics():
    rows = [
        rec("refunds", "ai_only", -100, repeats=3),  # loops: the fix would hand these over
        rec("refunds", "ai_only", -80, repeats=2),
        rec("refunds", "ai_only", 20),  # answered first time: not triggered
        rec("refunds", "ai_then_human", 4),
        rec("refunds", "ai_then_human", 6),  # the alternative: 5 a transaction
        rec("orders", "ai_only", 50, repeats=5),  # outside the segment
    ]
    s = Scenario.model_validate(
        {
            "id": "handoff",
            "title": "Hand over after two repeats",
            "segment": {"field": "journey", "op": "eq", "value": "refunds"},
            "trigger": {"field": "step_repeats", "op": "gte", "value": 2},
            "assume": {"economics_of": {"handling_mode": "ai_then_human"}},
        }
    )
    r = scenario(rows, s)
    assert (r.segment_count, r.triggered, r.comparable) == (5, 2, 2)
    assert r.assumed_net_per_transaction == 5
    assert r.saving == pytest.approx(2 * 5 - (-180))  # 190
    assert r.trigger_share == pytest.approx(2 / 5)


def test_compare_with_takes_the_alternative_from_outside_the_segment():
    rows = [
        rec("orders", "ai_only", 2, channel="voice"),
        rec("orders", "ai_only", 10, channel="web"),
    ]
    s = Scenario.model_validate(
        {
            "id": "to_chat",
            "title": "Move voice to chat",
            "segment": {"all": [{"field": "channel", "op": "eq", "value": "voice"}]},
            "assume": {"economics_of": {"channel": "web"}},
            "compare_with": {"field": "journey", "op": "eq", "value": "orders"},
        }
    )
    r = scenario(rows, s)
    assert (r.triggered, r.assumed_net_per_transaction, r.saving) == (1, 10, 8)


def test_a_fix_never_reports_a_negative_saving():
    rows = [rec("refunds", "ai_only", 50, repeats=2), rec("refunds", "ai_then_human", -5)]
    s = Scenario.model_validate(
        {
            "id": "x",
            "title": "x",
            "segment": {"field": "journey", "op": "eq", "value": "refunds"},
            "assume": {"economics_of": {"handling_mode": "ai_then_human"}},
        }
    )
    assert scenario(rows, s).saving == 0


def test_rolling_z_flags_a_day_and_names_its_cause():
    days = [f"2026-11-{d:02d}" for d in range(1, 21)]
    net = [(d, 100.0 + (i % 3)) for i, d in enumerate(days)]
    net[17] = (days[17], 40.0)  # 18 November breaks the pattern
    shares = {d: {"success": 0.9, "errored": 0.03, "looped": 0.07} for d in days}
    shares[days[17]] = {"success": 0.8, "errored": 0.13, "looped": 0.07}
    (a,) = anomalies({"net": net}, {"net": "low"}, shares, window=14, z=3.0, days=set(days))
    assert (a.day, a.metric, a.cause) == ("2026-11-18", "net", "errored")
    assert (
        a.z < -3
        and a.cause_share == pytest.approx(0.13)
        and a.cause_baseline == pytest.approx(0.03)
    )
    assert all(abs(z) < 3 for d, _, _, z in rolling_z(net[:17], 14))
    # a day better than usual is not an anomaly for net return
    up = [(d, v if d != days[17] else 400.0) for d, v in net]
    assert anomalies({"net": up}, {"net": "low"}, shares, window=14, z=3.0) == []
