from __future__ import annotations

import math
from datetime import UTC, datetime

import pytest
from hypothesis import given
from hypothesis import strategies as st

from roi_engine import (
    CostLine,
    Outcome,
    Result,
    Totals,
    group,
    outcome_economics,
    team_totals,
    total,
)
from roi_engine.aggregate import bucket, deltas, handling_modes
from roi_engine.models import Category, ClosedBy, Method, Provenance, State, Status
from roi_engine.roi import roi


def result(
    lines: list[tuple[str | None, float, str]],
    value: float,
    *,
    team: str | None = "t1",
    outcome: Outcome = Outcome.SUCCESS,
    ts: datetime | None = None,
    **dims,
) -> Result:
    cost_lines = [
        CostLine(
            driver="d",
            category=Category(cat),
            provenance=Provenance.MEASURED,
            owner_team=owner,
            amount=amt,
        )
        for owner, amt, cat in lines
    ]
    infra = sum(a for _, a, c in lines if c == "infra")
    labour = sum(a for _, a, c in lines if c == "labour")
    cost = infra + labour
    return Result(
        transaction_id="x",
        tenant="d",
        industry="i",
        modality=None,
        transaction_type=dims.get("transaction_type", "t"),
        journey=dims.get("journey"),
        channel=dims.get("channel"),
        handling_mode=dims.get("handling_mode"),
        ts=ts or datetime(2026, 11, 3, 20, tzinfo=UTC),
        state=State.CLOSED,
        closed_by=ClosedBy.TERMINAL,
        outcome=outcome,
        custom_label=None,
        method=Method.RULE,
        confidence=1,
        status=Status.FINAL,
        rule_id=None,
        reason="",
        value_rule_id=None,
        infra=infra,
        labour=labour,
        cost_to_serve=cost,
        outcome_value=value,
        net_value=value - cost,
        roi=roi(value - cost, cost),
        waste=0,
        primary_team=team,
        config_name="i",
        config_version=1,
        config_hash="h",
        cost_lines=cost_lines,
    )


def test_ratio_of_sums():
    cheap_win = result([("a", 0.01, "infra")], 0.51)  # ROI +5000%
    costly_loss = result([("a", 100, "labour")], 50)  # ROI -50%
    t = total([cheap_win, costly_loss])
    assert t.roi == pytest.approx((0.5 - 50) / 100.01)  # sum(net) / sum(cost)
    mean_of_ratios = (cheap_win.roi + costly_loss.roi) / 2
    assert mean_of_ratios > 20  # the wrong answer: one cent of cost dominates
    # the ratio of sums is the cost-weighted mean of per-transaction ROI
    weighted = (cheap_win.roi * 0.01 + costly_loss.roi * 100) / 100.01
    assert t.roi == pytest.approx(weighted)
    assert Totals().roi is None


def test_value_splits_into_gains_and_penalties():
    # The statement: value created, less infra, labour and penalties, down to net return.
    rs = [
        result([("a", 1, "infra")], 30),
        result([("a", 2, "labour")], -10, outcome=Outcome.LOOPED),
        result([("a", 1, "infra")], -5, outcome=Outcome.WRONG),
    ]
    t = total(rs)
    assert t.gains == 30 and t.penalties == -15 and t.value == 15
    assert t.gains - t.infra - t.labour + t.penalties == pytest.approx(t.net)
    teams = team_totals([result([("a", 1, "infra"), ("b", 3, "labour")], -8)])
    assert teams["a"].penalties == pytest.approx(-2) and teams["b"].penalties == pytest.approx(-6)


def test_group_by_two_dimensions_and_periods():
    rs = [
        result([("a", 1, "infra")], 3, journey="j1", channel="web"),
        result([("a", 2, "infra")], 1, journey="j1", channel="web"),
        result([("a", 1, "infra")], 0, journey="j2", channel="app", outcome=Outcome.ERRORED),
    ]
    g = group(rs, ["journey", "channel"])
    assert g[("j1", "web")].count == 2
    assert g[("j1", "web")].net == pytest.approx(1)
    assert g[("j2", "app")].successes == 0
    by_period = group(rs, ["period"], period="day", tz="Asia/Kolkata")
    assert list(by_period) == [("2026-11-04",)]  # 20:00 UTC is the next day in India
    with pytest.raises(ValueError, match="at most two"):
        group(rs, ["journey", "channel", "outcome"])
    with pytest.raises(ValueError, match="team_totals"):
        group(rs, ["team"])


def test_buckets_use_the_config_timezone():
    ts = datetime(2026, 11, 30, 19, 0, tzinfo=UTC)  # 1 December, 00:30 in India
    assert bucket(ts, "day", "UTC") == "2026-11-30"
    assert bucket(ts, "day", "Asia/Kolkata") == "2026-12-01"
    assert bucket(ts, "month", "Asia/Kolkata") == "2026-12"
    assert bucket(ts, "week", "Asia/Kolkata") == "2026-11-30"  # weeks start on Monday


def test_team_value_split():
    # one transaction touching two teams: 3 of AI cost, 1 of human cost, value 8
    r = result([("ai", 3, "infra"), ("humans", 1, "labour")], 8, team="humans")
    teams = team_totals([r], "cost_share")
    assert teams["ai"].value == pytest.approx(6) and teams["humans"].value == pytest.approx(2)
    assert teams["ai"].count == 0 and teams["humans"].count == 1  # counts use the primary team
    assert teams["ai"].roi == teams["humans"].roi == pytest.approx(r.roi)
    primary = team_totals([r], "primary")
    assert primary["humans"].value == 8 and primary["ai"].value == 0
    free = team_totals([result([], 5, team="z")], "cost_share")
    assert free["z"].value == 5 and free["z"].roi is None


teams = st.sampled_from(["a", "b", "c", None])
line = st.tuples(teams, st.floats(min_value=0, max_value=1e4), st.sampled_from(["infra", "labour"]))
txn = st.tuples(st.lists(line, max_size=4), st.floats(min_value=-1e4, max_value=1e4), teams)


@given(st.lists(txn, max_size=40), st.sampled_from(["cost_share", "primary"]))
def test_team_totals_add_up_to_the_overall_total(txns, split):
    rs = [result(lines, value, team=team) for lines, value, team in txns]
    t = total(rs)
    tt = team_totals(rs, split)
    assert math.isclose(sum(x.cost for x in tt.values()), t.cost, rel_tol=1e-9, abs_tol=1e-6)
    assert math.isclose(sum(x.value for x in tt.values()), t.value, rel_tol=1e-9, abs_tol=1e-6)
    assert math.isclose(sum(x.net for x in tt.values()), t.net, rel_tol=1e-9, abs_tol=1e-6)
    assert sum(x.count for x in tt.values()) == len(rs)


costly_line = st.tuples(
    teams, st.floats(min_value=0.01, max_value=1e4), st.sampled_from(["infra", "labour"])
)
costly_txn = st.tuples(
    st.lists(costly_line, min_size=1, max_size=4), st.floats(min_value=-1e4, max_value=1e4), teams
)


@given(st.lists(costly_txn, min_size=1, max_size=40))
def test_cost_share_team_roi_is_the_cost_weighted_roi_of_its_work(txns):
    """Zero-cost transactions have no ROI to weight; their value goes to the primary
    team (see test_team_value_split), so this property is over transactions with a cost."""
    rs = [result(lines, value, team=team) for lines, value, team in txns]
    for team, tot in team_totals(rs, "cost_share").items():
        pairs = [
            (r.roi, sum(ln.amount for ln in r.cost_lines if ln.owner_team == team)) for r in rs
        ]
        pairs = [(x, w) for x, w in pairs if w > 0 and x is not None]
        weight = sum(w for _, w in pairs)
        if weight > 0:
            assert tot.roi is not None
            assert math.isclose(
                tot.roi, sum(x * w for x, w in pairs) / weight, rel_tol=1e-6, abs_tol=1e-6
            )


def test_outcome_economics_and_handling_modes():
    rs = [
        result([("a", 1, "infra")], -10, outcome=Outcome.LOOPED, handling_mode="ai_only"),
        result([("a", 1, "infra")], -2, outcome=Outcome.ERRORED, handling_mode="ai_only"),
        result([("a", 3, "labour")], 5, outcome=Outcome.SUCCESS, handling_mode="human_only"),
        result([("a", 1, "infra")], 5, outcome=Outcome.SUCCESS, handling_mode="ai_only"),
    ]
    rows = {r.outcome: r for r in outcome_economics(rs, Outcome.ERRORED)}
    assert rows[Outcome.LOOPED].value_multiple == pytest.approx(5)
    assert rows[Outcome.LOOPED].net_multiple == pytest.approx(11 / 3)
    assert rows[Outcome.SUCCESS].avg_cost == pytest.approx(2)
    assert rows[Outcome.SUCCESS].share == pytest.approx(0.5)
    assert Outcome.NO_ANSWER not in rows
    none = {r.outcome: r for r in outcome_economics(rs, Outcome.NO_ANSWER)}
    assert none[Outcome.LOOPED].value_multiple is None  # no baseline transactions
    modes = handling_modes(rs)
    assert modes["ai_only"].cost_per_success == pytest.approx(3)  # all attempts' cost / successes
    assert modes["human_only"].cost_per_success == pytest.approx(3)
    assert Totals().cost_per_success is None and Totals().net_per_transaction is None


def test_period_over_period_deltas():
    d = deltas(total([result([("a", 2, "infra")], 4)]), total([result([("a", 1, "infra")], 1)]))
    assert d["net"].change == pytest.approx(2)
    assert d["roi"].current == pytest.approx(1)
    assert deltas(Totals(), Totals())["roi"].change is None
