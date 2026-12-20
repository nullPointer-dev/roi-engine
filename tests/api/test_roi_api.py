from __future__ import annotations

import itertools
from datetime import UTC, date, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from roi_api.services import aggregates as agg
from roi_api.services.configs import DbSource
from roi_api.services.filters import Filters
from roi_api.services.scoring import load_events
from roi_engine import Outcome, group, outcome_economics, team_totals
from roi_engine.aggregate import flows
from roi_engine.pipeline import score_batch
from tests.conftest import latest_version

_n = itertools.count()
START = datetime(2026, 11, 2, 6, tzinfo=UTC)  # a Monday


def ev(ttype: str, day: int, channel: str = "web_chat", **signals) -> dict:
    i = next(_n)
    return {
        "event_id": f"e{i}",
        "transaction_id": f"t{i}",
        "industry": "chatbot",
        "transaction_type": ttype,
        "channel": channel,
        "timestamp": (START + timedelta(days=day)).isoformat(),
        "signals": {
            "status": "completed",
            "tokens_in": 3000,
            "tokens_out": 800,
            "compute_ms": 300,
            **signals,
        },
    }


EVENTS = [
    *[
        ev(
            "refund_status",
            d,
            ai_turns=3,
            turns=["where is my money", "where is my money?"],
            turn_tokens=[300, 300],
        )
        for d in range(0, 14, 2)
    ],
    *[
        ev("refund_status", d, ai_turns=2, escalated=True, resolved=True, l1_minutes=4)
        for d in range(1, 14, 3)
    ],
    *[
        ev(
            "order_tracking",
            d,
            ai_turns=0,
            escalated=True,
            resolved=True,
            l2_minutes=6,
            channel="voice",
        )
        for d in range(5)
    ],
    *[ev("order_tracking", d, ai_turns=2, response_text="It ships today") for d in range(0, 14, 4)],
    *[ev("account_change", d, http_status=503, ai_turns=1) for d in range(3)],
    ev("product_question", 3, channel="fax", ai_turns=1),
]


@pytest.fixture
def data(client: TestClient) -> None:
    body = client.post("/transactions/batch", json=EVENTS).json()
    assert body["transactions"] == len(EVENTS)
    client.post("/transactions/batch", json=EVENTS[:2])  # duplicates for data quality


def engine_results(db: Session):
    source = DbSource(db)
    events = load_events(db, [("default", e["transaction_id"]) for e in EVENTS])
    return score_batch(events, source.all_published()).results


def test_sql_matches_engine(db: Session, data):
    results = engine_results(db)
    f = Filters(industry="chatbot")
    sql = agg.group(db, f, ["journey", "channel"])
    ref = group(results, ["journey", "channel"])
    assert set(sql) == set(ref)
    for key, t in ref.items():
        assert (sql[key].count, sql[key].successes) == (t.count, t.successes)
        assert sql[key].cost == pytest.approx(t.cost) and sql[key].net == pytest.approx(t.net)
        assert sql[key].roi == pytest.approx(t.roi)
        assert sql[key].penalties == pytest.approx(t.penalties)
        assert (sql[key].open, sql[key].successes) == (t.open, t.successes)
    for split in ("cost_share", "primary"):
        sql_teams = {k[0]: v for k, v in agg.team_group(db, f, [], split=split).items()}
        ref_teams = team_totals(results, split)
        assert set(sql_teams) == set(ref_teams)
        for team, t in ref_teams.items():
            assert sql_teams[team].cost == pytest.approx(t.cost)
            assert sql_teams[team].value == pytest.approx(t.value)
            assert sql_teams[team].penalties == pytest.approx(t.penalties)
            assert sql_teams[team].count == t.count
    by_outcome = {Outcome(k[0]): v for k, v in agg.group(db, f, ["outcome"]).items()}
    for row in outcome_economics(results, Outcome.ERRORED):
        assert by_outcome[row.outcome].count == row.count


def test_flows_sql_matches_engine(db: Session, data, client: TestClient):
    results = engine_results(db)
    ref, ref_waiting = flows(results)
    sql = {k: (t, w) for k, t, w in agg.flows(db, Filters(industry="chatbot"))}
    assert set(sql) == set(ref)
    for key, t in ref.items():
        s, w = sql[key]
        assert (s.count, s.successes, s.open) == (t.count, t.successes, t.open)
        assert s.cost == pytest.approx(t.cost) and s.net == pytest.approx(t.net)
        assert s.penalties == pytest.approx(t.penalties)
        assert w == ref_waiting[key]
    assert sum(ref_waiting.values()) > 0  # the fallback leaves some waiting for review
    # the endpoint: every row once, adding up to the total, provisional counted apart
    body = client.get("/roi/flows", params={"industry": "chatbot"}).json()
    assert body["currency"] == "INR"
    rows = body["rows"]
    assert len(rows) == len(ref)
    assert sum(r["totals"]["count"] for r in rows) == body["total"]["count"]
    assert sum(r["totals"]["net"] for r in rows) == pytest.approx(body["total"]["net"])
    assert body["provisional"] == sum(ref_waiting.values()) == sum(r["provisional"] for r in rows)
    costs = [r["totals"]["cost"] for r in rows]
    assert costs == sorted(costs, reverse=True)
    assert {r["channel"] for r in rows} >= {"web_chat", "voice", "fax"}
    assert client.get("/roi/flows", params={"industry": "nobody"}).status_code == 404


def test_summary_groups_and_previous_window(client: TestClient, data):
    s = client.get(
        "/roi/summary",
        params={
            "industry": "chatbot",
            "group_by": "journey,channel",
            "from": "2026-11-09",
            "to": "2026-11-15",
        },
    ).json()
    assert s["currency"] == "INR" and s["group_by"] == ["journey", "channel"]
    assert s["total"]["count"] == sum(r["totals"]["count"] for r in s["rows"])
    assert s["previous"]["count"] > 0  # 2 to 8 November
    total = s["total"]
    assert total["roi"] == pytest.approx(total["net"] / total["cost"])  # ratio of sums
    teams = client.get(
        "/roi/summary", params={"industry": "chatbot", "group_by": "journey,team"}
    ).json()
    assert teams["group_by"] == ["team", "journey"]
    assert {r["key"]["team"] for r in teams["rows"]} >= {"support_l1", "ai_platform"}
    assert sum(r["totals"]["net"] for r in teams["rows"]) == pytest.approx(teams["total"]["net"])
    weekly = client.get(
        "/roi/summary", params={"industry": "chatbot", "group_by": "period", "period": "week"}
    ).json()
    assert sorted(r["key"]["period"] for r in weekly["rows"]) == ["2026-11-02", "2026-11-09"]
    assert client.get("/roi/summary", params={"group_by": "colour"}).status_code == 400
    assert client.get("/roi/summary", params={"group_by": "a,b,c"}).status_code == 400
    assert client.get("/roi/summary", params={"industry": "nobody"}).status_code == 404


def test_timeseries(client: TestClient, data):
    ts = client.get("/roi/timeseries", params={"industry": "chatbot"}).json()
    days = [p["bucket"] for p in ts["points"]]
    assert days == sorted(days) and days[0] == "2026-11-02"
    first = ts["points"][0]
    assert first["loop_rate"] == pytest.approx(1 / first["totals"]["count"])


def test_outcome_economics(client: TestClient, data):
    out = client.get("/roi/outcomes", params={"industry": "chatbot"}).json()
    assert out["baseline"] == "errored"
    rows = {r["outcome"]: r for r in out["rows"]}
    assert rows["looped"]["value_multiple"] == pytest.approx(90 / 40)
    assert rows["errored"]["net_multiple"] == pytest.approx(1)
    assert sum(r["share"] for r in out["rows"]) == pytest.approx(1)
    other = client.get(
        "/roi/outcomes", params={"industry": "chatbot", "baseline": "no_answer"}
    ).json()
    assert other["baseline"] == "no_answer"


def test_handling_modes_teams_and_dimensions(client: TestClient, data):
    modes = client.get(
        "/roi/handling-modes", params={"industry": "chatbot", "journey": "refunds"}
    ).json()
    names = {r["handling_mode"]: r for r in modes["rows"]}
    assert set(names) == {"ai_only", "ai_then_human"}
    assert sum(r["recommended"] for r in modes["rows"]) == 1
    teams = client.get("/roi/teams", params={"industry": "chatbot"}).json()
    assert teams["split"] == "cost_share"
    summary = client.get("/roi/summary", params={"industry": "chatbot"}).json()["total"]
    assert teams["total"]["net"] == pytest.approx(summary["net"])  # teams add up exactly
    assert teams["total"]["count"] == summary["count"]
    primary = client.get("/roi/teams", params={"industry": "chatbot", "split": "primary"}).json()
    assert primary["total"]["net"] == pytest.approx(summary["net"])
    dims = client.get("/dimensions", params={"industry": "chatbot"}).json()
    assert dims["journeys"] == ["account", "orders", "product", "refunds"]
    assert "voice" in dims["channels"] and "support_l2" in dims["teams"]
    assert dims["weeks"] == ["2026-11-02", "2026-11-09"]
    assert dims["config_versions"] == [
        latest_version("chatbot")
    ]  # which versions scored these transactions
    days = [
        r["day"]
        for r in client.get("/transactions", params={"industry": "chatbot", "limit": 500}).json()[
            "items"
        ]
    ]
    assert dims["last_day"] == max(days)
    assert dims["first_day"] == min(days)  # where the data starts


def test_previous_window_is_the_previous_calendar_month_for_whole_months():
    november = Filters(date_from=date(2026, 11, 1), date_to=date(2026, 11, 30))
    prev = november.previous()
    assert prev is not None and (prev.date_from, prev.date_to) == (
        date(2026, 10, 1),
        date(2026, 10, 31),
    )
    quarter = Filters(date_from=date(2026, 10, 1), date_to=date(2026, 12, 31)).previous()
    assert quarter is not None and quarter.date_from == date(2026, 7, 1)
    week = Filters(date_from=date(2026, 11, 9), date_to=date(2026, 11, 15)).previous()
    assert week is not None and (week.date_from, week.date_to) == (
        date(2026, 11, 2),
        date(2026, 11, 8),
    )
    mtd = Filters(date_from=date(2026, 12, 1), date_to=date(2026, 12, 15)).previous()
    assert mtd is not None and (mtd.date_from, mtd.date_to) == (
        date(2026, 11, 1),
        date(2026, 11, 15),
    )
    assert Filters(date_from=date(2026, 11, 1)).previous() is None


def test_cost_by_driver_uses_the_configs_labels(client: TestClient, data):
    out = client.get("/roi/drivers", params={"industry": "chatbot"}).json()
    rows = {r["driver"]: r for r in out["rows"]}
    assert rows["l1_time"]["label"] == "Support L1 time" and rows["l1_time"]["category"] == "labour"
    assert [r["amount"] for r in out["rows"]] == sorted(
        (r["amount"] for r in out["rows"]), reverse=True
    )
    total = client.get("/roi/summary", params={"industry": "chatbot"}).json()["total"]
    assert sum(r["amount"] for r in out["rows"]) == pytest.approx(total["cost"])


def test_data_quality(client: TestClient, data):
    dq = client.get("/data-quality", params={"industry": "chatbot"}).json()
    assert dq["transactions"] == len(EVENTS)
    assert dq["duplicates_ignored"] == 2
    assert dq["unknown_channels"] == {"fax": 1}
    assert dq["fallback"] == 1 and dq["needs_review"] == 1  # no rule matched and no text
    assert dq["cost_by_provenance"]["measured"] > 0 and dq["cost_by_provenance"]["estimated"] > 0
    assert dq["missing_signals"] == 0 and dq["open"] == 0
