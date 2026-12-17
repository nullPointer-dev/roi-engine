from __future__ import annotations

from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from roi_api.db.tables import ActualRow, CostLineRow, ResultRow

RATE = 310_000 / 36_900  # Support L1 payroll over its paid minutes


def ev(event_id: str, day: int, **signals) -> dict:
    return {
        "event_id": event_id,
        "transaction_id": event_id,
        "industry": "chatbot",
        "transaction_type": "refund_status",
        "channel": "web_chat",
        "timestamp": datetime(2026, 11, day, 6, tzinfo=UTC).isoformat(),
        "signals": {
            "status": "completed",
            "escalated": True,
            "resolved": True,
            "compute_ms": 400,
            **signals,
        },
    }


def current(db: Session, txn: str) -> ResultRow:
    db.expire_all()
    row = db.scalar(select(ResultRow).where(ResultRow.transaction_id == txn, ResultRow.is_current))
    assert row is not None
    return row


def lines(db: Session, row: ResultRow) -> dict[str, CostLineRow]:
    return {
        ln.driver: ln
        for ln in db.scalars(select(CostLineRow).where(CostLineRow.result_id == row.id))
    }


@pytest.fixture
def november(client: TestClient) -> None:
    client.post(
        "/transactions/batch",
        json=[
            ev("a", 3, l1_minutes=3.2, tokens_in=10_000, tokens_out=2_000),
            ev("b", 4, l1_minutes=10, tokens_in=20_000),
        ],
    )


def test_bills_turn_estimates_into_allocations(client: TestClient, db: Session, november):
    a = current(db, "a")
    assert (a.status, lines(db, a)["l1_time"].provenance) == ("provisional", "estimated")
    response = client.post(
        "/actuals",
        json=[
            {
                "industry": "chatbot",
                "period": "2026-11",
                "pool": "support_l1_payroll",
                "amount": 310_000,
                "capacity_units": 36_900,
            },
            {
                "industry": "chatbot",
                "period": "2026-11",
                "pool": "llm_invoice",
                "amount": 0.01,
                "currency": "USD",
            },
            {"industry": "chatbot", "period": "2026-11", "pool": "cloud_compute", "amount": 71_000},
        ],
    )
    assert response.status_code == 201, response.text
    (rec,) = response.json()
    a = current(db, "a")
    l1 = lines(db, a)["l1_time"]
    assert (l1.provenance, a.status, a.trigger, a.seq) == ("allocated", "final", "actuals", 2)
    assert l1.amount == pytest.approx(3.2 * RATE)  # 3.2 minutes at the capacity rate: 26.88
    period = rec["periods"][0]
    pools = {p["pool"]: p for p in period["pools"]}
    payroll = pools["support_l1_payroll"]
    assert payroll["attributed"] == pytest.approx(13.2 * RATE)
    assert payroll["idle"] == pytest.approx(310_000 - 13.2 * RATE)  # unused capacity, its own line
    assert payroll["attributed"] + payroll["idle"] == pytest.approx(payroll["actual"])
    llm = pools["llm_invoice"]
    measured = (30_000 * 0.15 + 2_000 * 0.60) / 1e6 * 84
    assert (llm["method"], llm["attributed"]) == ("measured", pytest.approx(measured))
    assert llm["idle"] == pytest.approx(0.01 * 84 - measured)  # the invoice gap, never dropped
    assert pools["cloud_compute"]["actual"] == 71_000


def test_a_pool_without_a_bill_keeps_results_provisional(client: TestClient, db: Session, november):
    client.post(
        "/actuals",
        json=[
            {
                "industry": "chatbot",
                "period": "2026-11",
                "pool": "support_l1_payroll",
                "amount": 310_000,
            }
        ],
    )
    a = current(db, "a")
    assert lines(db, a)["l1_time"].provenance == "allocated"
    assert lines(db, a)["compute"].provenance == "estimated"  # no compute bill yet
    assert a.status == "provisional"


def test_late_arrivals_take_the_periods_rate(client: TestClient, db: Session, november):
    client.post(
        "/actuals",
        json=[
            {
                "industry": "chatbot",
                "period": "2026-11",
                "pool": "support_l1_payroll",
                "amount": 310_000,
                "capacity_units": 36_900,
            }
        ],
    )
    client.post("/transactions", json=ev("late", 20, l1_minutes=2))
    late = lines(db, current(db, "late"))["l1_time"]
    assert (late.provenance, late.amount) == ("allocated", pytest.approx(2 * RATE))


def test_true_up_matches_the_bill(client: TestClient, db: Session, november):
    (rec,) = client.post(
        "/actuals",
        params={"true_up": True},
        json=[
            {
                "industry": "chatbot",
                "period": "2026-11",
                "pool": "support_l1_payroll",
                "amount": 1000,
            }
        ],
    ).json()
    payroll = next(p for p in rec["periods"][0]["pools"] if p["pool"] == "support_l1_payroll")
    assert payroll["trued_up"] and payroll["attributed"] == pytest.approx(1000)
    assert lines(db, current(db, "b"))["l1_time"].amount == pytest.approx(1000 * 10 / 13.2)


def test_a_bill_re_estimates_later_unbilled_months_at_its_rate(client: TestClient, db: Session):
    december = ev("dec", 1, l1_minutes=2)
    december["timestamp"] = datetime(2026, 12, 2, 6, tzinfo=UTC).isoformat()
    client.post("/transactions/batch", json=[ev("nov", 20, l1_minutes=3), december])
    before = lines(db, current(db, "dec"))["l1_time"]
    assert before.provenance == "estimated"  # from the config estimate: no bill anywhere yet
    bill = {
        "industry": "chatbot",
        "period": "2026-11",
        "pool": "support_l1_payroll",
        "amount": 310_000,
        "capacity_units": 36_900,
    }
    assert client.post("/actuals", json=[bill]).status_code == 201
    after = lines(db, current(db, "dec"))["l1_time"]
    assert after.provenance == "estimated"  # still no December bill
    assert (after.rate, after.amount) == (pytest.approx(RATE), pytest.approx(2 * RATE))


def test_true_up_endpoint_reruns_the_stored_bills(client: TestClient, db: Session, november):
    bill = {
        "industry": "chatbot",
        "period": "2026-11",
        "pool": "support_l1_payroll",
        "amount": 1000,
    }
    assert client.post("/actuals", json=[bill]).status_code == 201
    n_bills = db.scalar(select(func.count(ActualRow.id)))

    def payroll(rec: dict) -> dict:
        return next(p for p in rec["periods"][0]["pools"] if p["pool"] == "support_l1_payroll")

    on = client.post(
        "/reconciliation/true-up", params={"industry": "chatbot", "period": "2026-11"}
    ).json()
    assert payroll(on)["trued_up"] and payroll(on)["attributed"] == pytest.approx(1000)
    off = client.post(
        "/reconciliation/true-up",
        params={"industry": "chatbot", "period": "2026-11", "on": False},
    ).json()
    assert not payroll(off)["trued_up"] and payroll(off)["idle"] > 0
    assert db.scalar(select(func.count(ActualRow.id))) == n_bills  # no bill recorded again
    none = client.post(
        "/reconciliation/true-up", params={"industry": "chatbot", "period": "2026-10"}
    )
    assert none.status_code == 409


def test_reconciliation_endpoint_and_errors(client: TestClient, november):
    rec = client.get("/reconciliation", params={"industry": "chatbot"}).json()
    assert rec["currency"] == "INR"
    assert rec["periods"][0]["period"] == "2026-11"
    assert {p["pool"] for p in rec["periods"][0]["pools"]} >= {
        "support_l1_payroll",
        "cloud_compute",
    }
    assert all(p["actual"] is None and p["estimated"] >= 0 for p in rec["periods"][0]["pools"])
    drivers = {p["pool"]: p["driver_signals"] for p in rec["periods"][0]["pools"]}
    assert drivers["support_l1_payroll"] == ["l1_minutes"]  # shared by the pool's driver signal
    named = {p["pool"]: p["driver_labels"] for p in rec["periods"][0]["pools"]}
    assert named["support_l1_payroll"] == ["Support L1 time"]  # the config's label
    assert client.get("/reconciliation", params={"industry": "nobody"}).status_code == 404
    bad = client.post(
        "/actuals",
        json=[
            {"industry": "chatbot", "period": "2026-13", "pool": "support_l1_payroll", "amount": 1},
            {"industry": "chatbot", "period": "2026-11", "pool": "nope", "amount": 1},
            {
                "industry": "chatbot",
                "period": "2026-11",
                "pool": "llm_invoice",
                "amount": 1,
                "currency": "EUR",
            },
            {"industry": "nobody", "period": "2026-11", "pool": "x", "amount": 1},
        ],
    )
    assert bad.status_code == 422
    assert len(bad.json()["problems"]) == 4
