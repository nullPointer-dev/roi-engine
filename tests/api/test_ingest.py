from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from roi_api.db.tables import EventRow, IngestCounterRow, ResultRow, TransactionRow
from roi_api.services.scoring import sweep_idle
from tests.conftest import latest_version

NOW = datetime.now(UTC)


def ev(
    event_id: str,
    txn: str,
    *,
    industry: str = "ecommerce",
    ttype: str = "add_to_cart",
    ago: timedelta = timedelta(days=30),
    **signals,
) -> dict:
    return {
        "event_id": event_id,
        "transaction_id": txn,
        "industry": industry,
        "transaction_type": ttype,
        "channel": "web",
        "timestamp": (NOW - ago).isoformat(),
        "signals": signals,
    }


def results(db: Session, txn: str) -> list[ResultRow]:
    db.expire_all()
    return list(
        db.scalars(select(ResultRow).where(ResultRow.transaction_id == txn).order_by(ResultRow.seq))
    )


def test_single_event_is_scored(client: TestClient, db: Session):
    body = client.post(
        "/transactions",
        json=ev(
            "e1",
            "t1",
            cart_updated=True,
            cart_value=50,
            status="completed",
            compute_ms=100,
            agent_minutes=2,
        ),
    ).json()
    assert (body["accepted"], body["duplicates"], body["transactions"]) == (1, 0, 1)
    (r,) = body["results"]
    assert (r["outcome"], r["status"], r["config_version"]) == (
        "success",
        "provisional",
        latest_version("ecommerce"),
    )
    assert r["outcome_value"] == 1.5
    (row,) = results(db, "t1")
    local_month = (NOW - timedelta(days=30)).astimezone(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m")
    assert (row.journey, row.month) == ("purchase", local_month)


def test_resent_events_are_ignored(client: TestClient, db: Session):
    event = ev("e1", "t1", cart_updated=True, status="completed")
    client.post("/transactions", json=event)
    again = client.post("/transactions/batch", json=[event, event]).json()
    assert (again["accepted"], again["duplicates"], again["transactions"]) == (0, 2, 0)
    assert len(results(db, "t1")) == 1
    assert db.scalar(select(func.sum(IngestCounterRow.duplicates))) == 2


def test_multi_step_open_then_closed_then_history(client: TestClient, db: Session):
    recent = timedelta(minutes=2)
    client.post("/transactions", json=ev("a", "t", ago=recent, compute_ms=50))
    (first,) = results(db, "t")
    assert (first.state, first.status, first.seq) == ("open", "open", 1)
    client.post(
        "/transactions",
        json=ev("b", "t", ago=timedelta(minutes=1), cart_updated=True, status="completed"),
    )
    rows = results(db, "t")
    assert len(rows) == 1  # an open result is overwritten in place, not kept as history
    assert (rows[0].state, rows[0].outcome, rows[0].seq) == ("closed", "success", 1)
    client.post("/transactions", json=ev("c", "t", ago=timedelta(seconds=30), item_mismatch=True))
    rows = results(db, "t")
    assert [(r.seq, r.is_current, r.outcome) for r in rows] == [
        (1, False, "success"),
        (2, True, "wrong"),
    ]
    txn = db.get(TransactionRow, ("default", "t"))
    assert txn is not None and txn.event_count == 3


def test_each_event_is_scored_with_its_own_industrys_config(client: TestClient, db: Session):
    body = client.post(
        "/transactions/batch",
        json=[
            ev("x1", "shop1", cart_updated=True, cart_value=100, status="completed"),
            ev(
                "x2",
                "bot1",
                industry="chatbot",
                ttype="order_tracking",
                status="completed",
                response_text="It arrives on Friday",
                ai_turns=2,
            ),
        ],
    ).json()
    by = {r["transaction_id"]: r for r in body["results"]}
    assert (
        by["shop1"]["industry"] == "ecommerce" and by["shop1"]["outcome_value"] == 3.0
    )  # USD, 3% of 100
    assert (
        by["bot1"]["industry"] == "chatbot"
        and by["bot1"]["outcome_value"] == 62  # chatbot v4: a bot-answered order
    )  # INR, chatbot v3
    rows = {r.transaction_id: r for r in db.scalars(select(ResultRow))}
    assert rows["shop1"].config_name == "ecommerce" and rows["bot1"].config_name == "chatbot"
    assert rows["bot1"].journey == "orders"


def test_unknown_industry_is_rejected_and_not_stored(client: TestClient, db: Session):
    body = client.post("/transactions", json=ev("z", "t", industry="nobody")).json()
    assert body["accepted"] == 0
    assert body["rejected"][0]["reason"].startswith("no published config")
    assert db.scalar(select(func.count()).select_from(EventRow)) == 0


def test_upload_jsonl_and_csv(client: TestClient, db: Session):
    lines = [
        json.dumps(ev("j1", "u1", cart_updated=True, status="completed")),
        "not json",
        "[1]",
        json.dumps({"event_id": "j2"}),
    ]
    body = client.post(
        "/transactions/upload", files={"file": ("events.jsonl", "\n".join(lines))}
    ).json()
    assert body["accepted"] == 1
    assert sorted(r["line"] for r in body["rejected"]) == [2, 3, 4]
    ts = (NOW - timedelta(days=30)).isoformat()
    csv_text = (
        "event_id,transaction_id,industry,transaction_type,channel,timestamp,cart_updated,cart_value,status,tags\n"
        f'c1,u2,ecommerce,add_to_cart,web,{ts},true,80,completed,"[1, 2]"\n'
        f"c2,u3,ecommerce,add_to_cart,web,not-a-time,true,80,completed,\n"
    )
    body = client.post(
        "/transactions/upload", files={"file": ("events.csv", csv_text, "text/csv")}
    ).json()
    assert body["accepted"] == 1 and body["rejected"][0]["line"] == 3
    stored = db.get(EventRow, "c1")
    assert stored is not None
    assert stored.signals == {
        "cart_updated": True,
        "cart_value": 80,
        "status": "completed",
        "tags": [1, 2],
    }
    assert body["results"][0]["outcome_value"] == 2.4


def test_open_transactions_count_as_open_not_as_an_outcome(client: TestClient, db: Session):
    client.post("/transactions", json=ev("q", "quiet", ago=timedelta(minutes=5), compute_ms=10))
    (row,) = results(db, "quiet")
    assert (row.status, row.outcome_value, row.value_rule_id) == ("open", 0.0, None)
    assert row.cost_to_serve > 0  # its cost so far
    economics = client.get("/roi/outcomes", params={"industry": "ecommerce"}).json()
    assert economics["rows"] == [] and economics["open"]["count"] == 1
    assert economics["open"]["cost"] == pytest.approx(row.cost_to_serve)
    summary = client.get("/roi/summary", params={"industry": "ecommerce"}).json()["total"]
    assert (summary["count"], summary["open"], summary["penalties"]) == (1, 1, 0.0)
    by_outcome = client.get("/transactions", params={"outcome": row.outcome}).json()
    assert by_outcome["total"] == 0  # an outcome filter never finds an open transaction
    assert client.get("/transactions", params={"status": "open"}).json()["total"] == 1


def test_idle_sweep_leaves_seeded_transactions_as_the_seed_judged_them(
    client: TestClient, db: Session
):
    # The seed judged idleness at the demo's end; the wall clock must not change that.
    client.post("/transactions", json=ev("s", "seeded", ago=timedelta(minutes=5), compute_ms=10))
    client.post("/transactions", json=ev("l", "live", ago=timedelta(minutes=5), compute_ms=10))
    (seeded,) = results(db, "seeded")
    seeded.trigger = "seed"
    db.commit()
    assert sweep_idle(db, now=NOW + timedelta(days=60)) == 1
    assert results(db, "seeded")[-1].state == "open"
    assert [r.state for r in results(db, "live")][-1] == "closed"


def test_idle_sweep_closes_quiet_transactions(client: TestClient, db: Session):
    client.post("/transactions", json=ev("q", "quiet", ago=timedelta(minutes=5), compute_ms=10))
    assert results(db, "quiet")[0].state == "open"
    assert sweep_idle(db, now=NOW + timedelta(minutes=10)) == 0  # 15 minutes quiet: not yet
    assert sweep_idle(db, now=NOW + timedelta(minutes=40)) == 1
    (row,) = results(db, "quiet")
    assert (row.state, row.closed_by, row.outcome, row.trigger) == (
        "closed",
        "idle",
        "no_answer",
        "idle",
    )


def test_batch_size_limit(client: TestClient):
    events = [ev(f"b{i}", f"t{i}") for i in range(10_001)]
    assert client.post("/transactions/batch", json=events).status_code == 413
