from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from roi_api.db.tables import LabelRow


def ev(txn: str, **signals) -> dict:
    return {
        "event_id": f"{txn}-1",
        "transaction_id": txn,
        "industry": "chatbot",
        "transaction_type": "order_tracking",
        "channel": "web_chat",
        "timestamp": "2026-11-03T10:00:00+00:00",
        "signals": {"status": "completed", "ai_turns": 1, **signals},
    }


def test_the_queue_lists_what_needs_a_person_with_what_was_said(client: TestClient):
    client.post(
        "/transactions/batch",
        json=[
            ev("quiet", turns=["is it shipped yet"]),
            ev("ok", response_text="Order 1 arrives today"),
        ],
    )
    queue = client.get("/review", params={"industry": "chatbot"}).json()
    assert queue["total"] == 1 and queue["threshold"] == 0.6
    (item,) = queue["items"]
    assert (item["transaction_id"], item["method"], item["request"]) == (
        "quiet",
        "fallback",
        "is it shipped yet",
    )
    assert item["reply"] is None and item["context"] == []


def test_the_queue_shows_the_message_the_reply_answers_and_the_rest_as_context(
    client: TestClient,
):
    # The reply answers the first message, as the classifier and the judge read it. A
    # queue that showed the last message would pair the reply with another question.
    first = "can my mother get an appointment with doctor iyer tomorrow"
    then = "Please book a teleconsultation with Doctor Iyer"
    client.post("/transactions", json=ev("two", turns=[first, then]))
    (item,) = client.get("/review", params={"industry": "chatbot"}).json()["items"]
    assert (item["request"], item["context"]) == (first, [then])


def test_a_review_label_rescores_and_is_kept_for_training(client: TestClient, db: Session):
    client.post(
        "/transactions", json=ev("t", turns=["where is it"], response_text="Our stores open at ten")
    )
    receipt = client.post("/review/t", json={"outcome": "wrong", "author": "ana"}).json()
    assert (receipt["outcome"], receipt["method"], receipt["status"]) == ("wrong", "human", "final")
    assert receipt["outcome_value"] == -45  # chatbot v4's wrong penalty
    assert receipt["history"][0]["trigger"] == "review"
    (label,) = db.scalars(select(LabelRow)).all()
    assert (label.source, label.label, label.text_snapshot) == (
        "review",
        "wrong",
        "Our stores open at ten",
    )
    assert client.get("/ml/metrics", params={"industry": "chatbot"}).json()["labels"] == 1
    assert client.post("/review/t", json={"outcome": "great"}).status_code == 422
    assert client.post("/review/nobody", json={"outcome": "wrong"}).status_code == 404
