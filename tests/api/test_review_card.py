"""The review card's figures: what each answer is worth, what the queue still moves,
and the queue narrowed to what the judge disagreed with or has not read."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.orm import Session

from roi_api.db.tables import ResultRow
from roi_api.services.review import judge_reason, text_p_wrong
from tests.api.test_review_api import ev


def waiting(client: TestClient, **params) -> dict:
    return client.get("/review", params={"industry": "chatbot", **params}).json()


def test_each_item_carries_what_either_answer_is_worth(client: TestClient):
    client.post(
        "/transactions/batch",
        json=[
            ev("o1", turns=["where is my order"]),
            {
                **ev("p1", turns=["is the jar big"], basket_value=1000),
                "transaction_type": "product_question",
            },
        ],
    )
    items = {i["transaction_id"]: i for i in waiting(client)["items"]}
    assert items["o1"]["value_if_answered"] == 62  # the type's success value
    assert items["o1"]["value_if_wrong"] == -45
    assert items["p1"]["value_if_answered"] == pytest.approx(1000 * 0.044)  # the formula
    assert items["p1"]["value_if_wrong"] == -45
    assert items["o1"]["value_now"] == -35  # the fallback's no answer, as scored now


def test_at_stake_covers_every_waiting_item_not_just_the_page(client: TestClient):
    client.post(
        "/transactions/batch",
        json=[ev(f"s{i}", turns=["where is it"]) for i in range(3)]
        + [{**ev("s3", turns=["jar?"], basket_value=500), "transaction_type": "product_question"}],
    )
    first = waiting(client, limit=1)
    seen, cursor = list(first["items"]), first["next_cursor"]
    while cursor:
        page = waiting(client, limit=1, cursor=cursor)
        seen += page["items"]
        cursor = page["next_cursor"]
    assert len(seen) == first["total"] == 4
    swing = sum(abs(i["value_if_answered"] - i["value_if_wrong"]) for i in seen)
    assert first["at_stake"] == pytest.approx(swing, abs=0.01)


def test_kind_narrows_the_page_and_the_counts_still_add_up(client: TestClient, db: Session):
    client.post("/transactions/batch", json=[ev(f"k{i}", turns=["where is it"]) for i in range(4)])
    # two the judge read and disputed, one it has not read, one left to the fallback
    for txn, method in (("k0", "judge"), ("k1", "judge"), ("k2", "ml")):
        db.execute(
            update(ResultRow)
            .where(ResultRow.transaction_id == txn, ResultRow.is_current)
            .values(method=method)
        )
    db.commit()
    q = waiting(client)
    assert (
        q["judge_disagreed"] + q["not_read"] + q["without_judge"] + q["fallback"] == q["total"] == 4
    )
    assert {i["transaction_id"] for i in waiting(client, kind="disagreed")["items"]} == {"k0", "k1"}
    assert {i["transaction_id"] for i in waiting(client, kind="not_read")["items"]} == {"k2"}
    narrowed = waiting(client, kind="disagreed")
    assert narrowed["total"] == 4  # the counts cover the whole queue
    assert client.get("/review", params={"kind": "other"}).status_code == 422


def test_the_judges_words_and_the_text_only_reading():
    reason = "the judge (success) and the classifier (wrong) disagree: Gives the delivery date"
    assert judge_reason(reason, "judge") == "Gives the delivery date"
    assert judge_reason(reason, "ml") is None
    assert text_p_wrong({"leans": "success", "text_side": 0.83}) == pytest.approx(0.17)
    assert text_p_wrong({"leans": "wrong", "text_side": 0.7}) == pytest.approx(0.7)
    assert text_p_wrong(None) is None


def test_undo_puts_a_labelled_item_back_in_the_queue(client: TestClient, db: Session):
    client.post("/transactions", json=ev("u1", turns=["where is it"]))
    before = waiting(client)
    (item,) = before["items"]
    assert client.post("/review/u1", json={"outcome": "wrong"}).json()["method"] == "human"
    assert waiting(client)["total"] == before["total"] - 1
    receipt = client.delete("/review/u1", params={"tenant": "default"}).json()
    assert (receipt["method"], receipt["status"]) == (item["method"], "needs_review")
    after = waiting(client)
    assert after["total"] == before["total"]
    assert after["items"][0]["value_now"] == item["value_now"]
    assert [h["trigger"] for h in receipt["history"]][:2] == ["review", "review"]
    # nothing left to undo
    assert client.delete("/review/u1").status_code == 404
