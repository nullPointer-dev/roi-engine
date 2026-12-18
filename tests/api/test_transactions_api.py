from __future__ import annotations

from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from tests.conftest import ROOT, latest_version

ECO = latest_version("ecommerce")
"""The live ecommerce version, from the registry: a new version needs no test edit."""


def ev(txn: str, day: int, ttype: str = "add_to_cart", channel: str = "web", **signals) -> dict:
    return {
        "event_id": f"{txn}-{len(signals)}-{day}",
        "transaction_id": txn,
        "industry": "ecommerce",
        "transaction_type": ttype,
        "channel": channel,
        "timestamp": datetime(2026, 11, day, 6, tzinfo=UTC).isoformat(),
        "signals": {"status": "completed", "tokens_in": 1000, **signals},
    }


@pytest.fixture
def seeded(client: TestClient) -> None:
    body = client.post(
        "/transactions/batch",
        json=[
            ev("ok1", 3, cart_updated=True, cart_value=100, agent_minutes=2),
            ev("ok2", 4, cart_updated=True, cart_value=300),
            ev("bad", 5, item_mismatch=True),
            ev("err", 6, ttype="order_status", channel="chat", http_status=503),
            ev(
                "loop",
                20,
                ttype="order_status",
                channel="chat",
                turns=["where is it", "where is it?"],
            ),
        ],
    ).json()
    assert body["transactions"] == 5


def ids(page: dict) -> list[str]:
    return [i["transaction_id"] for i in page["items"]]


def test_filters_sorting_and_paging(client: TestClient, seeded):
    page = client.get("/transactions", params={"industry": "ecommerce"}).json()
    assert page["total"] == 5 and ids(page)[0] == "loop"  # newest first
    assert ids(client.get("/transactions", params={"outcome": "wrong"}).json()) == ["bad"]
    assert ids(
        client.get("/transactions", params={"journey": "after_sale", "sort": "net"}).json()
    ) == ["loop", "err"]
    assert set(ids(client.get("/transactions", params={"team": "support"}).json())) == {"ok1"}
    assert ids(
        client.get(
            "/transactions", params={"from": "2026-11-05", "to": "2026-11-06", "sort": "ts"}
        ).json()
    ) == ["bad", "err"]
    assert ids(client.get("/transactions", params={"q": "ok"}).json()) == ["ok2", "ok1"]
    by_roi = client.get("/transactions", params={"sort": "-roi"}).json()["items"]
    rois = [i["roi"] for i in by_roi]
    assert rois == sorted(rois, reverse=True)

    first = client.get("/transactions", params={"limit": 2, "sort": "ts"}).json()
    second = client.get(
        "/transactions", params={"limit": 2, "sort": "ts", "cursor": first["next_cursor"]}
    ).json()
    third = client.get(
        "/transactions", params={"limit": 2, "sort": "ts", "cursor": second["next_cursor"]}
    ).json()
    assert ids(first) + ids(second) + ids(third) == ["ok1", "ok2", "bad", "err", "loop"]
    assert third["next_cursor"] is None
    assert client.get("/transactions", params={"sort": "colour"}).status_code == 400
    assert client.get("/transactions", params={"cursor": "%%%"}).status_code == 400


def test_receipt(client: TestClient, seeded):
    r = client.get("/transactions/ok1").json()
    assert (r["currency"], r["outcome"], r["config_version"]) == ("USD", "success", ECO)
    by_driver = {ln["driver"]: ln for ln in r["cost_lines"]}
    assert by_driver["agent_time"]["signal"] == "agent_minutes"  # the pool's driver signal
    rule = r["rule"]
    # the rule in words from the config's labels (v4 labels cart_updated "update the
    # basket"), and as written
    assert (rule["id"], rule["text"], rule["of"]) == ("cart_updated", "update the basket", 7)
    assert rule["condition"] == "cart_updated = true"
    assert rule["position"] == 6  # the first match wins, in config order
    assert rule["evidence"] == [
        {
            "field": "cart_updated",
            "op": "eq",
            "value": True,
            "actual": True,
            "held": True,
            "text": "updated basket yes",
        }
    ]
    assert (
        r["value_rule"]["id"] == "cart_margin" and r["value_rule"]["value"] == "cart_value * 0.03"
    )
    lines = {ln["driver"]: ln for ln in r["cost_lines"]}
    assert (
        lines["agent_time"]["owner_team"] == "support"
        and lines["agent_time"]["provenance"] == "estimated"
    )
    assert (
        lines["llm_input"]["label"] == "LLM input tokens"
        and lines["llm_input"]["original_currency"] is None
    )
    assert r["cost_to_serve"] == pytest.approx(r["infra"] + r["labour"])
    assert r["net_value"] == pytest.approx(r["outcome_value"] - r["cost_to_serve"])
    assert r["lineage"][-1] == f"ecommerce@v{ECO}" and len(r["config_hash"]) == 64
    assert r["signals"]["cart_value"] == 100 and r["event_count"] == 1
    assert [h["seq"] for h in r["history"]] == [1]
    assert client.get("/transactions/nope").status_code == 404


def test_late_outcome_rescores_and_keeps_history(client: TestClient, seeded):
    r = client.patch(
        "/transactions/ok2/outcome",
        json={"outcome": "wrong", "reason": "wrong size shipped", "author": "ops"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["outcome"], body["method"], body["outcome_value"], body["reason"]) == (
        "wrong",
        "human",
        -5,
        "wrong size shipped",
    )
    assert [(h["seq"], h["trigger"], h["outcome"]) for h in body["history"]] == [
        (2, "late_outcome", "wrong"),
        (1, "ingest", "success"),
    ]
    # a later event re-scores the transaction, and the person's label still stands
    client.post("/transactions", json=ev("ok2", 4, extra=1))
    assert client.get("/transactions/ok2").json()["outcome"] == "wrong"
    custom = client.patch("/transactions/ok1/outcome", json={"outcome": "partial_success"}).json()
    assert (custom["outcome"], custom["custom_label"]) == ("success", "partial_success")
    assert client.patch("/transactions/ok1/outcome", json={"outcome": "great"}).status_code == 422
    assert client.patch("/transactions/nope/outcome", json={"outcome": "wrong"}).status_code == 404


def test_rescore_after_a_back_dated_config(client: TestClient, seeded):
    nxt = (ROOT / "configs" / "ecommerce" / f"v{ECO}.yaml").read_text()
    nxt = nxt.replace(f"version: {ECO}", f"version: {ECO + 1}").replace(
        "{id: loop, outcome: looped, value: -10}", "{id: loop, outcome: looped, value: -30}"
    )
    assert client.post("/configs", json={"name": "ecommerce", "yaml": nxt}).status_code == 201
    client.post("/configs/ecommerce/publish", json={"version": ECO + 1})
    out = client.post(
        "/rescore", params={"industry": "ecommerce", "from": "2026-11-01", "to": "2026-11-30"}
    ).json()
    assert out["transactions"] == 5
    assert out["after"]["value"] == pytest.approx(out["before"]["value"] - 20)
    loop = client.get("/transactions/loop").json()
    assert (loop["config_version"], loop["outcome_value"], loop["history"][0]["trigger"]) == (
        ECO + 1,
        -30,
        "rescore",
    )
