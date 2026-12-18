from __future__ import annotations

from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from tests.conftest import ROOT, latest_version

ECO = latest_version("ecommerce")
"""The live ecommerce version, from the registry: a new version needs no test edit."""


def ev(txn: str, day: int, **signals) -> dict:
    return {
        "event_id": txn,
        "transaction_id": txn,
        "industry": "ecommerce",
        "transaction_type": "order_status",
        "channel": "chat",
        "timestamp": datetime(2026, 11, day, 6, tzinfo=UTC).isoformat(),
        "signals": {"status": "completed", "tokens_in": 2000, **signals},
    }


LOOP = ["where is my order", "where is my order?"]


@pytest.fixture
def seeded(client: TestClient) -> None:
    client.post(
        "/transactions/batch",
        json=[
            ev("loop1", 3, turns=LOOP),
            ev("loop2", 9, turns=LOOP),
            ev("err", 4, http_status=500),
            ev("ok", 5, response_text="It is on its way"),
        ],
    )


def draft(penalty: int) -> str:
    """The live ecommerce config as the next version's draft, with a new loop penalty."""
    text = (ROOT / "configs" / "ecommerce" / f"v{ECO}.yaml").read_text()
    return text.replace(f"version: {ECO}", f"version: {ECO + 1}").replace(
        "{id: loop, outcome: looped, value: -10}",
        f"{{id: loop, outcome: looped, value: {penalty}}}",
    )


def test_preview_from_yaml_saves_nothing(client: TestClient, seeded):
    impact = client.post("/configs/ecommerce/preview", json={"yaml": draft(-30)}).json()
    assert (impact["draft_version"], impact["changed"]) == (ECO + 1, 2)
    assert (impact["date_from"], impact["date_to"]) == ("2026-10-11", "2026-11-09")
    assert impact["draft"]["value"] == pytest.approx(impact["current"]["value"] - 40)
    looped = next(o for o in impact["by_outcome"] if o["outcome"] == "looped")
    assert (looped["current"]["value"], looped["draft"]["value"]) == (-20, -60)
    assert client.get("/transactions/loop1").json()["outcome_value"] == -10  # unchanged
    assert [v["version"] for v in client.get("/configs/ecommerce/versions").json()] == list(
        range(ECO, 0, -1)
    )


def test_preview_a_saved_draft_then_publish_with_rescore(client: TestClient, seeded):
    assert (
        client.post("/configs", json={"name": "ecommerce", "yaml": draft(-30)}).status_code == 201
    )
    impact = client.post(
        "/configs/ecommerce/preview",
        json={"version": ECO + 1, "from": "2026-11-01", "to": "2026-11-05"},
    ).json()
    assert impact["changed"] == 1  # only loop1 falls in the window
    published = client.post(
        "/configs/ecommerce/publish", json={"version": ECO + 1, "rescore": True}
    ).json()
    assert published["rescored"] == 4
    loop = client.get("/transactions/loop1").json()
    assert (loop["config_version"], loop["outcome_value"], loop["history"][0]["trigger"]) == (
        ECO + 1,
        -30,
        "publish",
    )


def test_rollback_with_rescore(client: TestClient, seeded):
    client.post("/configs", json={"name": "ecommerce", "yaml": draft(-30)})
    client.post("/configs/ecommerce/publish", json={"version": ECO + 1, "rescore": True})
    back = client.post(
        "/configs/ecommerce/rollback", params={"to": 3}, json={"rescore": True}
    ).json()
    assert (back["version"], back["rescored"]) == (ECO + 2, 4)
    assert client.get("/transactions/loop1").json()["outcome_value"] == -10


def test_preview_errors(client: TestClient, seeded):
    assert client.post("/configs/ecommerce/preview", json={}).status_code == 422
    assert client.post("/configs/ecommerce/preview", json={"version": ECO + 5}).status_code == 404
    bad = client.post(
        "/configs/ecommerce/preview",
        json={"yaml": draft(-30).replace("currency: USD", "currency: x")},
    )
    assert bad.status_code == 422
    assert client.post("/configs/nobody/preview", json={"yaml": draft(-30)}).status_code == 404
