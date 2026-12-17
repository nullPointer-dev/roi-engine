"""The SDK end to end: the toy chatbot's conversations get scored."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import ROOT

sys.path.insert(0, str(ROOT / "sdk"))
sys.path.insert(0, str(ROOT / "examples"))

import toy_chatbot
from roi_client import RoiClient


def client_for(api: TestClient, **kw) -> RoiClient:
    return RoiClient(
        industry="chatbot",
        transport=lambda path, payload: api.post(path, json=payload).json(),
        **kw,
    )


def test_toy_chatbot_is_scored(client: TestClient):
    done = toy_chatbot.main(client_for(client))
    assert len(done) == 3
    outcomes = {t.transaction_type: t.response["results"][0]["outcome"] for t in done}
    assert outcomes["refund_status"] == "looped"
    assert outcomes["order_tracking"] == "success"
    crashed = client.get("/transactions", params={"industry": "chatbot", "sort": "ts"}).json()
    assert crashed["total"] == 4  # the crashed conversation was still sent and scored


def test_errors_inside_a_transaction_are_recorded(client: TestClient):
    sdk = client_for(client)

    def crash() -> None:
        with sdk.transaction("refund_status", transaction_id="boom") as txn:
            seen.append(txn)
            txn.event(tokens_in=10)
            raise ValueError("nope")

    seen = []
    with pytest.raises(ValueError, match="nope"):
        crash()
    (txn,) = seen
    signals = txn.events[-1]["signals"]
    assert signals == {"error": True, "error_type": "ValueError"}
    assert txn.response["transactions"] == 1


def test_decorator_passes_the_transaction(client: TestClient):
    sdk = client_for(client)

    @sdk.track_transaction("order_tracking", channel="app_chat")
    def handle(question: str, txn=None) -> str:
        txn.finish(status="completed", response_text="tomorrow", turns=[question])
        return "tomorrow"

    @sdk.track_transaction("order_tracking")
    def plain() -> int:
        return 7

    assert handle("when?") == "tomorrow"
    assert plain() == 7
    rows = client.get("/transactions", params={"channel": "app_chat"}).json()
    assert rows["total"] == 1


def test_sending_never_breaks_the_host(tmp_path: Path):
    def broken(path, payload):
        raise ConnectionError("down")

    quiet = RoiClient(industry="x", transport=broken)
    with quiet.transaction("t") as txn:
        txn.event(a=1)
    assert txn.response is None
    loud = RoiClient(industry="x", transport=broken, raise_errors=True)
    with pytest.raises(ConnectionError, match="down"), loud.transaction("t") as txn:
        txn.event(a=1)
    assert quiet.send([]) is None
