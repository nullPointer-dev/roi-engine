from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_and_docs(client: TestClient):
    assert client.get("/health").json() == {"status": "ok", "engine": "roi_engine"}
    assert client.get("/docs").status_code == 200
    assert "/health" in client.get("/openapi.json").json()["paths"]
