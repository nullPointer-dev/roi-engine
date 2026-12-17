from __future__ import annotations

from fastapi.testclient import TestClient

from roi_api.main import app


def test_health_and_docs():
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok", "engine": "roi_engine"}
    assert client.get("/docs").status_code == 200
    assert "/health" in client.get("/openapi.json").json()["paths"]
