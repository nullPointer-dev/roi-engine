from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_and_docs(client: TestClient):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["engine"] == "roi_engine"
    assert body["seed"] is None and body["model_version"] is None  # nothing seeded yet
    assert client.get("/docs").status_code == 200
    assert "/health" in client.get("/openapi.json").json()["paths"]


def test_health_reports_the_seed_fingerprint(client: TestClient, db):
    from roi_api.services import fingerprint

    fingerprint.save(db, {"configs": "abc", "model_version": "gbm-1234", "seed_code": 1})
    body = client.get("/health").json()
    assert body["model_version"] == "gbm-1234"
    assert body["seed"]["configs"] == "abc"
