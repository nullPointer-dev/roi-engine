from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_and_docs(client: TestClient):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["engine"] == "roi_engine"
    assert body["seed"] is None and body["model_version"] is None  # nothing seeded yet
    assert body["live"] == {}  # no live simulator running
    assert client.get("/docs").status_code == 200
    assert "/health" in client.get("/openapi.json").json()["paths"]


def test_health_reports_the_seed_fingerprint(client: TestClient, db):
    from roi_api.services import fingerprint

    fingerprint.save(db, {"configs": "abc", "model_version": "gbm-1234", "seed_code": 1})
    body = client.get("/health").json()
    assert body["model_version"] == "gbm-1234"
    assert body["seed"]["configs"] == "abc"


def test_cors_allows_only_the_configured_origin(db, monkeypatch):
    from fastapi.testclient import TestClient

    from roi_api.main import create_app
    from roi_api.settings import get_settings

    monkeypatch.setenv("CORS_ORIGINS", "https://demo.example")
    get_settings.cache_clear()
    try:
        c = TestClient(create_app(db.info["factory"], sweep_seconds=0))
        ok = c.get("/health", headers={"Origin": "https://demo.example"})
        assert ok.headers.get("access-control-allow-origin") == "https://demo.example"
        other = c.get("/health", headers={"Origin": "https://elsewhere.example"})
        assert "access-control-allow-origin" not in other.headers
        # the deployed static site opens Live mode's stream on the API's own URL
        c.app.state.live.rate = 50
        with c.stream(
            "GET",
            "/stream",
            params={"industry": "chatbot", "limit": 1},
            headers={"Origin": "https://demo.example"},
        ) as r:
            assert r.headers.get("access-control-allow-origin") == "https://demo.example"
            assert any(line.startswith("event: transaction") for line in r.iter_lines())
    finally:
        get_settings.cache_clear()
