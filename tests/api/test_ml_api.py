from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from roi_api.settings import get_settings

EVALUATION = {
    "transactions": 10,
    "accuracy": 0.9,
    "macro_f1": 0.85,
    "per_class": {
        c: {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 2}
        for c in ("success", "wrong", "looped", "errored", "no_answer")
    },
    "confusion": {"success": {"success": 2}},
    "decided_by": {"rule": 0.8, "ml": 0.2},
    "model": "TF-IDF and logistic regression",
    "loop_similarity": "embedding",
    "held_out_templates": 12,
}


@pytest.fixture
def models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "metrics.json").write_text(json.dumps({"ecommerce": EVALUATION}))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def test_ml_metrics_serve_the_evaluation_and_who_decided(client: TestClient, models: Path):
    client.post(
        "/transactions",
        json={
            "event_id": "e1",
            "transaction_id": "t1",
            "industry": "ecommerce",
            "transaction_type": "add_to_cart",
            "timestamp": "2026-11-03T10:00:00+00:00",
            "signals": {"cart_updated": True, "cart_value": 10, "status": "completed"},
        },
    )
    body = client.get("/ml/metrics", params={"industry": "ecommerce"}).json()
    assert body["evaluation"]["macro_f1"] == 0.85
    assert body["evaluation"]["per_class"]["wrong"]["support"] == 2
    assert body["decided_by"] == {"rule": 1}
    assert (body["needs_review"], body["labels"]) == (0, 0)
    none = client.get("/ml/metrics", params={"industry": "chatbot"}).json()
    assert none["evaluation"] is None  # no model evaluated for it
