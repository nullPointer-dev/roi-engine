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


CLASSIFIER = {
    "version": "gbm-abc123",
    "chosen": "gbm(max_leaf_nodes=15)",
    "calibration": {"ecommerce": {"calibration": "platt", "lo": 0.1, "hi": 0.8}},
    "test": {
        "ecommerce": {
            "examples": 575,
            "templates": 7,
            "expected_wrong_share": 0.05,
            "precision_wrong_exact": {
                "interval": [0.31, 0.92],
                "true_positives": 8,
                "false_positives": 2,
                "wrong": 10,
                "success": 90,
            },
            "pr_auc": 0.94,
            "brier": 0.05,
            "cascade": {
                "precision_wrong": 0.97,
                "recall_wrong": 0.6,
                "automatic": 0.4,
                "misattributed_per_1000": 105.0,
                "misattributed_with_band_per_1000": 310.0,
            },
            "intervals": {
                "pr_auc": [0.86, 0.98],
                "brier": [0.03, 0.08],
                "precision_wrong": [0.95, 0.99],
                "recall_wrong": None,
                "automatic": [0.3, 0.5],
                "misattributed_per_1000": [40.0, 200.0],
            },
            "currency": "USD",
        }
    },
}
JUDGE = {
    "industries": {
        "ecommerce": {
            "model": "some/model",
            "judge": {"wrong": {"f1": 0.93}},
            "agreement_in_band": 0.71,
            "cascade": {"automatic": 0.9, "accuracy": 0.95, "review": 0.1},
            "cost": {"per_call": 0.00008, "currency": "USD"},
        }
    }
}


def test_ml_metrics_serve_the_classifier_with_intervals_and_the_judge(
    client: TestClient, models: Path, db
):
    from sqlalchemy import select

    from roi_api.db.tables import CostLineRow, ResultRow

    (models / "classifier_metrics.json").write_text(json.dumps(CLASSIFIER))
    (models / "judge_metrics.json").write_text(json.dumps(JUDGE))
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
    result_id = db.scalar(select(ResultRow.id).where(ResultRow.is_current))
    db.add(
        CostLineRow(
            result_id=result_id,
            driver="judge",
            category="infra",
            provenance="measured",
            owner_team="platform",
            amount=0.25,
        )
    )
    db.commit()
    body = client.get("/ml/metrics", params={"industry": "ecommerce"}).json()
    c = body["classifier"]
    assert (c["version"], c["calibration"], c["lo"], c["hi"]) == ("gbm-abc123", "platt", 0.1, 0.8)
    assert c["pr_auc"] == {"value": 0.94, "low": 0.86, "high": 0.98}
    assert c["recall_wrong"] == {"value": 0.6, "low": None, "high": None}  # no interval
    assert c["misattributed_per_1000"]["high"] == 200.0 and c["currency"] == "USD"
    # also with the band's provisional leanings, which has no interval
    assert c["misattributed_with_band_per_1000"] == {"value": 310.0, "low": None, "high": None}
    assert c["judge"]["agreement_in_band"] == 0.71 and c["judge"]["review_share"] == 0.1
    # the exact figure's value is at the expected share, as its interval is: hit rates
    # 8/10 and 2/90 mixed at 5% wrong, not the sample's 8 of 10
    exact = c["precision_exact"]
    assert exact["value"] == pytest.approx(0.05 * 0.8 / (0.05 * 0.8 + 0.95 * 2 / 90))
    assert (exact["low"], exact["high"]) == (0.31, 0.92)
    assert body["judge_cost"] == pytest.approx(0.25)
    assert client.get("/ml/metrics", params={"industry": "chatbot"}).json()["classifier"] is None


def test_an_industry_with_automatic_wrong_calls_off_says_so_with_its_nested_check(
    client: TestClient, models: Path
):
    off = json.loads(json.dumps(CLASSIFIER))
    off["calibration"]["ecommerce"].update(
        hi=1.000001,
        automatic_wrong=False,
        automatic_wrong_switch="off",
        nested={
            "precision": 0.37,
            "recall": 0.12,
            "calls": 363,
            "right_calls": 336,
            "min_precision": 0.8,
            "passes": False,
        },
    )
    (models / "classifier_metrics.json").write_text(json.dumps(off))
    c = client.get("/ml/metrics", params={"industry": "ecommerce"}).json()["classifier"]
    assert c["automatic_wrong"] is False
    assert c["nested"] == {
        "precision": 0.37,
        "recall": 0.12,
        "calls": 363,
        "right_calls": 336,
        "min_precision": 0.8,
        "on": False,
    }
    # a report from before the switch has no nested check
    (models / "classifier_metrics.json").write_text(json.dumps(CLASSIFIER))
    c = client.get("/ml/metrics", params={"industry": "ecommerce"}).json()["classifier"]
    assert c["nested"] is None and c["automatic_wrong"] is True


def test_the_monthly_wrong_share_is_estimated_and_compared_with_the_assumption(client, monkeypatch):
    from roi_api.services import scoring
    from roi_engine import Outcome, Prediction

    class LowRisk:  # every reply looks fine: p' of 0.01 at the assumed share
        def predict(self, text, ctx):
            return Prediction(Outcome.SUCCESS, 0.99, "fine", decided=True, p_wrong=0.01)

    monkeypatch.setattr(scoring, "classifier", lambda: LowRisk())
    # the prior the model shifted with, as its report records it
    from roi_api.services import ml as ml_service

    report = {"calibration": {"chatbot": {"expected_wrong_share": 0.045}}}
    evaluation: dict = {}
    reports = {"classifier_metrics.json": report, "metrics.json": evaluation}
    monkeypatch.setattr(ml_service, "_read", lambda name: reports.get(name, {}))
    events = [
        {
            "event_id": f"p{i}",
            "transaction_id": f"p{i}",
            "industry": "chatbot",
            "transaction_type": "order_tracking",
            "channel": "web_chat",
            "timestamp": "2026-11-03T10:00:00+00:00",
            "signals": {
                "status": "completed",
                "ai_turns": 1,
                "turns": [f"where is order {i}"],
                "response_text": f"Order {i} arrives on Friday.",
            },
        }
        for i in range(12)
    ]
    assert client.post("/transactions/batch", json=events).status_code == 202
    (month,) = client.get("/ml/metrics", params={"industry": "chatbot"}).json()["prior"]
    assert month["month"] == "2026-11" and month["replies"] == 12
    assert month["assumed"] == pytest.approx(0.045)  # chatbot's expected_wrong_share
    assert month["estimated"] < month["assumed"]
    assert month["low"] <= month["estimated"] <= month["high"]
    # flagged only when the assumption is more than 2 points outside the interval
    assert month["checked"] is True
    assert month["differs"] is (month["assumed"] > month["high"] + 0.02)
    # where the evaluation found EM missing the simulated true share, it never warns
    evaluation["chatbot"] = {"checks": {"em": {"misses": True, "worst_gap": 0.03}}}
    (month,) = client.get("/ml/metrics", params={"industry": "chatbot"}).json()["prior"]
    assert month["checked"] is False and month["differs"] is False
    assert month["estimated"] is not None  # the estimate is still shown


def test_who_decided_counts_the_classifiers_provisional_leanings_apart(client, monkeypatch):
    from roi_api.services import scoring
    from roi_engine import Outcome, Prediction

    class HalfSure:  # odd replies are in the band: a provisional leaning, waiting
        def predict(self, text, ctx):
            if "1" in text or "3" in text:
                return Prediction(Outcome.WRONG, 0.55, "band", decided=False, p_wrong=0.5)
            return Prediction(Outcome.SUCCESS, 0.99, "fine", decided=True, p_wrong=0.01)

    monkeypatch.setattr(scoring, "classifier", lambda: HalfSure())
    events = [
        {
            "event_id": f"w{i}",
            "transaction_id": f"w{i}",
            "industry": "chatbot",
            "transaction_type": "order_tracking",
            "channel": "web_chat",
            "timestamp": "2026-11-03T10:00:00+00:00",
            "signals": {
                "status": "completed",
                "ai_turns": 1,
                "turns": [f"where is order {i}"],
                "response_text": f"Order {i} arrives on Friday.",
            },
        }
        for i in range(6)
    ]
    assert client.post("/transactions/batch", json=events).status_code == 202
    body = client.get("/ml/metrics", params={"industry": "chatbot"}).json()
    assert body["decided_by"]["ml"] == 6
    assert body["waiting"] == {"ml": 2}  # orders 1 and 3 lean wrong, waiting
    assert body["needs_review"] == 2
