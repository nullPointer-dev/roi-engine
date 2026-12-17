"""The chain evaluation, the hold-out of text-less transactions, and batch preparation.
(The classifier itself: tests/engine/test_ml_model.py.)"""

from __future__ import annotations

import pytest

from roi_engine import score
from roi_engine.ml.metrics import evaluate
from roi_engine.ml.text import held_out
from tests.conftest import T0, config_from_yaml, event


def test_held_out_templates_are_stable_and_about_a_quarter():
    templates = [f"pool#{i}" for i in range(400)]
    first = [held_out(t, "alpha") for t in templates]
    assert first == [held_out(t, "alpha") for t in templates]
    assert 0.18 < sum(first) / len(first) < 0.32
    assert held_out(None) is False


CONFIG = """
version: 1
effective_from: 2026-01-01
currency: USD
transaction_types: [ask]
signals: {merge: {status: last}, ml_text: reply}
lifecycle: {terminal_when: {field: status, op: eq, value: done}}
classification:
  rules:
    - {id: answered, outcome: success, when: {field: reply, op: exists}, verify_with_ml: true}
  ml: {wrong_classifier: sklearn, review_threshold: 0.6}
cost_drivers:
  - {name: calls, category: infra, type: per_unit, signal: calls, rate: 1}
value_rules:
  - {type: ask, outcome: success, value: 10}
  - {type: "*", outcome: wrong, value: -5}
"""


def test_the_pipeline_prepares_the_classifier_once_before_predicting():
    cfg = config_from_yaml(CONFIG, "alpha")
    log: list[tuple[str, object]] = []

    class Recording:
        def prepare(self, items):
            log.append(("prepare", sorted(t for t, _ in items)))

        def predict(self, text, ctx):
            log.append(("predict", text))
            return

    events = [
        {**event("a", calls=1, reply="first reply", status="done"), "industry": "alpha"},
        {**event("b", calls=1, reply="second reply", status="done"), "industry": "alpha"},
        {**event("c", calls=1, status="done"), "industry": "alpha"},  # no text to read
    ]
    score(events, cfg, now=T0, classifier=Recording())
    assert log[0] == ("prepare", ["first reply", "second reply"])
    assert sorted(log[1:]) == [("predict", "first reply"), ("predict", "second reply")]


def test_evaluation_metrics_and_confusion():
    truth = {"a": "success", "b": "success", "c": "wrong", "d": "looped", "e": "wrong"}
    decided = {"a": "success", "b": "wrong", "c": "wrong", "d": "looped", "e": "success"}
    methods = {"a": "rule", "b": "ml", "c": "ml", "d": "rule", "e": "ml"}
    m = evaluate(truth, decided, methods)
    assert m["transactions"] == 5 and m["accuracy"] == pytest.approx(0.6)
    assert m["confusion"]["wrong"]["success"] == 1  # a wrong answer scored as a success
    assert m["per_class"]["wrong"] == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 2}
    assert m["per_class"]["looped"]["f1"] == 1.0
    assert m["macro_f1"] == pytest.approx((0.5 + 0.5 + 1.0) / 3, abs=1e-4)  # classes present
    assert m["decided_by"] == {"ml": 0.6, "rule": 0.4}
