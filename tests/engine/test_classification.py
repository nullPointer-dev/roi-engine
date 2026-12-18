from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from roi_engine import Method, Outcome, Prediction, Status, score
from tests.conftest import BASIC, T0, config_from_yaml, event

CFG = """
version: 1
effective_from: 2026-01-01
currency: USD
signals: {ml_text: reply}
lifecycle: {terminal_when: {field: done, op: eq, value: true}}
transaction_types: [ask]
outcomes:
  custom_labels: {half_done: success, misfiled: wrong}
classification:
  rules:
    - {id: first, outcome: errored, when: {field: code, op: gte, value: 500}}
    - {id: second, outcome: success, when: {field: code, op: gte, value: 200}}
    - {id: partial, outcome: half_done, when: {field: partial, op: eq, value: true}}
    - {id: filed_wrong, outcome: misfiled, when: {field: misfiled, op: eq, value: true}}
    - {id: answered, outcome: success, when: {field: reply, op: exists}, verify_with_ml: true}
  ml: {wrong_classifier: sklearn, review_threshold: 0.6}
  fallback: {outcome: no_answer}
value_rules:
  - {outcome: success, value: 1}
  - {outcome: half_done, value: 0.5}
"""


class Fixed:
    def __init__(self, outcome: Outcome, confidence: float) -> None:
        self.p = Prediction(outcome=outcome, confidence=confidence, reason="classifier says so")
        self.calls: list[str] = []

    def predict(self, text: str, ctx: Mapping[str, Any]) -> Prediction | None:
        self.calls.append(text)
        return self.p


def one(events, classifier=None):
    return score(events, config_from_yaml(CFG), now=T0, classifier=classifier)[0]


def test_classification_rules():
    # rules run in order: the first match wins even when a later rule also matches
    r = one([event("t", code=503, done=True)])
    assert (r.outcome, r.rule_id, r.method) == (Outcome.ERRORED, "first", Method.RULE)
    assert r.reason == "code of at least 500"  # in words, from the config's labels
    assert r.status is Status.FINAL
    r = one([event("t", code=200, done=True)])
    assert (r.outcome, r.rule_id) == (Outcome.SUCCESS, "second")


def test_custom_labels_map_onto_canonical_outcomes():
    r = one([event("t", partial=True, done=True)])
    assert (r.outcome, r.custom_label) == (Outcome.SUCCESS, "half_done")
    assert r.outcome_value == 0.5  # the custom label's own value rule is more specific
    r = one([event("t", misfiled=True, done=True)])
    assert (r.outcome, r.custom_label) == (Outcome.WRONG, "misfiled")


def test_verify_with_ml_hands_over_to_the_classifier():
    clf = Fixed(Outcome.WRONG, 0.9)
    r = one([event("t", reply="Your plan is cancelled", done=True)], clf)
    assert clf.calls == ["Your plan is cancelled"]
    assert (r.outcome, r.method, r.rule_id, r.status) == (
        Outcome.WRONG,
        Method.ML,
        "answered",
        Status.FINAL,
    )
    assert r.confidence == 0.9


def test_low_confidence_goes_to_review_with_the_best_guess():
    r = one([event("t", reply="hmm", done=True)], Fixed(Outcome.WRONG, 0.4))
    assert (r.outcome, r.method, r.status) == (Outcome.WRONG, Method.ML, Status.NEEDS_REVIEW)
    assert "below 0.6" in r.reason


def test_until_the_classifier_exists_a_verified_rule_stands_as_provisional():
    r = one([event("t", reply="Your plan is cancelled", done=True)])  # the stub abstains
    assert (r.outcome, r.method, r.rule_id) == (Outcome.SUCCESS, Method.RULE, "answered")
    assert r.status is Status.PROVISIONAL
    assert "waiting for the classifier" in r.reason


def test_fallback_when_no_rule_matches_and_there_is_no_text():
    r = one([event("t", done=True)])
    assert (r.outcome, r.method, r.status) == (
        Outcome.NO_ANSWER,
        Method.FALLBACK,
        Status.NEEDS_REVIEW,
    )
    assert r.rule_id is None and r.confidence == 0.0
    assert "no text" in r.reason


@pytest.mark.parametrize("text", ["some reply", "   "])
def test_unmatched_text_takes_the_fallback_until_the_classifier_exists(text):
    cfg = CFG.replace(
        "    - {id: answered, outcome: success, when: {field: reply, op: exists}, verify_with_ml: true}\n",
        "",
    )
    r = score([event("t", reply=text, done=True)], config_from_yaml(cfg), now=T0)[0]
    assert (r.outcome, r.method, r.status) == (
        Outcome.NO_ANSWER,
        Method.FALLBACK,
        Status.NEEDS_REVIEW,
    )
    # once a classifier can decide, unmatched text goes to it instead
    r = score(
        [event("t", reply="real text", done=True)],
        config_from_yaml(cfg),
        now=T0,
        classifier=Fixed(Outcome.SUCCESS, 0.8),
    )[0]
    assert (r.outcome, r.method, r.rule_id) == (Outcome.SUCCESS, Method.ML, None)


def test_one_function_gives_the_request_the_reply_answers():
    from roi_engine.classify import exchange_of, request_of
    from roi_engine.compiled import compile_config

    rc = config_from_yaml(
        BASIC.replace(
            "  merge: {status: last}", "  merge: {status: last}\n  ml_text: reply"
        ).replace("classification:\n", "classification:\n  ml: {features: {request: turns}}\n", 1),
        "alpha",
    )
    signals = {"turns": ["book with doctor a tomorrow", "or a video call"], "reply": "Booked."}
    ex = exchange_of(signals, rc.config)
    assert (ex.request, ex.reply, ex.context) == (
        "book with doctor a tomorrow",
        "Booked.",
        ["or a video call"],
    )
    assert ex.request == request_of(signals, compile_config(rc))  # what the classifier reads
