"""The classification cascade: rules, the calibrated classifier, the LLM judge for
the uncertain band, then a person."""

from __future__ import annotations

import pytest

from roi_engine import Outcome, score
from roi_engine.classify import Prediction
from roi_engine.config import ConfigError
from roi_engine.models import Method, ModelStamp, Status, Verdict
from tests.conftest import T0, config_from_yaml, event

CONFIG = """
version: 1
effective_from: 2026-01-01
currency: INR
fx: {USD: 80}
transaction_types: [ask]
signals: {merge: {status: last}, ml_text: reply}
lifecycle: {terminal_when: {field: status, op: eq, value: done}}
classification:
  rules:
    - {id: answered, outcome: success, when: {field: reply, op: exists}, verify_with_ml: true}
  ml:
    wrong_classifier: sklearn
    features: {request: asked, behaviour: {negative: unhappy}}
    judge: {model: some/model, price_in: 1, price_out: 2, owner_team: ai, policies: {"*": be right}}
cost_drivers:
  - {name: calls, category: infra, type: per_unit, signal: calls, rate: 1}
value_rules:
  - {type: ask, outcome: success, value: 10}
  - {type: "*", outcome: wrong, value: -5}
"""
STAMP = ModelStamp("m1", "abc123")


class Fixed:
    def __init__(self, p: Prediction) -> None:
        self.p = p

    def predict(self, text, ctx):
        return self.p


def lean(outcome: Outcome, decided: bool) -> Prediction:
    return Prediction(outcome, 0.7, "the classifier reads it", decided=decided, model=STAMP)


class FakeJudge:
    def __init__(self, outcome: Outcome | None) -> None:
        self.outcome = outcome
        self.asked: list[tuple[str | None, str]] = []

    def __call__(self, request, reply, ctx, cc):
        self.asked.append((request, reply))
        if self.outcome is None:
            return None
        return Verdict(
            self.outcome, 0.9, "it answers the question", "some/model", 300, 50, 0.0004, "USD"
        )


def run(prediction: Prediction, judge=None):
    cfg = config_from_yaml(CONFIG, "alpha")
    e = event("t", calls=1, asked=["where is it", "hello?"], reply="It ships today", status="done")
    (r,) = score(
        [{**e, "industry": "alpha"}], cfg, now=T0, classifier=Fixed(prediction), judge=judge
    )
    return r


def test_a_decided_score_is_final_and_records_the_model():
    r = run(lean(Outcome.WRONG, decided=True))
    assert (r.outcome, r.method, r.status) == (Outcome.WRONG, Method.ML, Status.FINAL)
    assert (r.model_version, r.model_hash) == ("m1", "abc123")


def test_the_band_without_a_judge_goes_to_review():
    r = run(lean(Outcome.SUCCESS, decided=False), judge=FakeJudge(None))
    assert (r.outcome, r.method, r.status) == (Outcome.SUCCESS, Method.ML, Status.NEEDS_REVIEW)
    # the config has a judge that has not answered yet: it waits for the judge
    assert r.reason.endswith("it is in the uncertain band and the judge has not answered it yet")
    assert not any(ln.driver == "judge" for ln in r.cost_lines)


def test_the_band_under_a_config_without_a_judge_waits_for_a_person():
    cfg = config_from_yaml(
        CONFIG.replace(
            '    judge: {model: some/model, price_in: 1, price_out: 2, owner_team: ai, policies: {"*": be right}}\n',
            "",
        ),
        "alpha",
    )
    assert cfg.config.classification.ml.judge is None
    e = event("t", calls=1, asked=["where is it"], reply="It ships today", status="done")
    (r,) = score(
        [{**e, "industry": "alpha"}],
        cfg,
        now=T0,
        classifier=Fixed(lean(Outcome.SUCCESS, decided=False)),
        judge=FakeJudge(None),
    )
    assert r.status == Status.NEEDS_REVIEW
    assert r.reason.endswith(
        "it is in the uncertain band and this config version has no judge, so it waits for a person"
    )


def test_the_judge_decides_the_band_when_it_agrees_and_its_cost_is_a_line():
    judge = FakeJudge(Outcome.SUCCESS)
    r = run(lean(Outcome.SUCCESS, decided=False), judge=judge)
    assert judge.asked == [("where is it", "It ships today")]  # the request is the first turn
    assert (r.outcome, r.method, r.status) == (Outcome.SUCCESS, Method.JUDGE, Status.FINAL)
    (line,) = [ln for ln in r.cost_lines if ln.driver == "judge"]
    assert line.amount == pytest.approx(0.0004 * 80)  # USD into INR through fx
    assert (line.original_amount, line.original_currency) == (0.0004, "USD")
    assert (line.owner_team, line.units, line.category.value) == ("ai", 350, "infra")
    assert r.infra == pytest.approx(1 + 0.032)  # the judge is part of the cost to serve


def test_a_disagreement_between_judge_and_classifier_goes_to_review():
    r = run(lean(Outcome.SUCCESS, decided=False), judge=FakeJudge(Outcome.WRONG))
    assert (r.outcome, r.method, r.status) == (Outcome.WRONG, Method.JUDGE, Status.NEEDS_REVIEW)
    assert "disagree" in r.reason
    assert any(ln.driver == "judge" for ln in r.cost_lines)  # asking it still cost money


def test_the_judge_is_not_asked_outside_the_band():
    judge = FakeJudge(Outcome.SUCCESS)
    run(lean(Outcome.WRONG, decided=True), judge=judge)
    assert judge.asked == []


def test_a_judge_priced_in_a_currency_without_an_fx_rate_is_rejected():
    with pytest.raises(ConfigError) as err:
        config_from_yaml(CONFIG.replace("fx: {USD: 80}", "fx: {}"), "alpha")
    assert any("USD" in p for p in err.value.problems)
