"""The LLM judge: cache by text hash, OpenRouter call shape, the daily cap, batch
preparation, and no key meaning no calls. The HTTP call is faked."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path

import pytest

from roi_api.services import judge as judge_mod
from roi_api.services.judge import OpenRouterJudge, cache_key, policy_for
from roi_engine.compiled import compile_config
from roi_engine.models import Outcome
from tests.conftest import config_from_yaml

YAML = """
version: 1
effective_from: 2026-01-01
currency: INR
fx: {USD: 80}
transaction_types: [ask]
signals: {ml_text: reply}
lifecycle: {terminal_when: {field: done, op: eq, value: true}}
classification:
  rules: [{outcome: success, when: {field: reply, op: exists}, verify_with_ml: true}]
  ml:
    wrong_classifier: sklearn
    judge:
      model: some/model
      price_in: 0.1
      price_out: 0.5
      policies: {orders: "Say where the order is.", "*": "Answer the question."}
cost_drivers: [{name: c, category: infra, type: fixed, amount: 1}]
value_rules: [{type: "*", outcome: success, value: 1}]
"""


@pytest.fixture
def cc():
    return compile_config(config_from_yaml(YAML, "alpha"))


class FakeOpenRouter:
    def __init__(self, label: str = "wrong", fail: bool = False) -> None:
        self.label = label
        self.fail = fail
        self.bodies: list[dict] = []
        self.headers: list[dict] = []

    def __call__(self, req, timeout):
        self.bodies.append(json.loads(req.data))
        self.headers.append(dict(req.header_items()))
        if self.fail:
            raise urllib.error.URLError("down")
        answer = {
            "label": self.label,
            "confidence": 0.9,
            "reason": "It talks about something else.",
        }
        body = {
            "choices": [{"message": {"content": json.dumps(answer)}}],
            "usage": {"prompt_tokens": 400, "completion_tokens": 40},
        }
        return io.BytesIO(json.dumps(body).encode())


def make(tmp_path: Path, key: str | None, cap: float = 1.0) -> OpenRouterJudge:
    return OpenRouterJudge(key, [tmp_path / "committed.jsonl"], tmp_path / "runtime.jsonl", cap)


def test_policy_by_journey_with_a_default(cc):
    jc = cc.cfg.classification.ml.judge
    assert policy_for(jc, "orders") == "Say where the order is."
    assert policy_for(jc, "billing") == "Answer the question."


def test_with_a_key_it_asks_once_at_temperature_0_then_answers_from_the_cache(
    tmp_path, cc, monkeypatch
):
    fake = FakeOpenRouter()
    monkeypatch.setattr(judge_mod.urllib.request, "urlopen", fake)
    j = make(tmp_path, "sk-test")
    ctx = {"journey": "orders"}
    v = j("where is my order", "Our shop opens at ten.", ctx, cc)
    assert v is not None and v.outcome is Outcome.WRONG and v.confidence == 0.9
    assert (v.tokens_in, v.tokens_out, v.model, v.currency) == (400, 40, "some/model", "USD")
    assert v.cost == pytest.approx((400 * 0.1 + 40 * 0.5) / 1e6)
    body = fake.bodies[0]
    assert body["temperature"] == 0 and body["model"] == "some/model"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert "Say where the order is." in body["messages"][1]["content"]
    assert fake.headers[0]["Authorization"] == "Bearer sk-test"
    # the same text again: from the cache, no second call
    assert j("where is my order", "Our shop opens at ten.", ctx, cc) == v
    assert len(fake.bodies) == 1
    # written to the run-time cache, which a new judge with no key can answer from
    assert (tmp_path / "runtime.jsonl").exists()
    again = OpenRouterJudge(None, [tmp_path / "runtime.jsonl"], None, 1.0)
    assert again("where is my order", "Our shop opens at ten.", ctx, cc) == v


def test_without_a_key_only_the_cache_answers(tmp_path, cc, monkeypatch):
    monkeypatch.setattr(judge_mod.urllib.request, "urlopen", FakeOpenRouter())
    policy = "Answer the question."
    key = cache_key("some/model", policy, "hi", "Hello there.")
    row = {
        "key": key,
        "model": "some/model",
        "label": "success",
        "confidence": 0.8,
        "reason": "It greets back.",
        "tokens_in": 100,
        "tokens_out": 10,
    }
    (tmp_path / "committed.jsonl").write_text(json.dumps(row) + "\n")
    j = make(tmp_path, None)
    hit = j("hi", "Hello there.", {"journey": "other"}, cc)
    assert hit is not None and hit.outcome is Outcome.SUCCESS and hit.reason == "It greets back"
    assert j("hi", "Something new.", {"journey": "other"}, cc) is None  # no key: review
    assert j.calls == 0


def test_the_daily_cap_stops_calls(tmp_path, cc, monkeypatch):
    fake = FakeOpenRouter()
    monkeypatch.setattr(judge_mod.urllib.request, "urlopen", fake)
    j = make(tmp_path, "sk-test", cap=0.00005)  # one call costs 0.00006
    assert j("a", "first reply", {}, cc) is not None
    assert j("b", "second reply", {}, cc) is None
    assert len(fake.bodies) == 1


def test_a_failed_call_sends_the_transaction_to_review(tmp_path, cc, monkeypatch):
    monkeypatch.setattr(judge_mod.urllib.request, "urlopen", FakeOpenRouter(fail=True))
    assert make(tmp_path, "sk-test")("a", "reply", {}, cc) is None


def test_prepare_asks_each_distinct_item_once(tmp_path, cc, monkeypatch):
    fake = FakeOpenRouter(label="success")
    monkeypatch.setattr(judge_mod.urllib.request, "urlopen", fake)
    j = make(tmp_path, "sk-test")
    items = [("q", f"reply {i % 5}", {"journey": "orders"}, cc) for i in range(20)]
    j.prepare(items)
    assert len(fake.bodies) == 5 and j.calls == 5
    assert all(j(q, r, ctx, c) is not None for q, r, ctx, c in items)
    assert len(fake.bodies) == 5
