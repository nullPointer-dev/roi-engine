"""The LLM judge: the cache-only judge the API scores with, and the batch asker that
scripts/judge_day.py uses. The network is always faked."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from roi_api.services.judge import (
    PROMPT_VERSION,
    Answer,
    BatchAsker,
    CachedJudge,
    Item,
    cache_key,
    parse_verdicts,
    policy_for,
    read_cache,
    write_cache,
)
from roi_api.services.llm import LLMError, PaidModelError, Response
from roi_engine.compiled import compile_config
from roi_engine.models import Outcome
from tests.conftest import config_from_yaml

SECRET = "sk-or-v1-never-in-a-log"
FREE = ["vendor/first:free", "vendor/second:free", "openrouter/free"]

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
      models: [vendor/first:free, vendor/second:free, openrouter/free]
      price_in: 0
      price_out: 0
      policies: {orders: "Say where the order is.", "*": "Answer the question."}
cost_drivers: [{name: c, category: infra, type: fixed, amount: 1}]
value_rules: [{type: "*", outcome: success, value: 1}]
"""


@pytest.fixture
def cc():
    return compile_config(config_from_yaml(YAML, "alpha"))


def answer(label: str = "wrong", model: str = "vendor/first:free") -> Answer:
    return Answer(label, 0.9, "It talks about something else", model, 300, 40, 25, 10, "2026-12-18")


class FakeClient:
    """Answers GET /key from a running count, and POSTs from a script of replies: a
    dict is a body to return, an LLMError is raised, "echo" answers every id."""

    def __init__(self, script: list[Any], *, used: int = 0, limit: int = 50) -> None:
        self.script = list(script)
        self.used, self.limit = used, limit
        self.bodies: list[dict[str, Any]] = []

    def get(self, path: str) -> Response:
        assert path == "/key"
        data = {"used": self.used, "limit": self.limit, "remaining": self.limit - self.used}
        return Response(200, {"data": {"free_model_daily_requests": data}})

    def post(self, path: str, body: dict[str, Any]) -> Response:
        assert path == "/chat/completions"
        self.bodies.append(body)
        self.used += 1  # OpenRouter counts every attempt, failed or not
        step = self.script.pop(0) if self.script else "echo"
        if isinstance(step, LLMError):
            raise step
        if step == "echo" or callable(step):
            items = json.loads(body["messages"][1]["content"].split("Items:\n", 1)[1])
            label = "wrong" if step == "echo" else step(items)
            verdicts = [
                {"id": it["id"], "label": label, "confidence": 0.8, "reason": "fine"}
                for it in items
            ]
            step = {
                "model": body["models"][0],
                "choices": [
                    {
                        "message": {"content": json.dumps({"verdicts": verdicts})},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 600,
                    "completion_tokens_details": {"reasoning_tokens": 400},
                },
            }
        return Response(200, step)


def asker(client: FakeClient, **kw: Any) -> tuple[BatchAsker, list[float]]:
    slept: list[float] = []
    now = [0.0]

    def sleep(s: float) -> None:
        slept.append(s)
        now[0] += s

    a = BatchAsker(client, sleep=sleep, clock=lambda: now[0], **kw)
    return a, slept


def items(n: int) -> list[Item]:
    return [
        Item(cache_key("Answer.", f"question {i}", f"reply {i}"), f"q{i}", f"r{i}")
        for i in range(n)
    ]


# ---------------------------------------------------------------------- the cache-only judge


def test_policy_by_journey_with_a_default(cc):
    jc = cc.cfg.classification.ml.judge
    assert policy_for(jc, "orders") == "Say where the order is."
    assert policy_for(jc, "billing") == "Answer the question."


def test_the_cache_key_is_the_text_and_prompt_version_not_the_model():
    k = cache_key("Answer the question.", "hi", "Hello there.")
    assert k == cache_key("Answer the question.", "hi", "Hello there.")
    assert k != cache_key("Answer the question.", "hi", "Hello.")
    assert len(k) == 64 and PROMPT_VERSION


def test_the_judge_answers_only_from_the_cache(tmp_path: Path, cc):
    policy = "Say where the order is."
    key = cache_key(policy, "where is my order", "Our shop opens at ten.")
    write_cache(tmp_path / "committed.jsonl", {key: answer(model="vendor/second:free")})
    j = CachedJudge([tmp_path / "committed.jsonl", tmp_path / "missing.jsonl"])
    v = j("where is my order", "Our shop opens at ten.", {"journey": "orders"}, cc)
    assert v is not None and v.outcome is Outcome.WRONG and v.confidence == 0.9
    assert (v.model, v.tokens_in, v.tokens_out, v.cost) == ("vendor/second:free", 300, 40, 0.0)
    assert v.reason == "It talks about something else"
    # an answer from a model the config no longer lists counts as not judged
    write_cache(tmp_path / "old.jsonl", {key: answer(model="openrouter/free-picked:free")})
    stale = CachedJudge([tmp_path / "old.jsonl"])
    assert stale("where is my order", "Our shop opens at ten.", {"journey": "orders"}, cc) is None
    # anything not cached goes to review: no call is ever made from here
    assert j("where is my order", "Something new.", {"journey": "orders"}, cc) is None
    assert not hasattr(j, "prepare")


def test_the_committed_cache_is_sorted_and_one_row_per_key(tmp_path: Path):
    path = tmp_path / "c.jsonl"
    write_cache(path, {"b": answer(), "a": answer("success"), "c": answer()})
    keys = [json.loads(line)["key"] for line in path.read_text().splitlines()]
    assert keys == ["a", "b", "c"]
    assert read_cache(path)["a"].label == "success"


# ---------------------------------------------------------------------- asking in batches


def test_a_batch_is_one_request_with_the_fallbacks_schema_and_low_reasoning():
    client = FakeClient(["echo"])
    a, _ = asker(client)
    got = a.ask(FREE, "Answer the question.", items(10), seed=3)
    assert len(got) == 10 and a.sent == 1
    body = client.bodies[0]
    assert body["models"] == FREE and "model" not in body  # fallbacks, in order
    assert body["temperature"] == 0 and body["provider"] == {"require_parameters": True}
    assert body["reasoning"] == {"effort": "low"} and body["max_tokens"] >= 4096
    assert body["response_format"]["json_schema"]["strict"] is True
    sent = json.loads(body["messages"][1]["content"].split("Items:\n", 1)[1])
    assert sorted(it["id"] for it in sent) == sorted(f"i{n}" for n in range(1, 11))
    assert "Policy: Answer the question." in body["messages"][1]["content"]
    first = next(iter(got.values()))
    assert (first.model, first.batch, first.tokens_in, first.reasoning_tokens) == (
        "vendor/first:free",
        10,
        100,
        40,
    )  # each item carries its share of the batch's tokens


def test_items_are_shuffled_with_a_fixed_seed():
    one, two = FakeClient(["echo"]), FakeClient(["echo"])
    asker(one)[0].ask(FREE, "p", items(10), seed=1)
    asker(two)[0].ask(FREE, "p", items(10), seed=1)
    assert one.bodies[0]["messages"] == two.bodies[0]["messages"]
    listed = json.loads(one.bodies[0]["messages"][1]["content"].split("Items:\n", 1)[1])
    assert [it["request"] for it in listed] != [f"q{i}" for i in range(10)]


def test_the_answering_model_is_recorded_when_a_fallback_answers():
    fallback = {
        "model": "vendor/second:free",
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "verdicts": [
                                {"id": "i1", "label": "success", "confidence": 0.7, "reason": "ok"}
                            ]
                        }
                    )
                },
                "finish_reason": "stop",
            }
        ],
    }
    a, _ = asker(FakeClient([fallback]))
    got = a.ask(FREE, "p", items(1))
    assert next(iter(got.values())).model == "vendor/second:free"


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        {
            "verdicts": [{"id": "i1", "label": "wrong", "confidence": 0.9, "reason": "x"}]
        },  # i2 missing
        {
            "verdicts": [
                {"id": "i1", "label": "maybe", "confidence": 0.9, "reason": "x"},
                {"id": "i2", "label": "wrong", "confidence": 0.9, "reason": "x"},
            ]
        },
        {
            "verdicts": [
                {"id": "i1", "label": "wrong", "confidence": 0.9, "reason": "x"},
                {"id": "i1", "label": "wrong", "confidence": 0.9, "reason": "x"},
            ]
        },
        {
            "verdicts": [
                {"id": "i1", "label": "wrong", "confidence": 0.9, "reason": "x"},
                {"id": "i9", "label": "wrong", "confidence": 0.9, "reason": "x"},
            ]
        },
    ],
)
def test_a_malformed_batch_is_rejected(content):
    text = content if isinstance(content, str) else json.dumps(content)
    body = {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
    assert parse_verdicts(body, {"i1", "i2"}) is None


def test_a_cut_off_answer_is_malformed_and_reasons_are_kept_short():
    ok = {
        "verdicts": [
            {"id": "i1", "label": "wrong", "confidence": 1.4, "reason": " ".join(["word"] * 30)}
        ]
    }
    cut = {"choices": [{"message": {"content": json.dumps(ok)}, "finish_reason": "length"}]}
    assert parse_verdicts(cut, {"i1"}) is None
    fenced = {
        "choices": [
            {
                "message": {"content": "```json\n" + json.dumps(ok) + "\n```"},
                "finish_reason": "stop",
            }
        ]
    }
    v = parse_verdicts(fenced, {"i1"})
    assert v is not None and v["i1"]["confidence"] == 1.0 and len(v["i1"]["reason"].split()) == 15


def test_a_malformed_batch_is_retried_once_and_the_retry_counts():
    bad = {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}
    client = FakeClient([bad, "echo"])
    a, _ = asker(client)
    assert len(a.ask(FREE, "p", items(3))) == 3
    assert a.sent == 2 and client.used == 2
    twice = FakeClient([bad, bad])
    b, _ = asker(twice)
    assert b.ask(FREE, "p", items(3)) == {} and b.sent == 2 and not b.stopped


def test_requests_are_paced_twenty_seconds_apart_by_default():
    a, slept = asker(FakeClient([]))
    for _ in range(3):
        a.ask(FREE, "p", items(2))
    assert a.sent == 3 and slept == [20.0, 20.0]


def test_the_budget_stops_at_the_daily_cap_and_keeps_a_reserve():
    capped = FakeClient([], used=43)
    a, _ = asker(capped, daily_requests=45)
    assert a.ask(FREE, "p", items(2)) and a.ask(FREE, "p", items(2))
    assert a.ask(FREE, "p", items(2)) == {} and a.stopped and "cap 45" in a.stopped
    assert capped.used == 45
    low = FakeClient([], used=46, limit=50)  # 4 left: one more, then the reserve of 3
    b, _ = asker(low, daily_requests=1000)
    assert b.ask(FREE, "p", items(2)) and b.ask(FREE, "p", items(2)) == {}
    assert "reserve 3" in (b.stopped or "") and low.used == 47


def test_a_per_minute_429_waits_for_retry_after_then_retries():
    client = FakeClient([LLMError(429, "Rate limit exceeded", {"Retry-After": "7"}), "echo"])
    a, slept = asker(client)
    assert len(a.ask(FREE, "p", items(2))) == 2
    assert 7.0 in slept and a.sent == 2 and not a.stopped


def test_a_daily_limit_429_ends_the_run():
    class Exhausted(FakeClient):
        def post(self, path: str, body: dict[str, Any]) -> Response:
            self.used = self.limit  # that request used the last of the day
            raise LLMError(429, "Rate limit exceeded")

    a, _ = asker(Exhausted([], used=10))
    assert a.ask(FREE, "p", items(2)) == {} and "daily" in (a.stopped or "")
    assert a.ask(FREE, "p", items(2)) == {} and a.sent == 1  # nothing more is sent


def test_a_402_ends_the_run():
    a, _ = asker(FakeClient([LLMError(402, "Insufficient credits")]))
    assert a.ask(FREE, "p", items(2)) == {} and "402" in (a.stopped or "")


def test_a_paid_model_is_refused_before_anything_is_sent():
    client = FakeClient([])
    a, _ = asker(client)
    with pytest.raises(PaidModelError):
        a.ask(["vendor/paid-model", *FREE], "p", items(2))
    assert client.bodies == [] and client.used == 0


def test_failures_are_logged_without_the_key(caplog: pytest.LogCaptureFixture):
    client = FakeClient([LLMError(500, "upstream error"), LLMError(500, "upstream error")])
    client.api_key = SECRET  # type: ignore[attr-defined]
    a, _ = asker(client)
    with caplog.at_level(logging.WARNING, logger="roi_api"):
        assert a.ask(FREE, "p", items(2)) == {}
    assert "upstream error" in caplog.text and SECRET not in caplog.text
    assert SECRET not in repr(a)


def test_the_budget_counts_this_runs_requests_when_the_providers_count_lags():
    class Lagging(FakeClient):
        def get(self, path: str) -> Response:  # the count never moves
            data = {"used": 40, "limit": 50, "remaining": 10}
            return Response(200, {"data": {"free_model_daily_requests": data}})

    a, _ = asker(Lagging([]), daily_requests=45)
    while a.ask(FREE, "p", items(2)):
        pass
    assert a.sent == 5 and "cap 45" in (a.stopped or "")  # 40 at the start, plus 5 sent
    assert a.attempts[0].startswith("200 from vendor/first:free")
