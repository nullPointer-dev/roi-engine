"""The problem statement's own example, worked through by the engine.

"a successful add-to-cart may cost $1 in infrastructure and labour, a wrong outcome
may cost the company $5, and a repetitive looped question in a chatbot may cost $10
compared with an errored or unanswered response"
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from roi_engine import Outcome, outcome_economics, score
from tests.conftest import FIXTURE


def test_problem_statement_example(golden):
    events = [json.loads(line) for line in (FIXTURE / "events.jsonl").read_text().splitlines()]
    results = {
        r.transaction_id: r for r in score(events, golden, now=datetime(2026, 11, 11, tzinfo=UTC))
    }
    assert golden.config.currency == "USD"

    ok = results["cart_ok"]
    assert ok.transaction_type == "add_to_cart" and ok.outcome is Outcome.SUCCESS
    assert ok.cost_to_serve == pytest.approx(1.00)  # $1 of infra plus labour
    assert ok.infra > 0 and ok.labour > 0

    wrong = results["cart_wrong"]
    assert wrong.outcome is Outcome.WRONG
    assert wrong.outcome_value == pytest.approx(-5.00)  # the $5 penalty...
    assert wrong.net_value == pytest.approx(
        -5.00 - wrong.cost_to_serve
    )  # ...on top of the cost to serve

    loop = results["chat_loop"]
    assert loop.outcome is Outcome.LOOPED
    assert loop.outcome_value == pytest.approx(-10.00)
    assert loop.waste > 0

    assert results["chat_error"].outcome is Outcome.ERRORED
    assert results["chat_unanswered"].outcome is Outcome.NO_ANSWER
    assert (
        results["chat_error"].outcome_value
        == results["chat_unanswered"].outcome_value
        == pytest.approx(-2)
    )

    for baseline in (Outcome.ERRORED, Outcome.NO_ANSWER):
        rows = {r.outcome: r for r in outcome_economics(results.values(), baseline)}
        assert rows[Outcome.LOOPED].value_multiple == pytest.approx(5.0)  # $10 vs $2
