from __future__ import annotations

import pytest

from roi_engine import Outcome, score
from roi_engine.roi import roi, waste
from tests.conftest import T0, config_from_yaml, event

CFG = """
version: 1
effective_from: 2026-01-01
currency: USD
lifecycle: {{terminal_when: {{field: done, op: eq, value: true}}}}
transaction_types: [buy, ask]
outcomes: {{custom_labels: {{partly: success}}}}
classification:
  rules:
    - {{outcome: partly, when: {{field: partly, op: eq, value: true}}}}
    - {{outcome: looped, when: {{field: looped, op: eq, value: true}}}}
    - {{outcome: success, when: {{field: done, op: eq, value: true}}}}
cost_drivers:
  - {{name: fee, category: infra, type: fixed, amount: 2}}
value_rules:
{rules}
"""

RULES = """
  - {id: any_loop, type: "*", outcome: looped, value: -10}
  - {id: voice_loop, type: "*", outcome: looped, channel: voice, value: -15}
  - {id: buy_loop, type: buy, outcome: looped, value: -11}
  - {id: buy_voice_loop, type: buy, outcome: looped, channel: voice, value: -20}
  - {id: journey_loop, type: "*", outcome: looped, journey: checkout, value: -12}
  - {id: any_loop_again, type: "*", outcome: looped, value: -99}
  - {id: buy_ok, type: buy, outcome: success, value: "basket * 0.1"}
  - {id: partly, outcome: partly, value: 1}
"""


def price(**kw):
    ttype = kw.pop("ttype", "ask")
    return score(
        [event("t", ttype=ttype, done=True, **kw)],
        config_from_yaml(CFG.format(rules=RULES)),
        now=T0,
    )[0]


@pytest.mark.parametrize(
    ("kw", "rule"),
    [
        ({"looped": True}, "any_loop"),  # tie with any_loop_again: listed first wins
        ({"looped": True, "channel": "voice"}, "voice_loop"),
        ({"looped": True, "ttype": "buy"}, "buy_loop"),
        (
            {"looped": True, "ttype": "buy", "channel": "voice"},
            "buy_voice_loop",
        ),  # two fields beat one
        (
            {"looped": True, "ttype": "buy", "journey": "checkout"},
            "buy_loop",
        ),  # type outranks journey
        (
            {"looped": True, "journey": "checkout", "channel": "voice"},
            "journey_loop",
        ),  # journey outranks channel
        (
            {"partly": True, "ttype": "buy", "basket": 50},
            "partly",
        ),  # a custom label outranks a type
    ],
)
def test_value_rule_specificity(kw, rule):
    assert price(**kw).value_rule_id == rule


def test_formula_values_and_missing_signals():
    r = price(ttype="buy", basket=250)
    assert r.outcome_value == pytest.approx(25)
    missing = price(ttype="buy")
    assert missing.outcome_value == 0 and missing.missing_signals == ["basket"]
    none = price()  # success on "ask" has no value rule: worth 0, flagged by the missing id
    assert none.value_rule_id is None and none.outcome_value == 0


def test_division_by_zero_is_caught():
    cfg = config_from_yaml(CFG.format(rules='  - {id: r, outcome: success, value: "1 / basket"}'))
    r = score([event("t", done=True, basket=0)], cfg, now=T0)[0]
    assert r.outcome_value == 0 and r.missing_signals == ["division by zero"]


def test_roi_maths():
    r = price(looped=True)
    assert r.cost_to_serve == 2
    assert r.outcome_value == -10
    assert r.net_value == -12  # net = value - cost
    assert r.roi == pytest.approx(-6.0)  # roi = net / cost
    assert roi(5, 0) is None  # null at zero cost
    assert roi(-3, 1e-15) is None
    assert roi(3, 2) == 1.5


def test_waste_only_for_loops():
    ctx = {"tok": [10, 30, 60]}
    assert waste(Outcome.LOOPED, 10, ctx, "tok", 1, 3) == pytest.approx(9)
    assert waste(Outcome.SUCCESS, 10, ctx, "tok", 1, 3) == 0
    assert waste(Outcome.LOOPED, 10, ctx, "tok", None, 3) == 0
    assert waste(Outcome.LOOPED, 10, {}, "tok", 1, 4) == pytest.approx(7.5)
    assert waste(Outcome.LOOPED, 10, {"tok": [0, 0]}, "tok", 1, 0) == 0
    assert waste(Outcome.LOOPED, 0, ctx, "tok", 1, 3) == 0
