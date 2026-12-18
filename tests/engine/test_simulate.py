"""The config-driven demo data generator."""

from __future__ import annotations

import random
from collections import Counter
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import pytest

from roi_engine import ConfigError, Outcome, Status, score
from roi_engine.simulate import (
    _Texts,
    completed_periods,
    paraphrase,
    plan_actuals,
    sample,
    simulate,
)
from tests.conftest import config_from_yaml

CFG = """
version: 1
effective_from: 2026-01-01
currency: USD
timezone: Asia/Kolkata
signals:
  merge: {status: last}
  loop_detection: {method: embedding, source: said}
  turn_tokens: said_tokens
  ml_text: reply
lifecycle:
  terminal_when: {field: status, op: eq, value: done}
  close_after_idle: 30m
transaction_types: [ask]
classification:
  rules:
    - {outcome: looped, when: {field: loop_score, op: gte, value: 0.85}}
    - {outcome: no_answer, when: {field: idle_closed, op: eq, value: true}}
    - {outcome: success, when: {field: reply, op: exists}}
cost_drivers:
  - {name: tok, category: infra, type: per_unit, signal: tokens, rate: 1, per: 1000, reconcile_pool: bill}
  - {name: staff, category: labour, type: allocated, pool: desk, owner_team: desk}
cost_pools:
  - {name: bill, category: infra, method: measured}
  - {name: desk, category: labour, method: capacity, driver_signal: minutes_used, capacity_units: 1000, estimate_monthly: 9000}
value_rules:
  - {outcome: success, value: 5}
simulation:
  daily_volume: 40
  channels: {web: 0.7, phone: 0.3}
  terminal_signals: {status: done}
  channel_signals: {phone: {minutes_used: 2}}
  types:
    ask:
      share: 1
      recipes:
        fine:
          weight: 6
          turns: {pool: questions, count: [1, 3], tokens: {normal: [300, 50], round: 0}}
          each_event: {tokens: {uniform: [100, 200], round: 0}}
          signals: {reply: {text: answers}}
          label: success
        loop:
          weight: 3
          turns: {pool: questions, count: [2, 3], repeat: [2, 2]}
          signals: {reply: {text: answers}}
        quiet: {weight: 1, terminal: false}
  texts:
    questions:
      - Where can I find the opening hours of the {place} branch
      - How do I reset the password on my online account
      - Can you send me a copy of last month's statement
      - What documents do I need to open a new savings account
    answers:
      - The {place} branch opens at nine and closes at five on weekdays.
      - I have sent the statement to the email address on your account.
  fills: {place: [north, south, harbour]}
  spikes:
    - {dates: [2026-11-10, 2026-11-10], weights: {quiet: 50}}
"""
END = datetime(2026, 11, 15, 12, tzinfo=UTC)
IST = ZoneInfo("Asia/Kolkata")


@pytest.fixture
def cfg():
    return config_from_yaml(CFG)


def test_generated_traffic_is_scored_into_the_planned_outcomes(cfg):
    g = simulate("test_industry", cfg.config, end=END, days=14, seed=3)
    assert 14 * 40 * 0.7 < g.transactions < 14 * 40 * 1.3
    first = g.events[0]
    assert set(first["signals"]) >= {"said", "said_tokens"}  # field names come from config
    assert any("tokens" in e["signals"] for e in g.events)
    results = score(g.events, cfg, now=END)
    assert len(results) == g.transactions
    counts = Counter(r.outcome for r in results)
    assert counts[Outcome.LOOPED] > 0.2 * g.transactions  # planned loops are detected as loops
    assert counts[Outcome.NO_ANSWER] > 0
    assert counts[Outcome.SUCCESS] > 0.4 * g.transactions
    phone = [e for e in g.events if e["channel"] == "phone"]
    assert phone and all(e["signals"]["minutes_used"] == 2 for e in phone)
    assert all("minutes_used" not in e["signals"] for e in g.events if e["channel"] == "web")
    assert {lab["label"] for lab in g.labelled} == {"success"}
    assert all(lab["template"].startswith("answers#") for lab in g.labelled)


def test_spikes_open_transactions_and_determinism(cfg):
    g = simulate("test_industry", cfg.config, end=END, days=14, seed=3, open_minutes=600)
    again = simulate("test_industry", cfg.config, end=END, days=14, seed=3, open_minutes=600)
    assert g.events == again.events
    results = score(g.events, cfg, now=END)
    by_day = Counter(r.ts.astimezone(IST).date() for r in results if r.outcome is Outcome.NO_ANSWER)
    assert max(by_day, key=by_day.get) in (
        date(2026, 11, 10),
        date(2026, 11, 9),
        date(2026, 11, 11),
    )
    assert any(r.status is Status.OPEN for r in results)
    assert all(datetime.fromisoformat(e["timestamp"]) <= END for e in g.events)


def test_bills_follow_the_simulation(cfg):
    g = simulate("test_industry", cfg.config, end=END, days=40, seed=3)
    results = score(g.events, cfg, now=END)
    periods = completed_periods(date(2026, 10, 6), END.date())
    assert periods == {"2026-10": pytest.approx(26 / 31)}
    bills = {a.pool: a for a in plan_actuals(results, cfg.config, periods=periods, scale=0.5)}
    desk = bills["desk"]
    assert desk.amount == pytest.approx(9000 * 0.5 * 26 / 31, rel=0.03)
    used = sum(
        ln.units or 0
        for r in results
        if r.ts.astimezone(IST).strftime("%Y-%m") == "2026-10"
        for ln in r.cost_lines
        if ln.pool == "desk"
    )
    assert desk.capacity_units == pytest.approx(used / 0.87, rel=0.05)
    measured = sum(
        ln.amount
        for r in results
        if r.ts.astimezone(IST).strftime("%Y-%m") == "2026-10"
        for ln in r.cost_lines
        if ln.pool == "bill"
    )
    assert bills["bill"].amount == pytest.approx(measured * 1.02, rel=0.05)
    assert completed_periods(date(2026, 9, 18), date(2026, 12, 17)) == {
        "2026-09": pytest.approx(13 / 30),
        "2026-10": 1.0,
        "2026-11": 1.0,
    }


def test_distributions_and_text():
    rng = random.Random(1)
    texts = _Texts({"p": ["Hello {who}"]}, {"who": ["there"]}, rng)
    assert sample(4, rng, texts) == (4, None)
    assert 1 <= sample({"uniform": [1, 2]}, rng, texts)[0] <= 2
    assert sample({"normal": [10, 0], "round": 0}, rng, texts)[0] == 10
    assert sample({"normal": [-5, 0]}, rng, texts)[0] == 0  # clamped at min 0
    assert sample({"lognormal": [0, 0], "max": 0.5}, rng, texts)[0] == 0.5
    assert sample({"choice": {"a": 1}}, rng, texts)[0] == "a"
    assert sample({"chance": 1}, rng, texts)[0] is True
    text, template = sample({"text": "p"}, rng, texts)
    assert "there" in text.lower() and template == "p#0"
    with pytest.raises(ValueError, match="unknown distribution"):
        sample({"poisson": 3}, rng, texts)
    noisy = {paraphrase("Where is the north branch", random.Random(i)) for i in range(30)}
    assert len(noisy) > 5


def test_bad_simulation_blocks_fail_loudly():
    with pytest.raises(ConfigError, match="unknown text pool"):
        config_from_yaml(
            CFG.replace("{pool: questions, count: [1, 3]", "{pool: nowhere, count: [1, 3]")
        )
    with pytest.raises(ConfigError, match="dates or days_ago"):
        config_from_yaml(CFG.replace("{dates: [2026-11-10, 2026-11-10], weights", "{weights"))
    plain = config_from_yaml(CFG[: CFG.index("simulation:")])
    with pytest.raises(ValueError, match="no simulation block"):
        simulate("x", plain.config, end=END)


def test_a_new_placeholder_never_repeats_the_value_it_moves_from():
    import random

    from roi_engine.simulate import _Texts

    days = ["Monday", "Tuesday"]
    for seed in range(40):
        t = _Texts(
            {"q": ["move my {day} slot"], "a": ["moved to {new_day}"]},
            {"day": days, "new_day": days},
            random.Random(seed),
        )
        q, a = t.fill("q", 0)[0], t.fill("a", 0)[0]
        assert q.split()[2] not in a  # never "moved to" the same day


def test_a_live_transaction_is_drawn_like_the_rest_and_ends_now(cfg):
    from roi_engine.simulate import live_transaction

    now = datetime(2026, 12, 18, 9, 30, tzinfo=UTC)
    seen = set()
    for i in range(40):
        events = live_transaction(
            "test_industry", cfg.config, now=now, txn_id=f"live-{i}", rng=random.Random(i)
        )
        stamps = [datetime.fromisoformat(e["timestamp"]) for e in events]
        assert stamps[-1] == now and stamps == sorted(stamps)  # ends now, spacing kept
        assert all(e["transaction_id"] == f"live-{i}" for e in events)
        assert all(e["event_id"].startswith(f"live-{i}-") for e in events)
        seen.add(events[-1]["signals"].get("status"))
        seen.add(events[0]["channel"])
    assert "done" in seen  # finished transactions carry the terminal signal
    assert {"web", "phone"} <= seen  # channels drawn by their shares
