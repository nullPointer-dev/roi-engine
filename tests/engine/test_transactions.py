"""Multi-step merge, derived dimensions, lifecycle and handling modes."""

from __future__ import annotations

from datetime import timedelta

from roi_engine import Outcome, Status, score
from roi_engine.aggregate import outcome_economics, total
from roi_engine.merge import merge_signals, sort_events
from roi_engine.models import ClosedBy, Event, State
from tests.conftest import BASIC, T0, config_from_yaml, event


def test_multi_step_merge_policies():
    events = [
        Event.model_validate(
            event("t", minutes=1, tokens=10, status="working", turns=["b"], tags="x")
        ),
        Event.model_validate(event("t", minutes=0, tokens=5, status="new", turns=["a"])),
        Event.model_validate(event("t", minutes=2, tokens=1, status="done", turns="c", note=None)),
    ]
    merged = merge_signals(sort_events(events), {"status": "last", "tokens": "sum"})
    assert merged["tokens"] == 16
    assert merged["status"] == "done"  # last in time order, not arrival order
    assert merged["turns"] == ["a", "b", "c"]  # lists concat by default
    assert merged["tags"] == "x"
    assert "note" not in merged
    # explicit policies override type defaults; a sum over text keeps the latest value
    merged = merge_signals(
        sort_events(events), {"tokens": "last", "status": "sum", "tags": "concat"}
    )
    assert merged["tokens"] == 1
    assert merged["status"] == "done"
    assert merged["tags"] == ["x"]


def test_multi_step_transaction_scores_once(basic):
    results = score(
        [
            event("t", calls=1),
            event("t", minutes=1, calls=2),
            event("t", minutes=2, calls=1, ok=True, status="done"),
        ],
        basic,
        now=T0,
    )
    assert len(results) == 1
    r = results[0]
    assert r.cost_to_serve == 2.0
    assert r.signals["event_count"] == 3
    assert r.signals["duration_s"] == 120


def test_idempotent_events_are_never_double_counted(basic):
    e = event("t", calls=4, ok=True, status="done")
    from roi_engine import score_report

    report = score_report([e, dict(e), dict(e)], basic, now=T0)
    assert report.duplicates_ignored == 2
    assert report.results[0].cost_to_serve == 2.0


def test_terminal_event_closes(basic):
    r = score([event("t", calls=1, ok=True, status="done")], basic, now=T0)[0]
    assert (r.state, r.closed_by) == (State.CLOSED, ClosedBy.TERMINAL)
    assert r.status is Status.FINAL


def test_idle_timeout_sets_idle_closed_and_no_answer(basic):
    r = score([event("t", calls=1)], basic, now=T0 + timedelta(minutes=30))[0]
    assert (r.state, r.closed_by) == (State.CLOSED, ClosedBy.IDLE)
    assert r.signals["idle_closed"] is True
    assert r.outcome is Outcome.NO_ANSWER
    assert r.rule_id == "unanswered"
    assert r.outcome_value == -1


def test_open_transactions_rescore_on_each_event(basic):
    first = [event("t", calls=1)]
    r1 = score(first, basic, now=T0 + timedelta(minutes=5))[0]
    assert r1.state is State.OPEN
    assert r1.status is Status.OPEN
    assert r1.signals["idle_closed"] is False
    # an open transaction carries its cost so far, but no value or penalty until it closes
    assert r1.cost_to_serve == 0.5
    assert (r1.outcome_value, r1.value_rule_id, r1.waste) == (0.0, None, 0.0)
    assert r1.net_value == -0.5
    t = total([r1])
    assert (t.count, t.open, t.successes, t.penalties) == (1, 1, 0, 0.0)
    assert outcome_economics([r1], Outcome.ERRORED) == []  # no outcome yet
    r2 = score(
        [*first, event("t", minutes=6, calls=1, ok=True, status="done")],
        basic,
        now=T0 + timedelta(minutes=6),
    )[0]
    assert r2.state is State.CLOSED
    assert r2.outcome is Outcome.SUCCESS
    assert r2.cost_to_serve == 1.0


def test_derived_dimensions_and_sent_values_win():
    cfg = config_from_yaml(
        BASIC
        + """
derive:
  journey:
    - {value: buying, when: {field: transaction_type, op: eq, value: buy}}
    - {value: asking, when: {field: transaction_type, op: eq, value: ask}}
  team:
    - {value: humans, when: {field: agent_minutes, op: gt, value: 0}}
channels: [web]
"""
    )
    results = {
        r.transaction_id: r
        for r in score(
            [
                event("a", ttype="buy", channel="web"),
                event("b", ttype="ask", agent_minutes=2, channel="phone"),
                event("c", ttype="buy", journey="sent_journey", team="sent_team"),
                event("d", ttype="mystery"),
            ],
            cfg,
            now=T0,
        )
    }
    assert results["a"].journey == "buying"
    assert results["b"].journey == "asking"
    assert results["b"].primary_team == "humans"
    assert results["c"].journey == "sent_journey"
    assert results["c"].primary_team == "sent_team"
    # unknown types and channels are accepted and flagged, never dropped
    assert results["d"].unknown_type and results["d"].journey is None
    assert results["b"].unknown_channel and not results["a"].unknown_channel


def test_handling_mode_rules():
    """Handling modes come from the ordered config rules, not from code."""
    rules = """
handling_mode:
  - {mode: human_only, when: {field: ai_turns, op: eq, value: 0}}
  - {mode: ai_then_human, when: {field: escalated, op: eq, value: true}}
  - {mode: ai_only, when: {field: ai_turns, op: gt, value: 0}}
"""
    cfg = config_from_yaml(BASIC + rules)
    events = [
        event("h", ai_turns=0, escalated=True),
        event("ah", ai_turns=3, escalated=True),
        event("a", ai_turns=2),
        event("none"),
    ]
    modes = {r.transaction_id: r.handling_mode for r in score(events, cfg, now=T0)}
    assert modes == {"h": "human_only", "ah": "ai_then_human", "a": "ai_only", "none": None}
    # reorder the rules: same data, different modes. The engine has no opinion of its own.
    swapped = rules.replace(
        "  - {mode: human_only, when: {field: ai_turns, op: eq, value: 0}}\n", ""
    )
    swapped += "  - {mode: human_only, when: {field: ai_turns, op: eq, value: 0}}\n"
    modes = {
        r.transaction_id: r.handling_mode
        for r in score(events, config_from_yaml(BASIC + swapped), now=T0)
    }
    assert modes["h"] == "ai_then_human"
