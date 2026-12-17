from __future__ import annotations

import pytest

from roi_engine import Outcome, score
from roi_engine.loops import difflib_similarity, sequence_loops, text_loops
from tests.conftest import BASIC, T0, config_from_yaml, event


def test_sequence_loop_counts_repeated_steps():
    s = sequence_loops(["intake", "review", "intake", "review", "approve"])
    assert s.step_repeats == 2
    assert s.loop_score == pytest.approx(2 / 5)
    assert s.loop_start == 2
    clean = sequence_loops(["a", "b", "c"])
    assert (clean.step_repeats, clean.loop_score, clean.loop_start) == (0, 0.0, None)
    assert sequence_loops([]).loop_score == 0.0
    assert sequence_loops([{"q": 1}, {"q": 1}]).step_repeats == 1


def test_text_loop_finds_repeated_questions():
    s = text_loops(
        ["Where is my parcel?", "hello there", "where is my parcel", "WHERE is my parcel!!"], 0.85
    )
    assert s.loop_score == 1.0
    assert s.step_repeats == 2
    assert s.loop_start == 2
    calm = text_loops(["Where is my parcel?", "Can I change the address?", "Thanks, bye"], 0.85)
    assert calm.loop_score < 0.85 and calm.step_repeats == 0 and calm.loop_start is None
    assert text_loops(["only one"], 0.85).loop_score == 0.0
    assert text_loops(["a", "", None, "a"], 0.85).loop_start == 3  # index in the original turns
    assert difflib_similarity("abc", "abd") == pytest.approx(2 / 3)


def test_text_loop_accepts_a_pluggable_similarity():
    s = text_loops(["x", "y"], 0.5, similarity=lambda a, b: 0.9)
    assert s.loop_score == 0.9 and s.loop_start == 1


LOOPS = BASIC.replace(
    "    - {id: ok,",
    "    - {id: loop, outcome: looped, when: {field: loop_score, op: gte, value: 0.3}}\n    - {id: ok,",
).replace(
    "  - {outcome: no_answer, value: -1}",
    "  - {outcome: no_answer, value: -1}\n  - {outcome: looped, value: -9}",
)


def test_sequence_method_in_the_pipeline():
    cfg = config_from_yaml(
        LOOPS.replace(
            "merge: {status: last}",
            "merge: {status: last}\n  loop_detection: {method: sequence, source: queue}",
        )
    )
    events = [
        event("t", minutes=0, queue="intake", calls=1),
        event("t", minutes=1, queue="review", calls=1),
        event("t", minutes=2, queue=["intake", "review"], calls=1),
        event("t", minutes=3, calls=1, status="done"),
    ]
    r = score(events, cfg, now=T0)[0]
    assert r.signals["step_repeats"] == 2
    assert r.signals["loop_start"] == 2
    assert r.outcome is Outcome.LOOPED
    assert r.outcome_value == -9
    # waste without per-turn tokens: share of steps from the first repeat on
    assert r.waste == pytest.approx(r.cost_to_serve * 2 / 4)


def test_embedding_method_falls_back_to_difflib_and_prices_waste():
    cfg = config_from_yaml(
        LOOPS.replace(
            "merge: {status: last}",
            "merge: {status: last}\n  loop_detection: {method: embedding, source: turns}\n  turn_tokens: turn_tokens",
        )
    )
    events = [
        event("t", minutes=0, turns=["cancel my plan"], turn_tokens=[100], calls=1),
        event("t", minutes=1, turns=["how do I cancel my plan"], turn_tokens=[100], calls=1),
        event("t", minutes=2, turns=["cancel my plan"], turn_tokens=[200], calls=2, status="done"),
    ]
    r = score(events, cfg, now=T0)[0]
    assert r.outcome is Outcome.LOOPED
    assert r.signals["loop_start"] == 2
    assert r.waste == pytest.approx(r.cost_to_serve * 200 / 400)
