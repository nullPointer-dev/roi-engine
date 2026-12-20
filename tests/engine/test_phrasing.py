"""Conditions in plain language, from the config's own labels."""

from __future__ import annotations

import pytest

from roi_engine.dsl import Condition, explain
from roi_engine.phrasing import Phrasebook
from tests.conftest import config_from_yaml

YAML = """
version: 1
effective_from: 2026-01-01
currency: USD
labels: {hives: Hive care, apiary_east: East apiary, drone: Drone channel}
signal_labels:
  queen_seen: {noun: queen sightings, verb: spot the queen}
  smoke_minutes: {noun: smoke time, unit: min}
  stung: {noun: stung, verb: get stung}
  honey_kg: honey collected
transaction_types: [inspect]
lifecycle: {terminal_when: {field: done, op: eq, value: true}}
classification:
  rules: [{outcome: success, when: {field: done, op: eq, value: true}}]
cost_drivers: [{name: c, category: infra, type: fixed, amount: 1}]
value_rules: [{type: "*", outcome: success, value: 1}]
"""


@pytest.fixture(scope="module")
def pb() -> Phrasebook:
    return Phrasebook.of(config_from_yaml(YAML, "bees").config)


def c(**kw) -> Condition:
    return Condition.model_validate(kw)


def test_the_example_reads_as_a_sentence(pb):
    """A fix reads "...transactions in the Hive care journey repeat a step twice or
    more", not "journey = hives meet step_repeats >= 2"."""
    assert pb.modifier(c(field="journey", op="eq", value="hives")) == "in the Hive care journey"
    assert pb.predicate(c(field="step_repeats", op="gte", value=2)) == "repeat a step twice or more"


@pytest.mark.parametrize(
    ("cond", "text"),
    [
        # engine-derived signals carry the engine's own labels
        (
            {"field": "loop_score", "op": "gte", "value": 0.85},
            "have similarity between turns of at least 0.85",
        ),
        ({"field": "step_repeats", "op": "gt", "value": 2}, "repeat a step 3 times or more"),
        ({"field": "step_repeats", "op": "gte", "value": 1}, "repeat a step"),
        ({"field": "step_repeats", "op": "eq", "value": 0}, "never repeat a step"),
        ({"field": "step_repeats", "op": "lt", "value": 3}, "repeat a step at most twice"),
        ({"field": "idle_closed", "op": "eq", "value": True}, "close after going quiet"),
        ({"field": "idle_closed", "op": "eq", "value": False}, "do not close after going quiet"),
        # the config's signal labels: verbs, nouns, units, the string shorthand
        ({"field": "queen_seen", "op": "gte", "value": 2}, "spot the queen twice or more"),
        ({"field": "stung", "op": "eq", "value": True}, "get stung"),
        ({"field": "stung", "op": "neq", "value": True}, "do not get stung"),
        (
            {"field": "smoke_minutes", "op": "gt", "value": 4.5},
            "have smoke time of more than 4.5 min",
        ),
        (
            {"field": "honey_kg", "op": "lte", "value": 1200},
            "have honey collected of at most 1,200",
        ),
        ({"field": "honey_kg", "op": "exists"}, "have honey collected"),
        ({"field": "honey_kg", "op": "exists", "value": False}, "have no honey collected"),
        # an unlabelled signal reads by its name
        ({"field": "lid_open", "op": "eq", "value": True}, "have lid open"),
        ({"field": "inspected", "op": "eq", "value": True}, "are inspected"),
        ({"field": "grade", "op": "in", "value": ["a", "b"]}, "have grade a or b"),
        # dimensions, with value labels
        ({"field": "channel", "op": "eq", "value": "drone"}, "come in on Drone channel"),
        ({"field": "team", "op": "neq", "value": "apiary_east"}, "are not handled by East apiary"),
        (
            {"field": "transaction_type", "op": "in", "value": ["inspect", "hives"]},
            "are inspect or Hive care requests",
        ),
        # combinations
        (
            {
                "all": [
                    {"field": "journey", "op": "eq", "value": "hives"},
                    {"field": "stung", "op": "eq", "value": True},
                ]
            },
            "are in the Hive care journey and get stung",
        ),
        (
            {
                "any": [
                    {"field": "loop_score", "op": "gte", "value": 0.9},
                    {"field": "queen_seen", "op": "eq", "value": 0},
                ]
            },
            "have similarity between turns of at least 0.9 or never spot the queen",
        ),
        ({"not": {"field": "stung", "op": "eq", "value": True}}, "do not satisfy this: get stung"),
    ],
)
def test_predicates(pb, cond, text):
    assert pb.predicate(c(**cond)) == text


def test_modifier_and_criterion(pb):
    both = c(
        all=[
            {"field": "transaction_type", "op": "eq", "value": "inspect"},
            {"field": "channel", "op": "eq", "value": "drone"},
        ]
    )
    assert pb.modifier(both) == "that are inspect requests and come in on Drone channel"
    assert (
        pb.modifier(c(field="channel", op="eq", value="drone")) == "that come in on Drone channel"
    )
    assert pb.criterion(c(field="loop_score", op="gte", value=0.85)) == (
        "similarity between turns of at least 0.85"
    )
    assert pb.criterion(
        c(
            all=[
                {"field": "inspected", "op": "eq", "value": True},
                {"field": "lid_open", "op": "eq", "value": False},
            ]
        )
    ) == ("inspected and no lid open")


def test_evidence_gives_the_value_the_transaction_had(pb):
    cond = c(
        all=[
            {"field": "loop_score", "op": "gte", "value": 0.85},
            {"field": "smoke_minutes", "op": "gt", "value": 4},
            {"field": "stung", "op": "eq", "value": True},
            {"field": "honey_kg", "op": "exists"},
        ]
    )
    ctx = {"loop_score": 0.912, "smoke_minutes": 6.25, "stung": True, "honey_kg": 3}
    assert [pb.evidence(e) for e in explain(cond, ctx)] == [
        "similarity between turns: 0.91 (at least 0.85 needed)",
        "smoke time: 6.25 min (more than 4 min needed)",
        "stung yes",
        "honey collected present",
    ]


def test_evidence_shows_the_value_to_the_thresholds_decimals(pb):
    cond = c(field="loop_score", op="gte", value=0.85)
    (e,) = explain(cond, {"loop_score": 1})
    assert pb.evidence(e) == "similarity between turns: 1.00 (at least 0.85 needed)"
