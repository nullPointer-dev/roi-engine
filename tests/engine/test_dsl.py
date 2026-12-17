from __future__ import annotations

import pytest
from pydantic import ValidationError

from roi_engine.dsl import Condition, compile_condition, describe, evaluate


def cond(d: dict) -> Condition:
    return Condition.model_validate(d)


@pytest.mark.parametrize(
    ("op", "value", "field_value", "expected"),
    [
        ("eq", 3, 3, True),
        ("eq", "a", "b", False),
        ("neq", "a", "b", True),
        ("gt", 5, 6, True),
        ("gt", 5, 5, False),
        ("gte", 5, 5, True),
        ("lt", 5, 4, True),
        ("lte", 5, 6, False),
        ("in", ["a", "b"], "b", True),
        ("in", ["a", "b"], "c", False),
        ("in", ["a", "b"], ["x", "a"], True),
        ("gt", "2026-01-01", "2026-02-01", True),
    ],
)
def test_leaf_ops(op, value, field_value, expected):
    assert evaluate(cond({"field": "x", "op": op, "value": value}), {"x": field_value}) is expected


def test_missing_field_is_false_not_an_error():
    c = cond({"field": "nope", "op": "gt", "value": 1})
    assert evaluate(c, {}) is False
    assert evaluate(cond({"field": "x", "op": "gt", "value": 1}), {"x": "text"}) is False
    assert evaluate(cond({"field": "x", "op": "gt", "value": 1}), {"x": True}) is False


def test_exists():
    present = cond({"field": "t", "op": "exists"})
    absent = cond({"field": "t", "op": "exists", "value": False})
    assert evaluate(present, {"t": "hello"})
    assert not evaluate(present, {"t": ""})
    assert not evaluate(present, {"t": None})
    assert not evaluate(present, {})
    assert evaluate(absent, {})


def test_nesting_all_any_not():
    c = cond(
        {
            "all": [
                {
                    "any": [
                        {"field": "a", "op": "eq", "value": 1},
                        {"field": "b", "op": "eq", "value": 1},
                    ]
                },
                {"not": {"field": "c", "op": "eq", "value": True}},
            ]
        }
    )
    f = compile_condition(c)
    assert f({"a": 1, "c": False})
    assert f({"b": 1})
    assert not f({"a": 1, "c": True})
    assert not f({"a": 0, "b": 0})
    assert c.fields() == {"a", "b", "c"}


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"field": "x"},
        {"op": "eq", "value": 1},
        {"field": "x", "op": "in", "value": 1},
        {"field": "x", "op": "gt", "value": [1]},
        {"field": "x", "op": "gt"},
        {"field": "x", "op": "exists", "value": "yes"},
        {"field": "x", "op": "like", "value": 1},
        {"all": []},
        {"any": []},
        {"all": [{"field": "x", "op": "eq", "value": 1}], "field": "y", "op": "eq", "value": 1},
        {"field": "x", "op": "eq", "value": 1, "extra": 2},
    ],
)
def test_bad_conditions_are_rejected(bad):
    with pytest.raises(ValidationError):
        cond(bad)


def test_describe_is_readable():
    c = cond(
        {
            "any": [
                {"field": "status", "op": "gte", "value": 500},
                {
                    "all": [
                        {"field": "t", "op": "eq", "value": True},
                        {"field": "r", "op": "in", "value": [1, 2]},
                    ]
                },
                {"not": {"field": "x", "op": "exists"}},
                {"field": "y", "op": "exists", "value": False},
            ]
        }
    )
    assert describe(c) == (
        "status >= 500 or (t = true and r in [1, 2]) or not (x is present) or y is missing"
    )
