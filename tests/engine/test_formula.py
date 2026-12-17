from __future__ import annotations

import pytest

from roi_engine.formula import Formula, FormulaError, MissingSignal, parse_value


def test_arithmetic_and_functions():
    f = Formula("basket * 0.03 + max(fee, 2) - min(a, b) / 2")
    assert f({"basket": 100, "fee": 1, "a": 4, "b": 8}) == pytest.approx(3 + 2 - 2)
    assert f.names == {"basket", "fee", "a", "b"}
    assert Formula("-amount * 0.1")({"amount": 50}) == pytest.approx(-5)
    assert Formula("+3")({}) == 3


def test_numbers_pass_through():
    assert parse_value(-5) == -5.0
    assert isinstance(parse_value("x * 2"), Formula)
    with pytest.raises(FormulaError):
        parse_value(True)


@pytest.mark.parametrize(
    "unsafe",
    [
        "__import__('os').system('ls')",
        "import os",
        "x.__class__",
        "x.real",
        "open('f')",
        "abs(x)",
        "x[0]",
        "lambda: 1",
        "[i for i in x]",
        "x ** 2",
        "x // 2",
        "x % 2",
        "x if y else z",
        "x == 1",
        "x and y",
        "'text'",
        "True",
        "min(x=1)",
        "max(x)",
        "f'{x}'",
        "(x := 1)",
        "x; y",
        "1" * 600,
        "-" * 40 + "x",
    ],
)
def test_formula_rejects_unsafe(unsafe):
    with pytest.raises(FormulaError):
        Formula(unsafe)


def test_missing_and_non_numeric_signals():
    f = Formula("v * 2")
    with pytest.raises(MissingSignal) as exc:
        f({})
    assert exc.value.name == "v"
    with pytest.raises(MissingSignal):
        f({"v": None})
    with pytest.raises(MissingSignal):
        f({"v": "12"})
    with pytest.raises(MissingSignal):
        f({"v": True})
    with pytest.raises(ZeroDivisionError):
        Formula("1 / v")({"v": 0})
    assert "v * 2" in repr(f)
