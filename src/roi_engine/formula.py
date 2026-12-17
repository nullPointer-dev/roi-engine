"""Safe arithmetic formulas for value rules, e.g. `order_total * 0.03`.

The text is parsed with `ast` and checked against a whitelist: numbers, names,
+ - * /, unary minus, and calls to min() or max(). Anything else (attribute
access, subscripts, other calls, comprehensions, lambdas, power...) is rejected
when the config loads, not when a transaction is scored. The checked tree is
compiled into closures, so evaluation never touches eval() or exec().
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable, Mapping
from typing import Any

MAX_LENGTH = 500
MAX_DEPTH = 32

Evaluator = Callable[[Mapping[str, Any]], float]


class FormulaError(ValueError):
    """The formula text is not allowed."""


class MissingSignal(LookupError):  # noqa: N818  (it reads better at call sites)
    """A formula referred to a signal the transaction does not have."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.name = name


_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_FUNCS: dict[str, Callable[..., float]] = {"min": min, "max": max}


class Formula:
    """A parsed, validated formula. Build once, evaluate many times."""

    __slots__ = ("_fn", "names", "text")

    def __init__(self, text: str) -> None:
        if len(text) > MAX_LENGTH:
            raise FormulaError(f"formula is longer than {MAX_LENGTH} characters")
        try:
            tree = ast.parse(text.strip(), mode="eval")
        except SyntaxError as exc:
            raise FormulaError(f"cannot parse formula {text!r}: {exc.msg}") from None
        self.text = text
        self.names: frozenset[str] = frozenset()
        names: set[str] = set()
        self._fn = _compile(tree.body, names, depth=0)
        self.names = frozenset(names)

    def __call__(self, ctx: Mapping[str, Any]) -> float:
        """Evaluate over a context. Raises MissingSignal or ZeroDivisionError."""
        return self._fn(ctx)

    def __repr__(self) -> str:
        return f"Formula({self.text!r})"


def _number(v: Any, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise MissingSignal(name)
    return float(v)


def _compile(node: ast.AST, names: set[str], depth: int) -> Evaluator:
    if depth > MAX_DEPTH:
        raise FormulaError("formula is nested too deeply")
    d = depth + 1

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise FormulaError(f"only numbers are allowed, not {node.value!r}")
        const = float(node.value)
        return lambda _ctx: const

    if isinstance(node, ast.Name):
        name = node.id
        names.add(name)

        def _lookup(ctx: Mapping[str, Any]) -> float:
            if name not in ctx or ctx[name] is None:
                raise MissingSignal(name)
            return _number(ctx[name], name)

        return _lookup

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _compile(node.operand, names, d)
        if isinstance(node.op, ast.USub):
            return lambda ctx: -inner(ctx)
        return inner

    if isinstance(node, ast.BinOp):
        fn = _BINOPS.get(type(node.op))
        if fn is None:
            raise FormulaError(f"operator {type(node.op).__name__} is not allowed; use + - * /")
        left = _compile(node.left, names, d)
        right = _compile(node.right, names, d)
        return lambda ctx: fn(left(ctx), right(ctx))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
            raise FormulaError("only min() and max() may be called")
        if node.keywords or not node.args:
            raise FormulaError(f"{node.func.id}() takes one or more plain arguments")
        func = _FUNCS[node.func.id]
        args = [_compile(a, names, d) for a in node.args]
        if len(args) == 1:
            raise FormulaError(f"{node.func.id}() needs at least two arguments")
        return lambda ctx: float(func(a(ctx) for a in args))

    raise FormulaError(f"{type(node).__name__} is not allowed in a formula")


def parse_value(value: float | int | str) -> float | Formula:
    """A value rule's `value`: a plain number, or a formula string."""
    if isinstance(value, bool):
        raise FormulaError("a value must be a number or a formula, not true/false")
    if isinstance(value, (int, float)):
        return float(value)
    return Formula(value)
