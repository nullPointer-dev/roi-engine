"""The condition DSL used by classification, lifecycle, derive and handling-mode rules.

A condition is nested `all` / `any` / `not` around `{field, op, value}` leaves.
Conditions are compiled once into closures, so there is no eval() and no
per-transaction parsing. Unknown or missing fields never raise: a comparison on a
missing field is simply false (except `exists`, whose job is to ask that question).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Op = Literal["eq", "neq", "gt", "gte", "lt", "lte", "in", "exists"]
Predicate = Callable[[Mapping[str, Any]], bool]

_SYMBOL = {"eq": "=", "neq": "!=", "gt": ">", "gte": ">=", "lt": "<", "lte": "<=", "in": "in"}


class Condition(BaseModel):
    """One node of a condition tree. Exactly one form may be used per node."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    all_: list[Condition] | None = Field(default=None, alias="all")
    any_: list[Condition] | None = Field(default=None, alias="any")
    not_: Condition | None = Field(default=None, alias="not")
    field: str | None = None
    op: Op | None = None
    value: Any = None

    @model_validator(mode="after")
    def _one_form(self) -> Condition:
        forms = [
            self.all_ is not None,
            self.any_ is not None,
            self.not_ is not None,
            self.field is not None or self.op is not None,
        ]
        if sum(forms) != 1:
            raise ValueError(
                "a condition needs exactly one of: all, any, not, or {field, op, value}"
            )
        if forms[3]:
            if not self.field or self.op is None:
                raise ValueError("a leaf condition needs both `field` and `op`")
            if self.op == "in" and not isinstance(self.value, list):
                raise ValueError(f"`in` on {self.field!r} needs a list value")
            if self.op == "exists" and self.value is not None and not isinstance(self.value, bool):
                raise ValueError(f"`exists` on {self.field!r} takes true, false or nothing")
            if self.op in ("gt", "gte", "lt", "lte") and (
                self.value is None or isinstance(self.value, (bool, list, dict))
            ):
                raise ValueError(f"`{self.op}` on {self.field!r} needs a number or a string")
        if self.all_ is not None and not self.all_:
            raise ValueError("`all` needs at least one condition")
        if self.any_ is not None and not self.any_:
            raise ValueError("`any` needs at least one condition")
        return self

    def fields(self) -> set[str]:
        """Every field name this condition reads."""
        if self.all_ is not None or self.any_ is not None:
            children = self.all_ if self.all_ is not None else self.any_
            assert children is not None
            out: set[str] = set()
            for c in children:
                out |= c.fields()
            return out
        if self.not_ is not None:
            return self.not_.fields()
        assert self.field is not None
        return {self.field}


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _present(v: object) -> bool:
    return v is not None and v != "" and v != [] and v != {}


def _ordered(op: str, left: object, right: object) -> bool:
    if _is_number(left) and _is_number(right):
        a, b = float(left), float(right)  # type: ignore[arg-type]
    elif isinstance(left, str) and isinstance(right, str):
        a2, b2 = left, right
        return {"gt": a2 > b2, "gte": a2 >= b2, "lt": a2 < b2, "lte": a2 <= b2}[op]
    else:
        return False
    return {"gt": a > b, "gte": a >= b, "lt": a < b, "lte": a <= b}[op]


def _leaf(field: str, op: str, value: Any) -> Predicate:
    if op == "exists":
        want = True if value is None else bool(value)
        return lambda ctx: _present(ctx.get(field)) == want
    if op == "eq":
        return lambda ctx: ctx.get(field) == value
    if op == "neq":
        return lambda ctx: ctx.get(field) != value
    if op == "in":
        allowed = list(value)

        def _in(ctx: Mapping[str, Any]) -> bool:
            v = ctx.get(field)
            if isinstance(v, list):
                return any(x in allowed for x in v)
            return v in allowed

        return _in
    return lambda ctx: _ordered(op, ctx.get(field), value)


def compile_condition(cond: Condition) -> Predicate:
    """Turn a condition tree into a fast predicate over a flat context mapping."""
    if cond.all_ is not None:
        parts = [compile_condition(c) for c in cond.all_]
        return lambda ctx: all(p(ctx) for p in parts)
    if cond.any_ is not None:
        parts = [compile_condition(c) for c in cond.any_]
        return lambda ctx: any(p(ctx) for p in parts)
    if cond.not_ is not None:
        inner = compile_condition(cond.not_)
        return lambda ctx: not inner(ctx)
    assert cond.field is not None
    assert cond.op is not None
    return _leaf(cond.field, cond.op, cond.value)


def evaluate(cond: Condition, ctx: Mapping[str, Any]) -> bool:
    """Convenience for one-off checks. Hot paths should compile once."""
    return compile_condition(cond)(ctx)


def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, list):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)


def describe(cond: Condition) -> str:
    """A one-line, human-readable form of a condition, used as a result's reason."""
    if cond.all_ is not None:
        return " and ".join(_wrap(c) for c in cond.all_)
    if cond.any_ is not None:
        return " or ".join(_wrap(c) for c in cond.any_)
    if cond.not_ is not None:
        return f"not ({describe(cond.not_)})"
    if cond.op == "exists":
        return (
            f"{cond.field} is present" if cond.value in (None, True) else f"{cond.field} is missing"
        )
    assert cond.op is not None
    return f"{cond.field} {_SYMBOL[cond.op]} {_fmt(cond.value)}"


@dataclass(slots=True, frozen=True)
class Evidence:
    """One leaf of a condition with the value the transaction actually had."""

    field: str
    op: str
    value: Any
    actual: Any
    held: bool

    def text(self) -> str:
        """`loop_score 0.91 >= 0.85`: the value it had, against the rule's."""
        if self.op == "exists":
            return f"{self.field} is present" if self.held else f"{self.field} is missing"
        return f"{self.field} {_fmt(self.actual)} {_SYMBOL[self.op]} {_fmt(self.value)}"


def explain(cond: Condition, ctx: Mapping[str, Any]) -> list[Evidence]:
    """The leaves that made a condition true for this context, with the actual values:
    every leaf of an `all`, the leaves that held of an `any`, and `not` as its inner
    leaves (which held false)."""
    if cond.all_ is not None:
        return [e for c in cond.all_ for e in explain(c, ctx)]
    if cond.any_ is not None:
        held = [e for c in cond.any_ if evaluate(c, ctx) for e in explain(c, ctx)]
        return held or [e for c in cond.any_ for e in explain(c, ctx)]
    if cond.not_ is not None:
        return explain(cond.not_, ctx)
    assert cond.field is not None
    assert cond.op is not None
    return [Evidence(cond.field, cond.op, cond.value, ctx.get(cond.field), evaluate(cond, ctx))]


def _wrap(c: Condition) -> str:
    text = describe(c)
    return f"({text})" if c.all_ is not None or c.any_ is not None else text
