"""Derived dimensions (`derive:`) and handling modes (`handling_mode:`).

Both are ordered rule lists in config, first match wins, using the same condition
DSL as classification. A value the source system sent always beats a derived one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from roi_engine.dsl import Predicate


def first_match(rules: Sequence[tuple[str, Predicate]], ctx: Mapping[str, Any]) -> str | None:
    for value, predicate in rules:
        if predicate(ctx):
            return value
    return None


def derive_dimensions(
    ctx: dict[str, Any], rules: Mapping[str, Sequence[tuple[str, Predicate]]]
) -> dict[str, Any]:
    """Fill journey, channel or team where the event did not send them. Updates ctx."""
    for dim, dim_rules in rules.items():
        if ctx.get(dim) is None:
            ctx[dim] = first_match(dim_rules, ctx)
    return ctx


def handling_mode(ctx: Mapping[str, Any], rules: Sequence[tuple[str, Predicate]]) -> str | None:
    return first_match(rules, ctx)
