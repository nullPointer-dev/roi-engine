"""Per-transaction money: one definition, used everywhere.

cost_to_serve = infra + labour
net_value     = outcome_value - cost_to_serve     (shown as "net return")
roi           = net_value / cost_to_serve          (shown as a %; None at zero cost)
waste         = for looped transactions, the cost of the turns from loop_start on
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from roi_engine.models import Category, CostLine, Outcome

EPSILON = 1e-12


def split_costs(lines: Iterable[CostLine]) -> tuple[float, float]:
    infra = labour = 0.0
    for line in lines:
        if line.category is Category.INFRA:
            infra += line.amount
        else:
            labour += line.amount
    return infra, labour


def roi(net_value: float, cost_to_serve: float) -> float | None:
    if abs(cost_to_serve) < EPSILON:
        return None
    return net_value / cost_to_serve


def waste(
    outcome: Outcome,
    cost_to_serve: float,
    ctx: Mapping[str, Any],
    turn_tokens_field: str | None,
    loop_start: int | None,
    loop_length: int,
) -> float:
    """Share of the cost spent from the first repeat on.

    With per-turn tokens configured, the share is the tokens of turns from
    loop_start on over all tokens. Without them (step sequences), it is the share
    of steps from loop_start on.
    """
    if outcome is not Outcome.LOOPED or loop_start is None or cost_to_serve <= 0:
        return 0.0
    tokens = ctx.get(turn_tokens_field) if turn_tokens_field else None
    if isinstance(tokens, list) and tokens:
        nums = [
            float(t) if isinstance(t, (int, float)) and not isinstance(t, bool) else 0.0
            for t in tokens
        ]
        total = sum(nums)
        if total > 0:
            return cost_to_serve * sum(nums[loop_start:]) / total
    if loop_length > 0:
        return cost_to_serve * max(0, loop_length - loop_start) / loop_length
    return 0.0
