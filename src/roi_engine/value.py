"""Value rules: what an outcome is worth (positive) or costs the business (penalty).

Rules match on transaction type x outcome, optionally narrowed by channel, journey
or modality. The most specific matching rule wins:
1. more narrowing fields wins (custom label, type, journey, channel, modality);
2. on a tie, precedence custom label > type > journey > channel > modality;
3. still tied: the rule listed first in the config.
The order is fixed when the config compiles, so pricing is deterministic.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from roi_engine.compiled import CompiledConfig, CompiledValueRule
from roi_engine.formula import MissingSignal
from roi_engine.models import Outcome


@dataclass(slots=True, frozen=True)
class Priced:
    value: float
    rule_id: str | None
    missing: tuple[str, ...] = ()


def _matches(
    cv: CompiledValueRule, ctx: Mapping[str, Any], outcome: Outcome, label: str | None
) -> bool:
    r = cv.rule
    if r.outcome != outcome.value and r.outcome != label:
        return False
    if r.type != "*" and r.type != ctx.get("transaction_type"):
        return False
    if r.channel is not None and r.channel != ctx.get("channel"):
        return False
    if r.journey is not None and r.journey != ctx.get("journey"):
        return False
    return not (r.modality is not None and r.modality != ctx.get("modality"))


def match_value_rule(
    ctx: Mapping[str, Any], outcome: Outcome, custom_label: str | None, cc: CompiledConfig
) -> CompiledValueRule | None:
    for cv in cc.value_rules:
        if _matches(cv, ctx, outcome, custom_label):
            return cv
    return None


def price(
    ctx: Mapping[str, Any], outcome: Outcome, custom_label: str | None, cc: CompiledConfig
) -> Priced:
    cv = match_value_rule(ctx, outcome, custom_label, cc)
    if cv is None:
        return Priced(value=0.0, rule_id=None)
    if isinstance(cv.value, float):
        return Priced(value=cv.value, rule_id=cv.rule.id)
    try:
        return Priced(value=cv.value(ctx), rule_id=cv.rule.id)
    except MissingSignal as exc:
        return Priced(value=0.0, rule_id=cv.rule.id, missing=(exc.name,))
    except ZeroDivisionError:
        return Priced(value=0.0, rule_id=cv.rule.id, missing=("division by zero",))
