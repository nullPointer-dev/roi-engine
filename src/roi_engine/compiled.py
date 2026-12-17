"""A resolved config with every condition and formula compiled once.

Scoring 100k transactions must not re-parse conditions or formulas per
transaction, so the pipeline works from this object. It is cached by the
config's content hash.
"""

from __future__ import annotations

from dataclasses import dataclass

from roi_engine.config.resolve import ResolvedConfig
from roi_engine.config.schema import (
    AllocatedDriver,
    ClassificationRule,
    CostDriver,
    CostPool,
    IndustryConfig,
    ValueRule,
)
from roi_engine.dsl import Predicate, compile_condition
from roi_engine.formula import Formula, parse_value
from roi_engine.models import Outcome
from roi_engine.phrasing import Phrasebook


@dataclass(slots=True, frozen=True)
class CompiledRule:
    rule: ClassificationRule
    predicate: Predicate
    outcome: Outcome
    custom_label: str | None
    reason: str


@dataclass(slots=True, frozen=True)
class CompiledValueRule:
    rule: ValueRule
    value: float | Formula
    specificity: tuple[int, ...]
    index: int


@dataclass(slots=True, frozen=True)
class CompiledConfig:
    resolved: ResolvedConfig
    terminal: Predicate | None
    idle_seconds: int | None
    derive: dict[str, list[tuple[str, Predicate]]]
    handling: list[tuple[str, Predicate]]
    rules: list[CompiledRule]
    value_rules: list[CompiledValueRule]
    """Sorted: most specific first, then config order."""
    drivers: list[CostDriver]
    pools: dict[str, CostPool]
    pool_driver: dict[str, AllocatedDriver]
    known_types: frozenset[str]
    known_channels: frozenset[str]

    @property
    def cfg(self) -> IndustryConfig:
        return self.resolved.config


def specificity(rule: ValueRule, custom_labels: frozenset[str]) -> tuple[int, ...]:
    """Higher sorts first. Count of narrowing fields, then a fixed precedence:
    custom label > transaction type > journey > channel > modality."""
    flags = (
        int(rule.outcome in custom_labels),
        int(rule.type != "*"),
        int(rule.journey is not None),
        int(rule.channel is not None),
        int(rule.modality is not None),
    )
    return (sum(flags), *flags)


_CACHE: dict[str, CompiledConfig] = {}


def compile_config(rc: ResolvedConfig) -> CompiledConfig:
    cached = _CACHE.get(rc.hash)
    if (
        cached is not None
        and cached.resolved.name == rc.name
        and cached.resolved.version == rc.version
    ):
        return cached
    cfg = rc.config
    custom = frozenset(cfg.outcomes.custom_labels)
    phrases = Phrasebook.of(cfg)
    rules = [
        CompiledRule(
            rule=r,
            predicate=compile_condition(r.when),
            outcome=cfg.outcome_of(r.outcome),
            custom_label=r.outcome if r.outcome in custom else None,
            reason=r.reason or phrases.criterion(r.when),
        )
        for r in cfg.classification.rules
    ]
    values = sorted(
        (
            CompiledValueRule(
                rule=v, value=parse_value(v.value), specificity=specificity(v, custom), index=i
            )
            for i, v in enumerate(cfg.value_rules)
        ),
        key=lambda c: (tuple(-x for x in c.specificity), c.index),
    )
    pool_driver = {d.pool: d for d in cfg.cost_drivers if isinstance(d, AllocatedDriver)}
    compiled = CompiledConfig(
        resolved=rc,
        terminal=compile_condition(cfg.lifecycle.terminal_when)
        if cfg.lifecycle.terminal_when
        else None,
        idle_seconds=cfg.lifecycle.idle_seconds,
        derive={
            dim: [(r.value, compile_condition(r.when)) for r in rs]
            for dim, rs in cfg.derive.items()
        },
        handling=[(r.mode, compile_condition(r.when)) for r in cfg.handling_mode],
        rules=rules,
        value_rules=values,
        drivers=list(cfg.cost_drivers),
        pools={p.name: p for p in cfg.cost_pools},
        pool_driver=pool_driver,
        known_types=frozenset(cfg.transaction_types),
        known_channels=frozenset(cfg.channels),
    )
    if len(_CACHE) > 256:
        _CACHE.clear()
    _CACHE[rc.hash] = compiled
    return compiled
