"""Insights: fixes worth making, with their savings, and days that broke the pattern.

- Scenarios (from config): a segment of transactions, a trigger picking the ones a fix
  would change, and an assumption ("as if handled AI then a person"). The saving is
  re-scoring under that assumption: each triggered transaction takes the observed
  average net return of the segment's transactions that already match the
  assumption, and the saving is the difference from what they actually returned.
- Anomalies: a rolling z-score against the trailing window, on daily net return, loop
  rate and cost per transaction. Each flagged day is explained by the outcome whose
  share rose the most against its own trailing average.

Pure functions over plain records, so the API can feed them from SQL.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from roi_engine.config.schema import Scenario
from roi_engine.dsl import compile_condition


@dataclass(slots=True, frozen=True)
class Record:
    """One transaction as insights need it: its fields and its economics."""

    ctx: Mapping[str, Any]
    net: float
    cost: float
    outcome: str


@dataclass(slots=True, frozen=True)
class ScenarioResult:
    id: str
    title: str
    segment_count: int
    segment_net: float
    triggered: int
    trigger_share: float
    actual_net: float
    """What the triggered transactions returned."""
    assumed_net_per_transaction: float | None
    """The observed average for transactions that already match the assumption."""
    comparable: int
    """How many transactions that average comes from."""
    saving: float
    """Net return gained if the triggered transactions had the assumed economics."""


def scenario(records: Sequence[Record], s: Scenario) -> ScenarioResult:
    in_segment = compile_condition(s.segment)
    triggers = compile_condition(s.trigger) if s.trigger is not None else None
    segment = [r for r in records if in_segment(r.ctx)]
    triggered = [r for r in segment if triggers is None or triggers(r.ctx)]
    want = s.assume.economics_of
    pool = (
        [r for r in records if compile_condition(s.compare_with)(r.ctx)]
        if s.compare_with is not None
        else segment
    )
    alike = [r for r in pool if all(str(r.ctx.get(k)) == v for k, v in want.items())]
    assumed = sum(r.net for r in alike) / len(alike) if alike else None
    # Transactions that already have the assumed economics gain nothing.
    changed = [r for r in triggered if not all(str(r.ctx.get(k)) == v for k, v in want.items())]
    actual = sum(r.net for r in changed)
    saving = (assumed * len(changed) - actual) if assumed is not None else 0.0
    return ScenarioResult(
        id=s.id,
        title=s.title,
        segment_count=len(segment),
        segment_net=sum(r.net for r in segment),
        triggered=len(changed),
        trigger_share=len(changed) / len(segment) if segment else 0.0,
        actual_net=actual,
        assumed_net_per_transaction=assumed,
        comparable=len(alike),
        saving=max(saving, 0.0),
    )


Direction = Literal["low", "high"]
Z_CAP = 99.0
"""z-scores are capped, so a flat window gives a large finite score, not infinity."""


@dataclass(slots=True, frozen=True)
class Anomaly:
    day: str
    metric: str
    value: float
    baseline: float
    """The trailing window's mean."""
    z: float
    cause: str | None
    """The outcome whose share rose most that day, if any rose."""
    cause_share: float | None
    cause_baseline: float | None


def _mean_std(xs: Sequence[float]) -> tuple[float, float]:
    m = sum(xs) / len(xs)
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1) if len(xs) > 1 else 0.0
    return m, math.sqrt(var)


def rolling_z(
    series: Sequence[tuple[str, float]], window: int
) -> list[tuple[str, float, float, float]]:
    """(day, value, trailing mean, z) for every day with a full trailing window."""
    out = []
    for i in range(window, len(series)):
        past = [v for _, v in series[i - window : i]]
        mean, std = _mean_std(past)
        day, value = series[i]
        if std > 0:
            z = max(-Z_CAP, min(Z_CAP, (value - mean) / std))
        else:  # a perfectly flat window: any change at all breaks it
            z = 0.0 if value == mean else math.copysign(Z_CAP, value - mean)
        out.append((day, value, mean, z))
    return out


def anomalies(
    series: Mapping[str, Sequence[tuple[str, float]]],
    directions: Mapping[str, Direction],
    shares: Mapping[str, Mapping[str, float]],
    *,
    window: int,
    z: float,
    days: set[str] | None = None,
) -> list[Anomaly]:
    """Flag days whose metric sits `z` standard deviations the wrong way from its
    trailing window. `shares` gives each day's share of transactions by outcome."""
    found = []
    ordered_days = sorted(shares)
    for metric, points in series.items():
        sign = -1 if directions[metric] == "low" else 1
        for day, value, mean, score in rolling_z(points, window):
            if days is not None and day not in days:
                continue
            if sign * score < z:
                continue
            cause, now, before = _cause(day, ordered_days, shares, window)
            found.append(Anomaly(day, metric, value, mean, round(score, 2), cause, now, before))
    return sorted(found, key=lambda a: -abs(a.z))


def _cause(
    day: str, ordered: Sequence[str], shares: Mapping[str, Mapping[str, float]], window: int
) -> tuple[str | None, float | None, float | None]:
    if day not in shares:
        return None, None, None
    i = ordered.index(day)
    past = ordered[max(0, i - window) : i]
    if not past:
        return None, None, None
    best: tuple[str | None, float, float, float] = (None, 0.0, 0.0, 0.0)
    for outcome, now in shares[day].items():
        if outcome == "success":
            continue  # a rise in successes never explains a bad day
        before = sum(shares[d].get(outcome, 0.0) for d in past) / len(past)
        if now - before > best[1]:
            best = (outcome, now - before, now, before)
    if best[0] is None:
        return None, None, None
    return best[0], best[2], best[3]
