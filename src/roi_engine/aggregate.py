"""Aggregation: the reference implementation of every rollup the API serves.

Aggregate ROI is a ratio of sums: sum(net) / sum(cost). That equals the
cost-weighted mean of per-transaction ROI. The plain mean of per-transaction
ratios is wrong: a transaction that cost 1 cent with ROI +5000% would outweigh
thousands of expensive ones, and zero-cost transactions have no ROI at all.

Teams: cost groups by each cost line's owner team. Value is split the same way
(`cost_share`): each team gets the share of a transaction's value that matches its
share of the cost, so team totals add up exactly to the overall total and a team's
ROI is the cost-weighted ROI of the work it touches. With `primary`, the whole
value goes to the transaction's primary team. Counts always use the primary team.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from roi_engine.models import Outcome, Result, State, Status
from roi_engine.roi import roi as roi_of

Period = Literal["day", "week", "month"]
GROUPABLE = (
    "journey",
    "channel",
    "transaction_type",
    "outcome",
    "custom_label",
    "modality",
    "handling_mode",
    "industry",
    "primary_team",
    "status",
    "method",
    "period",
)


@dataclass(slots=True)
class Totals:
    count: int = 0
    infra: float = 0.0
    labour: float = 0.0
    value: float = 0.0
    """Signed: values positive, penalties negative."""
    penalties: float = 0.0
    """The negative part of `value`: what failed transactions cost the business (<= 0)."""
    waste: float = 0.0
    successes: int = 0
    open: int = 0
    """Still open: they carry their cost so far but no outcome, value or penalty yet."""

    @property
    def cost(self) -> float:
        return self.infra + self.labour

    @property
    def gains(self) -> float:
        """The positive part of `value`: the value created."""
        return self.value - self.penalties

    @property
    def net(self) -> float:
        return self.value - self.cost

    @property
    def roi(self) -> float | None:
        return roi_of(self.net, self.cost)

    @property
    def cost_per_success(self) -> float | None:
        """All attempts' cost over the successes they produced."""
        return self.cost / self.successes if self.successes else None

    @property
    def net_per_transaction(self) -> float | None:
        return self.net / self.count if self.count else None

    def add(self, r: Result) -> None:
        self.count += 1
        self.infra += r.infra
        self.labour += r.labour
        self.value += r.outcome_value
        self.penalties += min(r.outcome_value, 0.0)
        self.waste += r.waste
        if r.state is State.OPEN:
            self.open += 1
        else:
            self.successes += r.outcome is Outcome.SUCCESS


def total(results: Iterable[Result]) -> Totals:
    t = Totals()
    for r in results:
        t.add(r)
    return t


OPEN = "open"
"""What an open transaction groups under by outcome: it has none yet."""


def bucket(ts: datetime, period: Period, tz: str) -> str:
    """The period a timestamp falls in, in the config's timezone.

    day: 2026-11-03; week: the Monday it starts on, 2026-11-02; month: 2026-11.
    """
    local = ts.astimezone(ZoneInfo(tz))
    if period == "day":
        return local.strftime("%Y-%m-%d")
    if period == "week":
        return (local - timedelta(days=local.weekday())).strftime("%Y-%m-%d")
    return local.strftime("%Y-%m")


def key_fn(by: str, period: Period, tz: str) -> Callable[[Result], str | None]:
    """How a result is keyed for one dimension (`period` in the config's timezone)."""
    if by == "period":
        return lambda r: bucket(r.ts, period, tz)
    if by not in GROUPABLE:
        raise ValueError(f"cannot group by {by!r}; teams use team_totals()")

    def key(r: Result) -> str | None:
        if by == "outcome" and r.state is State.OPEN:
            return OPEN  # no outcome yet
        v = getattr(r, by)
        return None if v is None else str(v)

    return key


def group(
    results: Iterable[Result], by: Sequence[str], *, period: Period = "day", tz: str = "UTC"
) -> dict[tuple[str | None, ...], Totals]:
    """Totals per combination of up to two dimensions."""
    if len(by) > 2:
        raise ValueError("group by at most two dimensions")
    keys = [key_fn(b, period, tz) for b in by]
    out: dict[tuple[str | None, ...], Totals] = defaultdict(Totals)
    for r in results:
        out[tuple(k(r) for k in keys)].add(r)
    return dict(out)


FLOW = ("channel", "journey", "outcome")
"""The flow from the channel a customer used, through the journey, to how it ended."""


def flows(
    results: Iterable[Result],
) -> tuple[dict[tuple[str | None, ...], Totals], dict[tuple[str | None, ...], int]]:
    """Totals per channel, journey and outcome (open transactions under "open"), and how
    many of each are still provisional: decided but waiting for the judge or a person
    (status needs_review). Every outcome counts, provisional or not, as on every page."""
    keys = [key_fn(b, "day", "UTC") for b in FLOW]
    out: dict[tuple[str | None, ...], Totals] = defaultdict(Totals)
    waiting: dict[tuple[str | None, ...], int] = defaultdict(int)
    for r in results:
        k = tuple(f(r) for f in keys)
        out[k].add(r)
        waiting[k] += r.status is Status.NEEDS_REVIEW
    return dict(out), dict(waiting)


@dataclass(slots=True)
class TeamTotals:
    count: int = 0
    """Transactions whose primary team this is."""
    infra: float = 0.0
    labour: float = 0.0
    value: float = 0.0
    penalties: float = 0.0

    @property
    def cost(self) -> float:
        return self.infra + self.labour

    @property
    def net(self) -> float:
        return self.value - self.cost

    @property
    def roi(self) -> float | None:
        return roi_of(self.net, self.cost)


def team_totals(
    results: Iterable[Result], split: Literal["cost_share", "primary"] = "cost_share"
) -> dict[str | None, TeamTotals]:
    out: dict[str | None, TeamTotals] = defaultdict(TeamTotals)
    for r in results:
        out[r.primary_team].count += 1
        cost_by_team: dict[str | None, float] = defaultdict(float)
        for line in r.cost_lines:
            t = out[line.owner_team]
            if line.category.value == "infra":
                t.infra += line.amount
            else:
                t.labour += line.amount
            cost_by_team[line.owner_team] += line.amount
        cost = sum(cost_by_team.values())
        penalty = min(r.outcome_value, 0.0)
        if split == "primary" or cost <= 0:
            out[r.primary_team].value += r.outcome_value
            out[r.primary_team].penalties += penalty
        else:
            for team, c in cost_by_team.items():
                out[team].value += r.outcome_value * (c / cost)
                out[team].penalties += penalty * (c / cost)
    return dict(out)


@dataclass(slots=True, frozen=True)
class OutcomeRow:
    outcome: Outcome
    count: int
    share: float
    avg_cost: float
    avg_value: float
    avg_net: float
    net_multiple: float | None
    """avg net / the baseline's avg net: how many times worse (or better) per transaction."""
    value_multiple: float | None
    """avg value or penalty / the baseline's: e.g. a loop's penalty is 5x an error's."""


def _ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def outcome_economics(results: Iterable[Result], baseline: Outcome) -> list[OutcomeRow]:
    """Per outcome: average cost, value or penalty, net, and multiples of a baseline outcome.
    Open transactions have no outcome yet and are left out."""
    groups: dict[Outcome, Totals] = defaultdict(Totals)
    for r in results:
        if r.state is not State.OPEN:
            groups[r.outcome].add(r)
    return outcome_rows(groups, baseline)


def outcome_rows(
    groups: Mapping[Outcome, Totals], baseline: Outcome, total: int | None = None
) -> list[OutcomeRow]:
    """Outcome economics from totals already grouped by outcome (the API's SQL path).
    Shares are of `total` when given (e.g. including open transactions)."""
    n = total or sum(t.count for t in groups.values())
    base = groups.get(baseline)
    base_net = base.net / base.count if base and base.count else 0.0
    base_value = base.value / base.count if base and base.count else 0.0
    rows = []
    for outcome in Outcome:
        t = groups.get(outcome)
        if t is None or not t.count:
            continue
        avg_net, avg_value = t.net / t.count, t.value / t.count
        rows.append(
            OutcomeRow(
                outcome=outcome,
                count=t.count,
                share=t.count / n,
                avg_cost=t.cost / t.count,
                avg_value=avg_value,
                avg_net=avg_net,
                net_multiple=_ratio(avg_net, base_net),
                value_multiple=_ratio(avg_value, base_value),
            )
        )
    return rows


def handling_modes(results: Iterable[Result]) -> dict[str | None, Totals]:
    """Totals per handling mode, for comparing cost per success across modes."""
    return {k[0]: v for k, v in group(results, ["handling_mode"]).items()}


@dataclass(slots=True, frozen=True)
class Delta:
    current: float | None
    previous: float | None

    @property
    def change(self) -> float | None:
        if self.current is None or self.previous is None:
            return None
        return self.current - self.previous


def deltas(current: Totals, previous: Totals) -> dict[str, Delta]:
    """Period-over-period change for every headline metric."""
    metrics: dict[str, Callable[[Totals], float | None]] = {
        "count": lambda t: float(t.count),
        "cost": lambda t: t.cost,
        "value": lambda t: t.value,
        "net": lambda t: t.net,
        "roi": lambda t: t.roi,
        "cost_per_success": lambda t: t.cost_per_success,
        "waste": lambda t: t.waste,
    }
    return {name: Delta(fn(current), fn(previous)) for name, fn in metrics.items()}
