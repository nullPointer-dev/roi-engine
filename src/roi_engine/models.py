"""Core data types shared by every part of the engine.

Inputs (Event) are Pydantic models so that bad payloads fail with readable errors.
Everything the engine produces is a plain slotted dataclass: cheap to build in the
hot path and trivial to serialise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Outcome(StrEnum):
    """The five canonical outcomes: the one fixed contract in code."""

    SUCCESS = "success"
    WRONG = "wrong"
    LOOPED = "looped"
    ERRORED = "errored"
    NO_ANSWER = "no_answer"


class Method(StrEnum):
    RULE = "rule"
    ML = "ml"
    JUDGE = "judge"
    HUMAN = "human"
    FALLBACK = "fallback"


class Status(StrEnum):
    OPEN = "open"
    PROVISIONAL = "provisional"
    FINAL = "final"
    NEEDS_REVIEW = "needs_review"


class Category(StrEnum):
    INFRA = "infra"
    LABOUR = "labour"


class Provenance(StrEnum):
    MEASURED = "measured"
    ESTIMATED = "estimated"
    ALLOCATED = "allocated"


class State(StrEnum):
    OPEN = "open"
    CLOSED = "closed"


class ClosedBy(StrEnum):
    TERMINAL = "terminal"
    IDLE = "idle"


DIMENSIONS: tuple[str, ...] = (
    "tenant",
    "industry",
    "modality",
    "transaction_type",
    "journey",
    "channel",
    "team",
)
"""Dimension fields carried on every event. `time` is the event timestamp."""

DERIVED_SIGNALS: tuple[str, ...] = (
    "duration_s",
    "event_count",
    "idle_closed",
    "step_repeats",
    "loop_score",
    "loop_start",
)
"""Signals the engine computes for every industry. Reserved: they override sent values."""


def as_utc(ts: datetime) -> datetime:
    """Naive timestamps are taken as UTC; aware ones are converted to UTC."""
    if ts.tzinfo is None:
        return ts.replace(tzinfo=UTC)
    return ts.astimezone(UTC)


class Event(BaseModel):
    """One step of work. `event_id` is the idempotency key."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: str = Field(min_length=1)
    transaction_id: str = Field(min_length=1)
    tenant: str = "default"
    industry: str = Field(min_length=1)
    modality: str | None = None
    transaction_type: str = Field(min_length=1)
    journey: str | None = None
    channel: str | None = None
    team: str | None = None
    timestamp: datetime
    signals: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp")
    @classmethod
    def _utc(cls, v: datetime) -> datetime:
        return as_utc(v)


@dataclass(slots=True)
class Transaction:
    """The merged view of all events sharing a transaction_id."""

    transaction_id: str
    tenant: str
    industry: str
    modality: str | None
    transaction_type: str
    journey: str | None
    channel: str | None
    team: str | None
    first_ts: datetime
    last_ts: datetime
    event_count: int
    signals: dict[str, Any]
    """Merged signals plus the derived signals."""
    state: State
    closed_by: ClosedBy | None
    handling_mode: str | None = None
    unknown_type: bool = False
    unknown_channel: bool = False

    def context(self) -> dict[str, Any]:
        """The flat mapping that rules, formulas and drivers read fields from.

        Dimensions override a signal of the same name, so a rule on
        `transaction_type` always means the dimension.
        """
        ctx = dict(self.signals)
        ctx.update(
            tenant=self.tenant,
            industry=self.industry,
            modality=self.modality,
            transaction_type=self.transaction_type,
            journey=self.journey,
            channel=self.channel,
            team=self.team,
            handling_mode=self.handling_mode,
        )
        return ctx


@dataclass(slots=True, frozen=True)
class CostLine:
    driver: str
    category: Category
    provenance: Provenance
    owner_team: str | None
    amount: float
    """In the reporting currency."""
    units: float | None = None
    rate: float | None = None
    pool: str | None = None
    original_amount: float | None = None
    original_currency: str | None = None


@dataclass(slots=True, frozen=True)
class Verdict:
    """The LLM judge's answer on one reply, with what asking it cost."""

    outcome: Outcome
    confidence: float
    reason: str
    model: str
    tokens_in: int
    tokens_out: int
    cost: float
    """In the judge's own currency (`judge.currency`)."""
    currency: str
    at: str | None = None
    """When the judge was asked: an ISO time, or only the date for older batch answers."""
    latency_s: float | None = None
    """How long the request took, in seconds, when it was timed."""
    live: bool = False
    """Asked by the API as the transaction arrived (or on request), not in a batch run."""
    prompt_version: str | None = None


@dataclass(slots=True, frozen=True)
class ModelStamp:
    """Which trained model scored a result, as the config version and hash do for config."""

    version: str
    hash: str


@dataclass(slots=True, frozen=True)
class Guard:
    """The classifier's guard blocked an automatic call: behaviour pulled the score
    across a threshold the text alone does not cross, so it leans the way the text does
    and passes the reply on (behaviour never decides alone)."""

    crossed: str
    """The line the score crossed: "success" (below it) or "wrong" (at or above it)."""
    line: float
    """That threshold."""
    text_p: float
    """The text-only twin's probability of wrong at the balanced prior."""
    text_prime: float | None
    """The twin's p' in traffic, when it is calibrated."""
    leans: str
    """Which way the text alone leans: success or wrong."""
    text_side: float
    """How sure the text alone is of that leaning."""


@dataclass(slots=True)
class Classification:
    outcome: Outcome
    custom_label: str | None
    method: Method
    confidence: float
    needs_review: bool
    provisional: bool
    rule_id: str | None
    reason: str
    verdict: Verdict | None = None
    """When the judge was asked: its answer and its cost, which becomes a cost line."""
    model: ModelStamp | None = None
    p_wrong: float | None = None
    """The classifier's chance the reply is wrong in traffic (p'), when it read one."""
    guard: Guard | None = None
    """When the guard blocked the classifier's automatic call."""


@dataclass(slots=True)
class Result:
    """One scored transaction. The API persists these with history."""

    transaction_id: str
    tenant: str
    industry: str
    modality: str | None
    transaction_type: str
    journey: str | None
    channel: str | None
    handling_mode: str | None
    ts: datetime
    """The transaction's time: its first event. Periods and version selection use it."""
    state: State
    closed_by: ClosedBy | None
    outcome: Outcome
    custom_label: str | None
    method: Method
    confidence: float
    status: Status
    rule_id: str | None
    reason: str
    value_rule_id: str | None
    infra: float
    labour: float
    cost_to_serve: float
    outcome_value: float
    net_value: float
    roi: float | None
    waste: float
    primary_team: str | None
    config_name: str
    config_version: int
    config_hash: str
    cost_lines: list[CostLine] = field(default_factory=list)
    model_version: str | None = None
    model_hash: str | None = None
    p_wrong: float | None = None
    """The classifier's p' when it read the reply: what monitoring the prior reads."""
    verdict: Verdict | None = None
    """The judge's answer, when the judge was asked: with its provenance."""
    guard: Guard | None = None
    """When the guard blocked the classifier's automatic call (the receipt says why)."""
    signals: dict[str, Any] = field(default_factory=dict)
    missing_signals: list[str] = field(default_factory=list)
    unknown_type: bool = False
    unknown_channel: bool = False
    last_ts: datetime | None = None
