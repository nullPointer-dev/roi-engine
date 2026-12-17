"""Response and request models. They drive the OpenAPI document and, from it,
the frontend's generated types."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, Field


class Problem(BaseModel):
    detail: str
    problems: list[str] = Field(default_factory=list)


# ------------------------------------------------------------------ configs


class OutcomeCategory(BaseModel):
    label: str
    outcome: str
    """The canonical outcome this label maps onto (itself for canonical ones)."""
    custom: bool


class ConfigSummary(BaseModel):
    industry: str
    label: str
    published: bool
    live_version: int | None
    latest_version: int
    has_draft: bool
    currency: str | None
    locale: str | None
    timezone: str | None
    transaction_types: list[str]
    channels: list[str]
    outcomes: list[OutcomeCategory]
    labels: dict[str, str]
    baseline_outcome: str | None
    team_value_split: str | None
    counts: dict[str, int]
    """What the live version defines: transaction types, outcome categories, cost drivers
    and value rules."""


class VersionInfo(BaseModel):
    version: int
    status: str
    effective_from: date | None
    hash: str | None
    author: str | None
    change_note: str | None
    rolled_back_from: int | None
    created_at: datetime
    live: bool


class VersionDetail(VersionInfo):
    industry: str
    yaml: str
    resolved: dict[str, Any] | None
    lineage: list[str]


class DiffChange(BaseModel):
    path: str
    kind: str
    old: Any = None
    new: Any = None


class ConfigDiff(BaseModel):
    industry: str
    a: int
    b: int
    text: str
    changes: list[DiffChange]


class NewConfig(BaseModel):
    name: str = Field(description="The industry name, e.g. a new folder name under configs/.")
    yaml: str
    author: str | None = None
    change_note: str | None = None


class PublishRequest(BaseModel):
    version: int
    author: str | None = None
    change_note: str | None = None


class RollbackRequest(BaseModel):
    author: str | None = None
    change_note: str | None = None


# ------------------------------------------------------------------ ingestion


class RejectedEvent(BaseModel):
    event_id: str | None
    reason: str
    line: int | None = None


class ResultBrief(BaseModel):
    transaction_id: str
    industry: str
    outcome: str
    custom_label: str | None
    status: str
    method: str
    cost_to_serve: float
    outcome_value: float
    net_value: float
    roi: float | None
    config_version: int


class IngestResponse(BaseModel):
    accepted: int
    """New events stored."""
    duplicates: int
    """Events whose event_id was already stored: ignored, never double-counted."""
    transactions: int
    """Transactions re-scored."""
    rejected: list[RejectedEvent]
    results: list[ResultBrief]
    """The touched transactions' new results (first 100)."""


# ------------------------------------------------------------------ actuals


class ActualIn(BaseModel):
    industry: str
    period: str = Field(description="YYYY-MM, in the industry's timezone.")
    pool: str
    amount: float = Field(ge=0)
    currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")
    capacity_units: float | None = Field(default=None, gt=0)


class PoolReconciliation(BaseModel):
    pool: str
    label: str | None
    category: str
    method: str
    actual: float | None
    attributed: float
    estimated: float
    idle: float | None
    """Unused capacity (allocated pools) or the unattributed gap (measured pools)."""
    coverage: float | None
    rate: float | None
    driver_units: float | None
    capacity_units: float | None
    trued_up: bool


class PeriodReconciliationOut(BaseModel):
    period: str
    actual: float
    attributed: float
    idle: float
    pools: list[PoolReconciliation]


class ReconciliationOut(BaseModel):
    industry: str
    currency: str
    periods: list[PeriodReconciliationOut]
