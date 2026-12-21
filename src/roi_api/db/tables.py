"""Database tables.

Results keep their history: a re-score inserts a new row (seq + 1) with its own
cost lines and clears `is_current` on the old one, in one transaction. A partial
unique index allows exactly one current result per transaction. Results carry
their dimensions and local day, week and month, so every aggregate is a plain
GROUP BY on one table (plus cost_lines for teams and provenance).
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any, cast

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import TypeDecorator

NAMING = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

Json = JSON().with_variant(JSONB(), "postgresql")


class UTCDateTime(TypeDecorator[datetime]):
    """Timezone-aware UTC datetimes on every backend (SQLite stores naive UTC)."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        value = value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
        return value.replace(tzinfo=None) if dialect.name == "sqlite" else value

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING)


class ConfigRow(Base):
    __tablename__ = "configs"
    __table_args__ = (UniqueConstraint("name", "version"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200), index=True)
    version: Mapped[int] = mapped_column(Integer)
    yaml: Mapped[str] = mapped_column(Text)
    resolved: Mapped[dict[str, Any] | None] = mapped_column(Json, nullable=True)
    resolved_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(16))
    effective_from: Mapped[date | None] = mapped_column(Date, nullable=True)
    author: Mapped[str | None] = mapped_column(String(200), nullable=True)
    change_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    rolled_back_from: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class EventRow(Base):
    __tablename__ = "events"
    __table_args__ = (Index(None, "tenant", "transaction_id"),)

    event_id: Mapped[str] = mapped_column(String(200), primary_key=True)
    tenant: Mapped[str] = mapped_column(String(100))
    transaction_id: Mapped[str] = mapped_column(String(200))
    industry: Mapped[str] = mapped_column(String(200))
    modality: Mapped[str | None] = mapped_column(String(100), nullable=True)
    transaction_type: Mapped[str] = mapped_column(String(200))
    journey: Mapped[str | None] = mapped_column(String(200), nullable=True)
    channel: Mapped[str | None] = mapped_column(String(200), nullable=True)
    team: Mapped[str | None] = mapped_column(String(200), nullable=True)
    timestamp: Mapped[datetime] = mapped_column(UTCDateTime)
    signals: Mapped[dict[str, Any]] = mapped_column(Json)
    received_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class TransactionRow(Base):
    """The merged view of a transaction's events, with its lifecycle state."""

    __tablename__ = "transactions"
    __table_args__ = (Index(None, "industry", "period"), Index(None, "state"))

    tenant: Mapped[str] = mapped_column(String(100), primary_key=True)
    transaction_id: Mapped[str] = mapped_column(String(200), primary_key=True)
    industry: Mapped[str] = mapped_column(String(200))
    modality: Mapped[str | None] = mapped_column(String(100), nullable=True)
    transaction_type: Mapped[str] = mapped_column(String(200))
    journey: Mapped[str | None] = mapped_column(String(200), nullable=True)
    channel: Mapped[str | None] = mapped_column(String(200), nullable=True)
    team: Mapped[str | None] = mapped_column(String(200), nullable=True)
    handling_mode: Mapped[str | None] = mapped_column(String(100), nullable=True)
    first_ts: Mapped[datetime] = mapped_column(UTCDateTime)
    last_ts: Mapped[datetime] = mapped_column(UTCDateTime)
    period: Mapped[str] = mapped_column(String(7))
    event_count: Mapped[int] = mapped_column(Integer)
    signals: Mapped[dict[str, Any]] = mapped_column(Json)
    state: Mapped[str] = mapped_column(String(16))
    closed_by: Mapped[str | None] = mapped_column(String(16), nullable=True)
    unknown_type: Mapped[bool] = mapped_column(Boolean, default=False)
    unknown_channel: Mapped[bool] = mapped_column(Boolean, default=False)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class ResultRow(Base):
    __tablename__ = "results"
    __table_args__ = (
        Index(
            "uq_results_current",
            "tenant",
            "transaction_id",
            unique=True,
            sqlite_where=text("is_current"),
            postgresql_where=text("is_current"),
        ),
        Index(None, "industry", "is_current", "ts"),
        Index(None, "tenant", "transaction_id", "seq"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    tenant: Mapped[str] = mapped_column(String(100))
    transaction_id: Mapped[str] = mapped_column(String(200))
    is_current: Mapped[bool] = mapped_column(Boolean)
    seq: Mapped[int] = mapped_column(Integer)
    trigger: Mapped[str] = mapped_column(String(32))
    industry: Mapped[str] = mapped_column(String(200))
    modality: Mapped[str | None] = mapped_column(String(100), nullable=True)
    transaction_type: Mapped[str] = mapped_column(String(200))
    journey: Mapped[str | None] = mapped_column(String(200), nullable=True)
    channel: Mapped[str | None] = mapped_column(String(200), nullable=True)
    handling_mode: Mapped[str | None] = mapped_column(String(100), nullable=True)
    primary_team: Mapped[str | None] = mapped_column(String(200), nullable=True)
    ts: Mapped[datetime] = mapped_column(UTCDateTime)
    day: Mapped[str] = mapped_column(String(10))
    week: Mapped[str] = mapped_column(String(10))
    month: Mapped[str] = mapped_column(String(7))
    state: Mapped[str] = mapped_column(String(16))
    closed_by: Mapped[str | None] = mapped_column(String(16), nullable=True)
    outcome: Mapped[str] = mapped_column(String(16))
    custom_label: Mapped[str | None] = mapped_column(String(100), nullable=True)
    method: Mapped[str] = mapped_column(String(16))
    confidence: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(16))
    rule_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    reason: Mapped[str] = mapped_column(Text)
    value_rule_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    infra: Mapped[float] = mapped_column(Float)
    labour: Mapped[float] = mapped_column(Float)
    cost_to_serve: Mapped[float] = mapped_column(Float)
    outcome_value: Mapped[float] = mapped_column(Float)
    net_value: Mapped[float] = mapped_column(Float)
    roi: Mapped[float | None] = mapped_column(Float, nullable=True)
    waste: Mapped[float] = mapped_column(Float)
    config_name: Mapped[str] = mapped_column(String(200))
    config_version: Mapped[int] = mapped_column(Integer)
    config_hash: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    """The trained model that scored it (when the classifier was asked), with its hash."""
    model_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    p_wrong: Mapped[float | None] = mapped_column(Float, nullable=True)
    guard: Mapped[dict[str, Any] | None] = mapped_column(Json, nullable=True)
    """When the classifier's guard blocked an automatic call (roi_engine.models.Guard)."""
    """The classifier's p' for the reply, when it read one (for monitoring the prior)."""
    judge_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    """When the judge was asked: the model that answered, and the provenance below."""
    judge_at: Mapped[str | None] = mapped_column(String(32), nullable=True)
    """When it was asked: an ISO time, or only the date for older batch answers."""
    judge_live: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    """Asked by the API as it arrived or on request (live), or in a batch run."""
    judge_latency_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    missing_signals: Mapped[list[str]] = mapped_column(Json)
    unknown_type: Mapped[bool] = mapped_column(Boolean, default=False)
    unknown_channel: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class CostLineRow(Base):
    __tablename__ = "cost_lines"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    result_id: Mapped[int] = mapped_column(ForeignKey("results.id", ondelete="CASCADE"), index=True)
    driver: Mapped[str] = mapped_column(String(200))
    category: Mapped[str] = mapped_column(String(16))
    provenance: Mapped[str] = mapped_column(String(16))
    owner_team: Mapped[str | None] = mapped_column(String(200), nullable=True)
    pool: Mapped[str | None] = mapped_column(String(200), nullable=True)
    units: Mapped[float | None] = mapped_column(Float, nullable=True)
    rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    amount: Mapped[float] = mapped_column(Float)
    original_amount: Mapped[float | None] = mapped_column(Float, nullable=True)
    original_currency: Mapped[str | None] = mapped_column(String(3), nullable=True)


class ActualRow(Base):
    """A period's real total for one pool. Every upload is kept; the latest wins."""

    __tablename__ = "actuals"
    __table_args__ = (Index(None, "industry", "period"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    industry: Mapped[str] = mapped_column(String(200))
    period: Mapped[str] = mapped_column(String(7))
    pool: Mapped[str] = mapped_column(String(200))
    amount: Mapped[float] = mapped_column(Float)
    currency: Mapped[str | None] = mapped_column(String(3), nullable=True)
    capacity_units: Mapped[float | None] = mapped_column(Float, nullable=True)
    received_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class AllocationRow(Base):
    """One allocation run per pool and period. The latest sets the period's rate."""

    __tablename__ = "allocations"
    __table_args__ = (Index(None, "industry", "period", "pool"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    industry: Mapped[str] = mapped_column(String(200))
    period: Mapped[str] = mapped_column(String(7))
    pool: Mapped[str] = mapped_column(String(200))
    category: Mapped[str] = mapped_column(String(16))
    method: Mapped[str] = mapped_column(String(16))
    actual: Mapped[float] = mapped_column(Float)
    driver_units: Mapped[float] = mapped_column(Float)
    capacity_units: Mapped[float | None] = mapped_column(Float, nullable=True)
    rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    attributed: Mapped[float] = mapped_column(Float)
    idle: Mapped[float] = mapped_column(Float)
    trued_up: Mapped[bool] = mapped_column(Boolean, default=False)
    computed_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class LabelRow(Base):
    """An outcome a person decided: a late outcome now, review labels in phase 4.

    The latest label per transaction overrides classification on every re-score,
    and the table doubles as the retraining set."""

    __tablename__ = "review_labels"
    __table_args__ = (Index(None, "tenant", "transaction_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    tenant: Mapped[str] = mapped_column(String(100))
    transaction_id: Mapped[str] = mapped_column(String(200))
    result_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    label: Mapped[str] = mapped_column(String(100))
    source: Mapped[str] = mapped_column(String(32))
    author: Mapped[str | None] = mapped_column(String(200), nullable=True)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    text_snapshot: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class IngestCounterRow(Base):
    """Duplicate events ignored, per industry and day, for data quality."""

    __tablename__ = "ingest_counters"

    industry: Mapped[str] = mapped_column(String(200), primary_key=True)
    day: Mapped[str] = mapped_column(String(10), primary_key=True)
    duplicates: Mapped[int] = mapped_column(Integer, default=0)


class MetaRow(Base):
    """Facts about the database itself, by key. `seed_fingerprint` records what the
    demo data was built from, so a stale seed can be found and rebuilt."""

    __tablename__ = "meta"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[dict[str, Any]] = mapped_column(Json)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, onupdate=utcnow)


class RepricedRow(Base):
    """A previous window re-priced at a later version, for like-for-like comparison:
    one row per industry, window and version, for every transaction in the window.
    Written at image build (`roi precompute`) or on first use, so a small server never
    re-scores a month on a page load. `stamp` is the window's result count and latest
    result id: any re-score in the window makes the row stale."""

    __tablename__ = "repriced"

    key: Mapped[str] = mapped_column(String(200), primary_key=True)
    industry: Mapped[str] = mapped_column(String(200))
    data: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


def table(model: type[Base]) -> Table:
    """The Core table behind a model: bulk inserts through it batch rows into
    multi-row VALUES statements instead of the ORM's per-row path."""
    return cast(Table, model.__table__)


class JudgeVerdictRow(Base):
    """A verdict the API bought at run time (live judging, or "Ask the judge now"), by the
    same cache key as the committed batch answers: bought once, kept with the database.
    The transaction it was first asked for is kept for reference."""

    __tablename__ = "judge_verdicts"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    label: Mapped[str] = mapped_column(String(16))
    confidence: Mapped[float] = mapped_column(Float)
    reason: Mapped[str] = mapped_column(Text)
    model: Mapped[str] = mapped_column(String(128))
    tokens_in: Mapped[int] = mapped_column(Integer)
    tokens_out: Mapped[int] = mapped_column(Integer)
    reasoning_tokens: Mapped[int] = mapped_column(Integer)
    batch: Mapped[int] = mapped_column(Integer)
    date: Mapped[str] = mapped_column(String(10))
    at: Mapped[str | None] = mapped_column(String(32), nullable=True)
    latency_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    prompt_version: Mapped[str] = mapped_column(String(32))
    live: Mapped[bool] = mapped_column(Boolean, default=True)
    tenant: Mapped[str | None] = mapped_column(String(64), nullable=True)
    transaction_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
