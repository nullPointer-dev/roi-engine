"""People's decisions: the review queue and labels.

A label (from review or a late outcome) is stored, the transaction is re-scored with
the person's outcome overriding rules and the classifier, and the earlier result stays
in the history. Review labels keep the text the person read, so they can join the
classifier's training set.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from roi_api.db.tables import LabelRow, ResultRow, TransactionRow
from roi_api.services import scoring
from roi_api.services.configs import DbSource, NotFoundError
from roi_engine.config.schema import CANONICAL, IndustryConfig


class UnknownOutcomeError(ValueError):
    pass


def current_result(session: Session, tenant: str, transaction_id: str) -> ResultRow:
    row = session.scalar(
        select(ResultRow).where(
            ResultRow.tenant == tenant,
            ResultRow.transaction_id == transaction_id,
            ResultRow.is_current,
        )
    )
    if row is None:
        raise NotFoundError(f"no transaction {transaction_id!r}")
    return row


def config_of(session: Session, row: ResultRow) -> IndustryConfig:
    return DbSource(session).resolve(row.config_name, row.config_version).config


def texts(cfg: IndustryConfig, signals: dict[str, Any]) -> tuple[str | None, str | None]:
    """What the customer last said and what came back, by the config's field names."""
    reply = signals.get(cfg.signals.ml_text) if cfg.signals.ml_text else None
    said = None
    ld = cfg.signals.loop_detection
    if ld is not None and ld.method == "embedding":
        turns = signals.get(ld.source)
        said = turns[-1] if isinstance(turns, list) and turns else turns
    return (str(said) if said else None, str(reply) if reply else None)


def label(
    session: Session,
    tenant: str,
    transaction_id: str,
    outcome: str,
    *,
    source: str,
    author: str | None,
    reason: str | None,
) -> None:
    """Store a person's outcome and re-score the transaction with it."""
    row = current_result(session, tenant, transaction_id)
    cfg = config_of(session, row)
    if outcome not in CANONICAL and outcome not in cfg.outcomes.custom_labels:
        raise UnknownOutcomeError(f"unknown outcome {outcome!r}")
    txn = session.get(TransactionRow, (tenant, transaction_id))
    _, reply = texts(cfg, dict(txn.signals) if txn else {})
    session.add(
        LabelRow(
            tenant=tenant,
            transaction_id=transaction_id,
            result_id=row.id,
            label=outcome,
            source=source,
            author=author,
            reason=reason,
            text_snapshot=reply,
        )
    )
    session.flush()
    scoring.rescore(session, [(tenant, transaction_id)], trigger=source)
