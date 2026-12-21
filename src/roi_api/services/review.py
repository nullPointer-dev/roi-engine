"""People's decisions: the review queue and labels.

A label (from review or a late outcome) is stored, the transaction is re-scored with
the person's outcome overriding rules and the classifier, and the earlier result stays
in the history. Review labels keep the text the person read, so they can join the
classifier's training set.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from roi_api.db.tables import LabelRow, ResultRow, TransactionRow
from roi_api.services import scoring
from roi_api.services.configs import DbSource, NotFoundError
from roi_engine.classify import exchange_of
from roi_engine.compiled import CompiledConfig, compile_config
from roi_engine.config.schema import CANONICAL, IndustryConfig
from roi_engine.models import Outcome
from roi_engine.value import price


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
    reply = exchange_of(dict(txn.signals) if txn else {}, cfg).reply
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


def unlabel(session: Session, tenant: str, transaction_id: str) -> bool:
    """Undo a review: delete the transaction's latest label from review and re-score it,
    so it is back in the queue with its provisional outcome (the history keeps both
    results). False when it has no review label."""
    row = session.scalar(
        select(LabelRow)
        .where(
            LabelRow.tenant == tenant,
            LabelRow.transaction_id == transaction_id,
            LabelRow.source == "review",
        )
        .order_by(LabelRow.id.desc())
        .limit(1)
    )
    if row is None:
        return False
    session.delete(row)
    session.flush()
    scoring.rescore(session, [(tenant, transaction_id)], trigger="review")
    return True


class Pricer:
    """What a waiting transaction would be worth as a success and as wrong: the same
    value-rule matcher scoring uses, on the transaction's dimensions and signals, under
    the config version that scored it (compiled once per version)."""

    def __init__(self, source: DbSource) -> None:
        self.source = source
        self._cc: dict[tuple[str, int], CompiledConfig] = {}

    def compiled(self, name: str, version: int) -> CompiledConfig:
        key = (name, version)
        if key not in self._cc:
            self._cc[key] = compile_config(self.source.resolve(name, version))
        return self._cc[key]

    def values(self, result: ResultRow, txn: TransactionRow) -> tuple[float, float]:
        cc = self.compiled(result.config_name, result.config_version)
        ctx = dict(txn.signals or {})
        ctx.update(
            tenant=txn.tenant,
            industry=txn.industry,
            modality=txn.modality,
            transaction_type=txn.transaction_type,
            journey=result.journey,
            channel=result.channel,
            team=result.primary_team,
            handling_mode=result.handling_mode,
        )
        answered = price(ctx, Outcome.SUCCESS, None, cc).value
        wrong = price(ctx, Outcome.WRONG, None, cc).value
        return answered, wrong


def judge_reason(reason: str, method: str) -> str | None:
    """The judge's own words, after "disagree: " in a disagreement's reason."""
    if method != "judge":
        return None
    _, sep, tail = reason.partition("disagree: ")
    if sep:
        return tail.strip() or None
    _, sep, tail = reason.partition(": ")
    return tail.strip() if sep else None


def text_p_wrong(guard: dict[str, object] | None) -> float | None:
    """When the guard held a reply in the band: the text-only reading as a chance of
    wrong (the reason's "the text alone reads it as a success (0.83)" is 0.17)."""
    if not guard:
        return None
    side = guard.get("text_side")
    leans = guard.get("leans")
    if not isinstance(side, (int, float)):
        return None
    return float(side) if leans == "wrong" else 1.0 - float(side)
