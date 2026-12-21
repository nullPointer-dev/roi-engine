"""The review queue: decisions below the confidence line wait for a person."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import func, select

from roi_api.db.tables import ResultRow, TransactionRow
from roi_api.deps import SessionDep
from roi_api.routers.transactions import FiltersDep, _cursor, _offset, _receipt
from roi_api.schemas import Receipt, ReviewItem, ReviewLabel, ReviewQueue
from roi_api.services import review
from roi_api.services.configs import DbSource, live_version
from roi_engine.classify import exchange_of

router = APIRouter(tags=["review"])


@router.get("/review", response_model=ReviewQueue)
def review_queue(
    session: SessionDep,
    f: FiltersDep,
    cursor: str | None = None,
    limit: int = Query(20, ge=1, le=200),
    kind: Literal["all", "disagreed", "not_read"] = "all",
) -> ReviewQueue:
    """Transactions that need a person, least confident first, with what was said.
    `kind` narrows the page to what the judge disagreed with, or what it has not read;
    the counts always cover the whole queue."""
    f.status = "needs_review"
    offset = _offset(cursor)
    shown = f.apply(select(ResultRow, TransactionRow))
    if kind == "disagreed":
        shown = shown.where(ResultRow.method == "judge")
    elif kind == "not_read":
        shown = shown.where(ResultRow.method == "ml")
    rows = session.execute(
        shown.join(
            TransactionRow,
            (TransactionRow.tenant == ResultRow.tenant)
            & (TransactionRow.transaction_id == ResultRow.transaction_id),
        )
        .order_by(ResultRow.confidence.asc(), ResultRow.ts.desc(), ResultRow.id.desc())
        .offset(offset)
        .limit(limit + 1)
    ).all()
    total = session.scalar(f.apply(select(func.count(ResultRow.id)))) or 0
    source = DbSource(session)
    pricer = review.Pricer(source)
    items = []
    for result, txn in rows[:limit]:
        cfg = source.resolve(result.config_name, result.config_version).config
        seen = exchange_of(dict(txn.signals), cfg)
        answered, wrong = pricer.values(result, txn)
        items.append(
            ReviewItem(
                transaction_id=result.transaction_id,
                tenant=result.tenant,
                ts=result.ts,
                journey=result.journey,
                channel=result.channel,
                transaction_type=result.transaction_type,
                outcome=result.outcome,
                custom_label=result.custom_label,
                method=result.method,
                confidence=result.confidence,
                reason=result.reason,
                request=seen.request,
                context=seen.context,
                reply=seen.reply,
                p_wrong=result.p_wrong,
                # the judge decided and disagreed: the classifier leaned the other way
                classifier_leaned=(
                    ("wrong" if result.outcome == "success" else "success")
                    if result.method == "judge" and result.outcome in ("success", "wrong")
                    else None
                ),
                value_now=result.outcome_value,
                value_if_answered=answered,
                value_if_wrong=wrong,
                judge_reason=review.judge_reason(result.reason, result.method),
                p_wrong_text=review.text_p_wrong(result.guard),
            )
        )
    # what every waiting label can still move, over the whole queue
    at_stake = 0.0
    for result, txn in session.execute(
        f.apply(select(ResultRow, TransactionRow)).join(
            TransactionRow,
            (TransactionRow.tenant == ResultRow.tenant)
            & (TransactionRow.transaction_id == ResultRow.transaction_id),
        )
    ):
        answered, wrong = pricer.values(result, txn)
        at_stake += abs(answered - wrong)
    # the classifier's band left by config versions without a judge (say September's and
    # October's): only a person can settle these, whatever the judge's budget
    without_judge = with_judge = 0
    for name, version, n in session.execute(
        f.apply(select(ResultRow.config_name, ResultRow.config_version, func.count(ResultRow.id)))
        .where(ResultRow.method == "ml")
        .group_by(ResultRow.config_name, ResultRow.config_version)
    ):
        if source.resolve(name, version).config.classification.ml.judge is None:
            without_judge += int(n)
        else:
            with_judge += int(n)
    by_method = dict(
        session.execute(
            f.apply(select(ResultRow.method, func.count(ResultRow.id))).group_by(ResultRow.method)
        ).all()
    )
    live = live_version(source.published(f.industry)) if f.industry else None
    return ReviewQueue(
        items=items,
        total=total,
        without_judge=without_judge,
        judge_disagreed=int(by_method.get("judge", 0)),
        not_read=with_judge,
        fallback=int(by_method.get("fallback", 0)),
        at_stake=round(at_stake, 2),
        threshold=live.config.classification.ml.review_threshold if live else None,
        next_cursor=_cursor(offset + limit) if len(rows) > limit else None,
    )


@router.post("/review/{transaction_id}", response_model=Receipt)
def post_review(transaction_id: str, body: ReviewLabel, session: SessionDep) -> Receipt:
    """A person's label: re-scores the transaction (history kept) and is stored, with
    the text the person read, for retraining the classifier."""
    try:
        review.label(
            session,
            body.tenant,
            transaction_id,
            body.outcome,
            source="review",
            author=body.author,
            reason=body.reason or "labelled in review",
        )
    except review.UnknownOutcomeError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from None
    return _receipt(session, transaction_id, body.tenant)


@router.delete("/review/{transaction_id}", response_model=Receipt)
def undo_review(transaction_id: str, session: SessionDep, tenant: str = "default") -> Receipt:
    """Undo a person's label: its latest review label is deleted and the transaction
    re-scored, so it waits in the queue again with its provisional outcome."""
    if not review.unlabel(session, tenant, transaction_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"{transaction_id} has no review label")
    return _receipt(session, transaction_id, tenant)
