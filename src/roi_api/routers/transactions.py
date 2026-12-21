"""Transactions: the drill-down list, the receipt, late outcomes and re-scoring."""

from __future__ import annotations

import base64
from dataclasses import asdict
from datetime import date
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, nulls_last, select

from roi_api.db.tables import CostLineRow, LabelRow, ResultRow, TransactionRow
from roi_api.deps import SessionDep
from roi_api.schemas import (
    BandsOut,
    ClassifierStep,
    CostLineOut,
    EvidenceOut,
    ExchangeOut,
    GuardOut,
    HistoryEntry,
    JudgeProvenance,
    JudgeStep,
    OutcomeChange,
    PersonStep,
    Receipt,
    RescoreOut,
    RuleOut,
    TrailOut,
    TransactionPage,
    TransactionRowOut,
    ValueRuleOut,
    totals_out,
)
from roi_api.services import ml, review, scoring
from roi_api.services.aggregates import totals
from roi_api.services.bands import Item as BandItem
from roi_api.services.bands import bands as bands_of
from roi_api.services.configs import DbSource
from roi_api.services.filters import Filters, filters
from roi_api.services.llm import is_free
from roi_engine.classify import exchange_of
from roi_engine.config.schema import AllocatedDriver
from roi_engine.dsl import describe, explain
from roi_engine.phrasing import Phrasebook

router = APIRouter(tags=["transactions"])
FiltersDep = Annotated[Filters, Depends(filters)]

SORTABLE = {
    "ts": ResultRow.ts,
    "cost": ResultRow.cost_to_serve,
    "value": ResultRow.outcome_value,
    "net": ResultRow.net_value,
    "roi": ResultRow.roi,
    "waste": ResultRow.waste,
}


def _row(r: ResultRow) -> dict[str, Any]:
    return {name: getattr(r, name) for name in TransactionRowOut.model_fields}


def _cursor(offset: int) -> str:
    return base64.urlsafe_b64encode(str(offset).encode()).decode()


def _offset(cursor: str | None) -> int:
    if not cursor:
        return 0
    try:
        return max(0, int(base64.urlsafe_b64decode(cursor.encode()).decode()))
    except ValueError:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "bad cursor") from None


@router.get("/transactions", response_model=TransactionPage)
def list_transactions(
    session: SessionDep,
    f: FiltersDep,
    sort: str = Query(
        "-ts", description="ts, cost, value, net, roi or waste; prefix - for descending."
    ),
    cursor: str | None = None,
    limit: int = Query(50, ge=1, le=500),
) -> TransactionPage:
    """Current results, filtered like every aggregate so any figure can drill down here."""
    column = SORTABLE.get(sort.lstrip("-"))
    if column is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"cannot sort by {sort!r}")
    order = column.desc() if sort.startswith("-") else column.asc()
    offset = _offset(cursor)
    rows = session.scalars(
        f.apply(select(ResultRow))
        .order_by(nulls_last(order), ResultRow.id.desc())
        .offset(offset)
        .limit(limit + 1)
    ).all()
    total = session.scalar(f.apply(select(func.count(ResultRow.id)))) or 0
    more = len(rows) > limit
    return TransactionPage(
        items=[TransactionRowOut(**_row(r)) for r in rows[:limit]],
        total=total,
        next_cursor=_cursor(offset + limit) if more else None,
    )


DIMS = ("journey", "channel", "transaction_type", "modality")


def _exchange(cfg: Any, txn: TransactionRow | None) -> ExchangeOut | None:
    """What was asked and what came back, by the config's field names (the one function
    for "the request": exchange_of)."""
    if txn is None or not cfg.signals.ml_text:
        return None
    ex = exchange_of(txn.signals, cfg)
    ld = cfg.signals.loop_detection
    field = cfg.classification.ml.features.request or (
        ld.source if ld is not None and ld.method == "embedding" else None
    )
    if ex.request is None and ex.reply is None:
        return None
    return ExchangeOut(
        request_field=field,
        request=ex.request,
        context=ex.context,
        reply_field=cfg.signals.ml_text,
        reply=ex.reply,
    )


def _trail(
    session: Any, current: ResultRow, txn: TransactionRow | None, cfg: Any, rule: Any
) -> TrailOut:
    """How the outcome was decided: the rule, the classifier's reading against its
    thresholds, the judge's verdict with its provenance, a person's label."""
    method = current.method
    hands_over = method != "rule" and method != "fallback" and current.p_wrong is not None
    out = TrailOut(
        rule_decided=method == "rule",
        hands_over=hands_over or bool(rule is not None and rule.verify_with_ml),
        fallback=method == "fallback",
    )
    if current.p_wrong is not None:
        ev = ml.classifier_eval(current.industry)
        known = ev is not None and ev.get("version") == current.model_version
        out.classifier = ClassifierStep(
            p_wrong=current.p_wrong,
            lo=ev["lo"] if ev and known else None,
            hi=ev["hi"] if ev and known else None,
            share=ev.get("expected_wrong_share") if ev and known else None,
            automatic_wrong=bool(ev.get("automatic_wrong", True)) if ev and known else True,
            decided=method == "ml" and current.status != "needs_review",
            leans=current.outcome,
            model_version=current.model_version,
            model_hash=current.model_hash,
            thresholds_known=known,
            guard=GuardOut(**current.guard) if current.guard else None,
        )
    jc = cfg.classification.ml.judge
    if txn is not None and jc is not None:
        ex = exchange_of(txn.signals, cfg)
        if ex.reply is not None:
            from roi_api.services.judge import policy_for, stored_answers

            models = [m for m in jc.models if is_free(m)]
            a = (
                ml.judge()
                .with_answers(stored_answers(session))
                .answer(policy_for(jc, txn.journey), ex.request, ex.reply, models)
            )
            agreed = _judge_agreed(session, current)
            if a is not None and agreed is not None:
                out.judge = JudgeStep(
                    model=a.model,
                    at=a.at or a.date,
                    live=a.live,
                    latency_s=a.latency_s,
                    label=a.label,
                    confidence=a.confidence,
                    reason=a.reason,
                    agreed=agreed,
                )
    if out.classifier is not None and method != "ml":
        out.classifier.leans = _leaning(session, current, out.judge)
    if method == "human":
        label_row = session.scalars(
            select(LabelRow)
            .where(
                LabelRow.tenant == current.tenant,
                LabelRow.transaction_id == current.transaction_id,
            )
            .order_by(LabelRow.id.desc())
            .limit(1)
        ).first()
        if label_row is not None:
            out.person = PersonStep(
                label=label_row.label,
                source=label_row.source,
                author=label_row.author,
                at=label_row.created_at,
                reason=label_row.reason,
            )
    if current.status == "needs_review":
        out.waiting_for = "judge_or_person" if _judge_available(cfg, txn) else "person"
        if out.judge is not None:
            out.waiting_for = "person"  # the judge answered and disagreed
    return out


def _judge_agreed(session: Any, current: ResultRow) -> bool | None:
    """Whether the judge agreed with the classifier: its result was not sent to review.
    When a person decided later, the judge's own last result says; None when the judge
    never decided this transaction (its answer came after, or not at all)."""
    if current.method == "judge":
        return current.status != "needs_review"
    status = session.scalars(
        select(ResultRow.status)
        .where(
            ResultRow.tenant == current.tenant,
            ResultRow.transaction_id == current.transaction_id,
            ResultRow.method == "judge",
        )
        .order_by(ResultRow.id.desc())
        .limit(1)
    ).first()
    if status is None:
        return None
    return bool(status != "needs_review")


def _leaning(session: Any, current: ResultRow, judge: JudgeStep | None) -> str:
    """The classifier's own leaning when the judge or a person decided after it: the
    judge's label when the judge agreed, the other one when it did not, else the outcome
    of the last result the classifier gave."""
    if judge is not None and judge.label in ("success", "wrong"):
        return judge.label if judge.agreed else ("wrong" if judge.label == "success" else "success")
    last = session.scalars(
        select(ResultRow.outcome)
        .where(
            ResultRow.tenant == current.tenant,
            ResultRow.transaction_id == current.transaction_id,
            ResultRow.method == "ml",
        )
        .order_by(ResultRow.id.desc())
        .limit(1)
    ).first()
    return last if last is not None else current.outcome


def _judge_available(cfg: Any, txn: TransactionRow | None) -> bool:
    """Whether the judge could be asked about this transaction: its config version has a
    judge block with a free model, and there is a reply to judge."""
    jc = cfg.classification.ml.judge
    if jc is None or txn is None or not any(is_free(m) for m in jc.models):
        return False
    return exchange_of(txn.signals, cfg).reply is not None


def _rule_out(rule: Any, cfg: Any, current: ResultRow, txn: TransactionRow | None) -> RuleOut:
    """The matched rule, its place in the ordered list, and the values that made it match,
    in words from the config's labels."""
    ctx = dict(txn.signals) if txn else {}
    ctx.update({k: getattr(current, k) for k in DIMS})
    rules = cfg.classification.rules
    phrases = Phrasebook.of(cfg)
    return RuleOut(
        id=rule.id,
        text=phrases.criterion(rule.when),
        condition=describe(rule.when),
        position=rules.index(rule) + 1,
        of=len(rules),
        evidence=[
            EvidenceOut(**asdict(e), text=phrases.evidence(e)) for e in explain(rule.when, ctx)
        ],
    )


def _receipt(session: SessionDep, transaction_id: str, tenant: str) -> Receipt:
    current = session.scalar(
        select(ResultRow).where(
            ResultRow.tenant == tenant,
            ResultRow.transaction_id == transaction_id,
            ResultRow.is_current,
        )
    )
    if current is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no transaction {transaction_id!r}")
    txn = session.get(TransactionRow, (tenant, transaction_id))
    source = DbSource(session)
    rc = source.resolve(current.config_name, current.config_version)
    cfg = rc.config
    driver_labels = {d.name: d.label for d in cfg.cost_drivers}
    pool_labels = {p.name: p.label for p in cfg.cost_pools}
    rule = next((r for r in cfg.classification.rules if r.id == current.rule_id), None)
    value_rule = next((v for v in cfg.value_rules if v.id == current.value_rule_id), None)
    lines = session.scalars(
        select(CostLineRow).where(CostLineRow.result_id == current.id).order_by(CostLineRow.id)
    )
    history = session.scalars(
        select(ResultRow)
        .where(ResultRow.tenant == tenant, ResultRow.transaction_id == transaction_id)
        .order_by(ResultRow.seq.desc())
    )
    allocated = {d.name for d in cfg.cost_drivers if isinstance(d, AllocatedDriver)}
    # What each line's units count: the driver's signal, or its pool's driver signal.
    pools = {p.name: p for p in cfg.cost_pools}
    signals: dict[str, str | None] = {
        d.name: (
            pools[d.pool].driver_signal
            if isinstance(d, AllocatedDriver) and d.pool in pools
            else getattr(d, "signal", None)
        )
        for d in cfg.cost_drivers
    }
    return Receipt(
        **_row(current),
        currency=cfg.currency,
        locale=cfg.locale,
        infra=current.infra,
        labour=current.labour,
        reason=current.reason,
        rule=_rule_out(rule, cfg, current, txn) if rule else None,
        value_rule=ValueRuleOut(
            id=value_rule.id or "",
            type=value_rule.type,
            outcome=value_rule.outcome,
            channel=value_rule.channel,
            journey=value_rule.journey,
            modality=value_rule.modality,
            value=value_rule.value,
        )
        if value_rule
        else None,
        cost_lines=[
            CostLineOut(
                driver=ln.driver,
                label=driver_labels.get(ln.driver)
                or (pool_labels.get(ln.pool or "") if ln.driver in allocated else None),
                category=ln.category,
                provenance=ln.provenance,
                owner_team=ln.owner_team,
                pool=ln.pool,
                units=ln.units,
                signal=signals.get(ln.driver),
                rate=ln.rate,
                amount=ln.amount,
                original_amount=ln.original_amount,
                original_currency=ln.original_currency,
            )
            for ln in lines
        ],
        signals=txn.signals if txn else {},
        missing_signals=current.missing_signals,
        event_count=txn.event_count if txn else 0,
        closed_by=current.closed_by,
        last_ts=txn.last_ts if txn else None,
        config_name=current.config_name,
        config_hash=current.config_hash,
        model_version=current.model_version,
        model_hash=current.model_hash,
        judge=JudgeProvenance(
            model=current.judge_model,
            at=current.judge_at,
            live=bool(current.judge_live),
            latency_s=current.judge_latency_s,
        )
        if current.judge_model
        else None,
        p_wrong=current.p_wrong,
        trail=_trail(session, current, txn, cfg, rule),
        behaviour={
            kind: txn.signals.get(field)
            for kind, field in cfg.classification.ml.features.behaviour.items()
            if txn is not None and field in txn.signals
        }
        if txn is not None
        else {},
        exchange=_exchange(cfg, txn),
        judge_available=_judge_available(cfg, txn),
        lineage=list(rc.lineage),
        history=[
            HistoryEntry(
                seq=h.seq,
                trigger=h.trigger,
                outcome=h.outcome,
                custom_label=h.custom_label,
                method=h.method,
                status=h.status,
                cost_to_serve=h.cost_to_serve,
                net_value=h.net_value,
                roi=h.roi,
                config_version=h.config_version,
                created_at=h.created_at,
            )
            for h in history
        ],
    )


@router.get("/transactions/bands", response_model=BandsOut)
def transaction_bands(
    session: SessionDep,
    f: FiltersDep,
    max_bands: int = Query(44, ge=4, le=200),
) -> BandsOut:
    """The money strip: the filtered transactions (current and closed) in bands of net
    return, with what each band made or lost by outcome, and the totals above and below
    the line. Declared before /transactions/{transaction_id}, which would capture it."""
    rows = session.execute(
        f.apply(select(ResultRow.net_value, ResultRow.outcome, ResultRow.cost_to_serve)).where(
            ResultRow.state == "closed"
        )
    ).all()
    out = bands_of([BandItem(float(n), str(o), float(c)) for n, o, c in rows], max_bands)
    currency = "USD"
    if f.industry:
        from roi_api.services.configs import live_version

        live = live_version(DbSource(session).published(f.industry))
        if live is not None:
            currency = live.config.currency
    return BandsOut(industry=f.industry, currency=currency, **out)


@router.get("/transactions/{transaction_id}", response_model=Receipt)
def receipt(transaction_id: str, session: SessionDep, tenant: str = "default") -> Receipt:
    """One transaction's receipt: net return and ROI, cost lines with provenance and owner
    team, the value rule, why it ended that way, its signals, config version and hash."""
    return _receipt(session, transaction_id, tenant)


@router.patch("/transactions/{transaction_id}/outcome", response_model=Receipt)
def late_outcome(
    transaction_id: str, body: OutcomeChange, session: SessionDep, tenant: str = "default"
) -> Receipt:
    """Record an outcome learned later (for example, found wrong weeks after). The
    transaction is re-scored and its earlier result stays in the history."""
    try:
        review.label(
            session,
            tenant,
            transaction_id,
            body.outcome,
            source="late_outcome",
            author=body.author,
            reason=body.reason or "outcome reported later",
        )
    except review.UnknownOutcomeError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from None
    return _receipt(session, transaction_id, tenant)


@router.post("/rescore", response_model=RescoreOut)
def rescore(
    session: SessionDep,
    industry: str,
    date_from: Annotated[date | None, Query(alias="from")] = None,
    date_to: Annotated[date | None, Query(alias="to")] = None,
) -> RescoreOut:
    """Re-score a range after a back-dated config or a rule change. Each transaction is
    priced by the version now in effect at its time; history is kept."""
    f = Filters(industry=industry, date_from=date_from, date_to=date_to)
    before = totals(session, f)
    keys = [
        (t, x)
        for t, x in session.execute(f.apply(select(ResultRow.tenant, ResultRow.transaction_id)))
    ]
    scoring.rescore(session, keys, trigger="rescore")
    return RescoreOut(
        industry=industry,
        transactions=len(keys),
        before=totals_out(before),
        after=totals_out(totals(session, f)),
    )
