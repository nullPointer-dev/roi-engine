"""Actuals in, reconciliation out."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, status

from roi_api.deps import SessionDep
from roi_api.schemas import ActualIn, PeriodReconciliationOut, PoolReconciliation, ReconciliationOut
from roi_api.services import actuals as svc

router = APIRouter(tags=["costs"])


def _out(session: SessionDep, industry: str, period: str | None) -> ReconciliationOut:
    currency, periods = svc.reconciliation(session, industry, period)
    return ReconciliationOut(
        industry=industry,
        currency=currency,
        periods=[
            PeriodReconciliationOut(
                period=p.period,
                actual=p.actual,
                attributed=p.attributed,
                idle=p.idle,
                pools=[PoolReconciliation(**asdict(line)) for line in p.pools],
            )
            for p in periods
        ],
    )


@router.post(
    "/actuals", response_model=list[ReconciliationOut], status_code=status.HTTP_201_CREATED
)
def post_actuals(
    items: list[ActualIn], session: SessionDep, true_up: bool = False
) -> list[ReconciliationOut]:
    """Record real period totals (a cloud bill, a team's payroll) in any currency the
    industry's fx table knows. Every transaction in the period is re-allocated, and
    the reconciliation for each touched period is returned."""
    touched = svc.record(session, [svc.ActualIn(**i.model_dump()) for i in items], true_up=true_up)
    return [_out(session, industry, period) for industry, period in touched]


@router.post("/reconciliation/true-up", response_model=ReconciliationOut)
def post_true_up(
    industry: str, period: str, session: SessionDep, on: bool = True
) -> ReconciliationOut:
    """Re-run a period's allocation against its stored bills with true-up on (allocations
    scaled so attributed equals each bill) or off (idle capacity shown). No bill is
    recorded again. 409 when the period has no bills."""
    svc.true_up(session, industry, period, on=on)
    return _out(session, industry, period)


@router.get("/reconciliation", response_model=ReconciliationOut)
def get_reconciliation(
    industry: str, session: SessionDep, period: str | None = None
) -> ReconciliationOut:
    """Per period and pool: actual vs attributed, coverage, and idle capacity as its own line."""
    return _out(session, industry, period)
