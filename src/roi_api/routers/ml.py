"""ML metrics: the hold-out evaluation and who decides outcomes in the data."""

from __future__ import annotations

from fastapi import APIRouter
from sqlalchemy import func, select

from roi_api.db.tables import LabelRow, ResultRow
from roi_api.deps import SessionDep
from roi_api.routers.transactions import FiltersDep
from roi_api.schemas import Evaluation, MlMetricsOut
from roi_api.services import aggregates as agg
from roi_api.services import ml

router = APIRouter(tags=["ml"])


@router.get("/ml/metrics", response_model=MlMetricsOut)
def ml_metrics(industry: str, session: SessionDep, f: FiltersDep) -> MlMetricsOut:
    """Per-class precision, recall and F1, accuracy, macro F1 and the confusion matrix
    on the held-out set, plus, for the filtered transactions, who decided them."""
    f.industry = industry
    evaluation = ml.metrics().get(industry)
    by_method = {str(k[0]): t.count for k, t in agg.group(session, f, ["method"]).items()}
    needs_review = session.scalar(
        f.apply(select(func.count(ResultRow.id))).where(ResultRow.status == "needs_review")
    )
    labels = session.scalar(
        select(func.count(LabelRow.id))
        .join(
            ResultRow,
            (ResultRow.tenant == LabelRow.tenant)
            & (ResultRow.transaction_id == LabelRow.transaction_id)
            & ResultRow.is_current,
        )
        .where(ResultRow.industry == industry)
    )
    return MlMetricsOut(
        industry=industry,
        evaluation=Evaluation(**evaluation) if evaluation else None,
        decided_by=by_method,
        needs_review=int(needs_review or 0),
        labels=int(labels or 0),
    )
