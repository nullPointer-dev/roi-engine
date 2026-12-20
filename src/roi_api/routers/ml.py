"""ML metrics: the hold-out evaluation and who decides outcomes in the data."""

from __future__ import annotations

from fastapi import APIRouter
from sqlalchemy import func, select

from roi_api.db.tables import CostLineRow, LabelRow, ResultRow
from roi_api.deps import SessionDep
from roi_api.routers.transactions import FiltersDep
from roi_api.schemas import ClassifierEval, Evaluation, MlMetricsOut, PriorMonth
from roi_api.services import aggregates as agg
from roi_api.services import ml

router = APIRouter(tags=["ml"])


@router.get("/ml/metrics", response_model=MlMetricsOut)
def ml_metrics(industry: str, session: SessionDep, f: FiltersDep) -> MlMetricsOut:
    """The whole chain on the held-out set (per-class precision, recall and F1, accuracy,
    macro F1, the confusion matrix); the wrong classifier's key figures on held-out
    templates with 95% intervals, and the judge's; and, for the filtered transactions,
    who decided them and what the judge cost."""
    f.industry = industry
    evaluation = ml.metrics().get(industry)
    by_method = {str(k[0]): t.count for k, t in agg.group(session, f, ["method"]).items()}
    needs_review = session.scalar(
        f.apply(select(func.count(ResultRow.id))).where(ResultRow.status == "needs_review")
    )
    # of each method's results, those still provisional: leanings waiting for the judge
    # or a person (the classifier's band), counted apart from its automatic decisions
    waiting = {
        str(method): int(n)
        for method, n in session.execute(
            f.apply(select(ResultRow.method, func.count(ResultRow.id)))
            .where(ResultRow.status == "needs_review")
            .group_by(ResultRow.method)
        )
    }
    # of the judge's decisions, those it made live (asked by the API), not in a batch run
    judged_live = session.scalar(
        f.apply(select(func.count(ResultRow.id))).where(
            ResultRow.method == "judge", ResultRow.judge_live.is_(True)
        )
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
    judge_cost = session.scalar(
        f.apply(
            select(func.coalesce(func.sum(CostLineRow.amount), 0.0))
            .select_from(ResultRow)
            .join(CostLineRow, CostLineRow.result_id == ResultRow.id)
            .where(CostLineRow.driver == "judge")
        )
    )
    classifier = ml.classifier_eval(industry)
    return MlMetricsOut(
        industry=industry,
        evaluation=Evaluation(**evaluation) if evaluation else None,
        classifier=ClassifierEval(**classifier) if classifier else None,
        decided_by=by_method,
        waiting=waiting,
        judged_live=int(judged_live or 0),
        needs_review=int(needs_review or 0),
        labels=int(labels or 0),
        judge_cost=float(judge_cost or 0.0),
        prior=[PriorMonth(**m) for m in ml.prior_by_month(session, industry)],
    )
