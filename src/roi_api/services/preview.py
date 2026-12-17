"""Impact preview: re-score stored transactions under a draft config, without saving.

The draft prices every transaction of the industry in the window (as if it had
been in effect for all of them), with the same stored allocation rates and human
labels as the live results, so the difference is the draft's alone.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from roi_api.db.tables import ResultRow
from roi_api.services.aggregates import group, totals
from roi_api.services.configs import DbSource
from roi_api.services.filters import Filters
from roi_api.services.ml import classifier, judge, similarity
from roi_api.services.scoring import load_events, load_labels, load_rates
from roi_engine.aggregate import Totals
from roi_engine.config import ConfigError, parse_document, resolve_document
from roi_engine.config.resolve import ResolvedConfig
from roi_engine.pipeline import score_batch


@dataclass(slots=True)
class OutcomeImpact:
    outcome: str
    current: Totals
    draft: Totals


@dataclass(slots=True)
class Impact:
    industry: str
    draft_version: int
    date_from: date
    date_to: date
    current: Totals
    draft: Totals
    changed: int
    """Transactions whose net return changes."""
    by_outcome: list[OutcomeImpact] = field(default_factory=list)


def draft_config(
    session: Session, industry: str, *, text: str | None, version: int | None
) -> ResolvedConfig:
    source = DbSource(session, include_drafts=True)
    if text is not None:
        doc = parse_document(industry, text)
        return resolve_document(doc, DbSource(session))
    if version is None:
        raise ConfigError("preview", ["give either yaml or a saved draft version"])
    source.row(industry, version)
    return source.resolve(industry, version)


def window(
    session: Session, industry: str, date_from: date | None, date_to: date | None
) -> tuple[date, date]:
    """Default window: the 30 days up to the latest day with data."""
    if date_from and date_to:
        return date_from, date_to
    last = session.scalar(
        select(func.max(ResultRow.day)).where(ResultRow.industry == industry, ResultRow.is_current)
    )
    end = date_to or (date.fromisoformat(last) if last else date.today())
    return date_from or end - timedelta(days=29), end


def preview(
    session: Session,
    industry: str,
    draft: ResolvedConfig,
    date_from: date | None = None,
    date_to: date | None = None,
) -> Impact:
    start, end = window(session, industry, date_from, date_to)
    f = Filters(industry=industry, date_from=start, date_to=end)
    current_rows = {
        (t, x): float(net)
        for t, x, net in session.execute(
            f.apply(select(ResultRow.tenant, ResultRow.transaction_id, ResultRow.net_value))
        )
    }
    keys = list(current_rows)
    batch = score_batch(
        load_events(session, keys),
        {industry: [draft]},
        rates=load_rates(session, [industry]),
        labels=load_labels(session, keys),
        similarity=similarity(),
        classifier=classifier(),
        judge=judge(),
    )
    draft_total = Totals()
    draft_by: dict[str, Totals] = defaultdict(Totals)
    changed = 0
    for r in batch.results:
        draft_total.add(r)
        draft_by[r.outcome.value].add(r)
        if abs(current_rows.get((r.tenant, r.transaction_id), 0.0) - r.net_value) > 1e-9:
            changed += 1
    current_by = {str(k[0]): t for k, t in group(session, f, ["outcome"]).items()}
    outcomes = sorted(set(current_by) | set(draft_by))
    return Impact(
        industry=industry,
        draft_version=draft.version,
        date_from=start,
        date_to=end,
        current=totals(session, f),
        draft=draft_total,
        changed=changed,
        by_outcome=[
            OutcomeImpact(o, current_by.get(o, Totals()), draft_by.get(o, Totals()))
            for o in outcomes
        ],
    )
