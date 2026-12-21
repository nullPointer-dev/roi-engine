"""Insights: fixes with their savings, and days that broke the pattern."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, HTTPException, status

from roi_api.deps import SessionDep
from roi_api.routers.transactions import FiltersDep
from roi_api.schemas import AnomalyOut, InsightsOut, ScenarioOut, WeeklyOut
from roi_api.services import insights as svc
from roi_api.services import weekly
from roi_api.services.configs import DbSource, live_version
from roi_api.settings import get_settings
from roi_engine.phrasing import Phrasebook

router = APIRouter(tags=["insights"])


@router.get("/insights/weekly", response_model=WeeklyOut | None)
def get_weekly(industry: str) -> WeeklyOut | None:
    """The industry's latest weekly summary: a paragraph a free model wrote from the
    API's figures, every number checked against them (or, when it was not asked or
    used a number it was not given, the template's paragraph from the same figures).
    None until `make summarise-week` has run."""
    e = weekly.latest(get_settings().models_dir / weekly.CACHE_NAME, industry)
    if e is None:
        return None
    return WeeklyOut(
        industry=e.industry,
        week_from=e.week_from,
        week_to=e.week_to,
        text=e.text,
        written_by=e.written_by,
        model=e.model,
        note=e.note,
    )


@router.get("/insights", response_model=InsightsOut)
def get_insights(industry: str, session: SessionDep, f: FiltersDep) -> InsightsOut:
    """The config's scenarios, each with the saving from re-pricing the transactions it
    would change at the observed economics of the alternative; and anomalies, by a
    rolling z-score on daily net return, loop rate and cost per transaction."""
    live = live_version(DbSource(session).published(industry))
    if live is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"unknown industry {industry!r}")
    f.industry = industry
    cfg = live.config
    by_id = {s.id: s for s in cfg.insights.scenarios}
    phrases = Phrasebook.of(cfg)

    def trigger(sid: str) -> str | None:
        t = by_id[sid].trigger
        return phrases.predicate(t) if t is not None else None

    return InsightsOut(
        industry=industry,
        currency=cfg.currency,
        scenarios=[
            ScenarioOut(
                **asdict(r),
                segment=phrases.modifier(by_id[r.id].segment),
                trigger=trigger(r.id),
                segment_filters=svc.segment_filters(by_id[r.id].segment),
                assumed=by_id[r.id].assume.economics_of,
            )
            for r in svc.scenarios(session, f, cfg)
        ],
        anomalies=[AnomalyOut(**asdict(a)) for a in svc.find_anomalies(session, f, cfg, industry)],
    )
