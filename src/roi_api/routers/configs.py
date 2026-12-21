"""Config as a product: list, inspect, diff, draft, publish and roll back."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import func, select

from roi_api.db.tables import ConfigRow, ResultRow
from roi_api.deps import SessionDep
from roi_api.schemas import (
    ConfigDiff,
    ConfigSummary,
    DiffChange,
    ImpactOut,
    NewConfig,
    OutcomeCategory,
    OutcomeImpactOut,
    PreviewRequest,
    PriceChangeOut,
    PublishRequest,
    RollbackRequest,
    ValueRuleUsage,
    VersionDetail,
    VersionInfo,
    totals_out,
)
from roi_api.services import configs as store
from roi_api.services import preview as preview_svc
from roi_api.services import scoring
from roi_api.services import versions as versions_svc
from roi_api.services.filters import Filters
from roi_engine.config import parse_document, resolved_diff, text_diff
from roi_engine.config.schema import CANONICAL
from roi_engine.models import Outcome

router = APIRouter(prefix="/configs", tags=["configs"])


def _humanise(name: str) -> str:
    return name.replace("_", " ").capitalize()


def _summary(source: store.DbSource, name: str) -> ConfigSummary:
    rows = source.all_versions(name)
    published = source.published(name)
    live = store.live_version(published)
    cfg = live.config if live else None
    outcomes = [OutcomeCategory(label=o.value, outcome=o.value, custom=False) for o in Outcome]
    if cfg:
        outcomes += [
            OutcomeCategory(label=k, outcome=v.value, custom=True)
            for k, v in cfg.outcomes.custom_labels.items()
        ]
    return ConfigSummary(
        industry=name,
        label=(cfg.label if cfg and cfg.label else _humanise(name)),
        published=live is not None,
        live_version=live.version if live else None,
        latest_version=max(r.version for r in rows),
        has_draft=any(r.status == store.DRAFT for r in rows),
        currency=cfg.currency if cfg else None,
        locale=cfg.locale if cfg else None,
        timezone=cfg.timezone if cfg else None,
        transaction_types=list(cfg.transaction_types) if cfg else [],
        channels=list(cfg.channels) if cfg else [],
        outcomes=outcomes,
        labels=dict(cfg.labels) if cfg else {},
        baseline_outcome=cfg.comparison.baseline_outcome.value if cfg else None,
        team_value_split=cfg.aggregation.team_value_split if cfg else None,
        counts={
            "transaction_types": len(cfg.transaction_types) if cfg else 0,
            "outcome_categories": len(CANONICAL) + (len(cfg.outcomes.custom_labels) if cfg else 0),
            "cost_drivers": len(cfg.cost_drivers) if cfg else 0,
            "value_rules": len(cfg.value_rules) if cfg else 0,
        },
    )


def _info(row: ConfigRow, live: int | None) -> VersionInfo:
    return VersionInfo(
        version=row.version,
        status=row.status,
        effective_from=row.effective_from,
        hash=row.resolved_hash,
        author=row.author,
        change_note=row.change_note,
        rolled_back_from=row.rolled_back_from,
        created_at=row.created_at,
        live=row.version == live,
    )


def _require(source: store.DbSource, industry: str) -> None:
    if not source.all_versions(industry) or industry.startswith("_"):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"unknown industry {industry!r}")


@router.get("", response_model=list[ConfigSummary])
def list_configs(session: SessionDep) -> list[ConfigSummary]:
    """Every industry in the store, with what its live version defines.

    The industry select, transaction types, outcome labels, currency and locale in
    the UI all come from here."""
    source = store.DbSource(session, include_drafts=True)
    return [_summary(source, name) for name in source.industries()]


@router.post("", response_model=VersionInfo, status_code=status.HTTP_201_CREATED)
def create_config(body: NewConfig, session: SessionDep) -> VersionInfo:
    """Validate YAML and save it as a draft: a new industry, or the next version of one."""
    row = store.create_draft(
        session, body.name, body.yaml, author=body.author, change_note=body.change_note
    )
    return _info(row, None)


@router.get("/{industry}/versions", response_model=list[VersionInfo])
def versions(industry: str, session: SessionDep) -> list[VersionInfo]:
    source = store.DbSource(session, include_drafts=True)
    _require(source, industry)
    live = store.live_version(source.published(industry))
    rows = source.all_versions(industry)
    out: list[VersionInfo] = []
    before: tuple[dict[str, Any], tuple[str, ...]] | None = None
    for r in rows:
        rc = source.resolve(industry, r.version)
        info = _info(r, live.version if live else None)
        info.summary = versions_svc.summary(r.yaml, r.version, r.change_note)
        info.price_changes = [
            PriceChangeOut(**vars(c))
            for c in versions_svc.price_changes(
                before[0] if before else None, rc.resolved, before[1] if before else (), rc.lineage
            )
        ]
        out.append(info)
        before = (rc.resolved, rc.lineage)
    return list(reversed(out))


@router.get("/{industry}/diff", response_model=ConfigDiff)
def diff(industry: str, session: SessionDep, a: int = Query(), b: int = Query()) -> ConfigDiff:
    source = store.DbSource(session, include_drafts=True)
    _require(source, industry)
    ra, rb = source.resolve(industry, a), source.resolve(industry, b)
    return ConfigDiff(
        industry=industry,
        a=a,
        b=b,
        text=text_diff(ra.text, rb.text, a_name=f"{industry}/v{a}", b_name=f"{industry}/v{b}"),
        changes=[
            DiffChange(
                path=c.path,
                kind=c.kind,
                old=None if c.kind == "added" else c.old,
                new=None if c.kind == "removed" else c.new,
            )
            for c in resolved_diff(ra.resolved, rb.resolved)
        ],
    )


@router.get("/{industry}/value-rules", response_model=list[ValueRuleUsage])
def value_rule_usage(
    industry: str,
    session: SessionDep,
    date_from: Annotated[date | None, Query(alias="from")] = None,
    date_to: Annotated[date | None, Query(alias="to")] = None,
) -> list[ValueRuleUsage]:
    """The live version's value rules, each with how many closed transactions in the
    window it priced. Moving one constant by d moves net return by exactly count x d,
    so a slider can show the impact without re-scoring (the full preview is for publish)."""
    source = store.DbSource(session)
    _require(source, industry)
    live = store.live_version(source.published(industry))
    if live is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"{industry} has no live version")
    f = Filters(industry=industry, date_from=date_from, date_to=date_to)
    used = {
        rid: (int(n), float(v or 0.0))
        for rid, n, v in session.execute(
            f.apply(
                select(
                    ResultRow.value_rule_id,
                    func.count(ResultRow.id),
                    func.sum(ResultRow.outcome_value),
                )
            )
            .where(ResultRow.status != "open")
            .group_by(ResultRow.value_rule_id)
        )
    }
    return [
        ValueRuleUsage(
            id=vr.id or "",
            type=vr.type,
            outcome=vr.outcome,
            channel=vr.channel,
            journey=vr.journey,
            modality=vr.modality,
            value=vr.value,
            constant=not isinstance(vr.value, str),
            count=used.get(vr.id, (0, 0.0))[0],
            total=used.get(vr.id, (0, 0.0))[1],
        )
        for vr in live.config.value_rules
    ]


@router.get("/{industry}/{version}", response_model=VersionDetail)
def version_detail(industry: str, version: int, session: SessionDep) -> VersionDetail:
    source = store.DbSource(session, include_drafts=True)
    _require(source, industry)
    row = source.row(industry, version)
    rc = source.resolve(industry, version)
    live = store.live_version(source.published(industry))
    info = _info(row, live.version if live else None)
    return VersionDetail(
        **info.model_dump(),
        industry=industry,
        yaml=row.yaml,
        resolved=rc.resolved,
        lineage=list(rc.lineage),
        inherited_drivers=versions_svc.inherited_drivers(
            parse_document(industry, row.yaml).data, rc.resolved
        ),
    )


def _rescore_from(session: SessionDep, row: ConfigRow) -> int:
    f = Filters(industry=row.name, date_from=row.effective_from)
    keys = [
        (t, x)
        for t, x in session.execute(f.apply(select(ResultRow.tenant, ResultRow.transaction_id)))
    ]
    scoring.rescore(session, keys, trigger="publish")
    return len(keys)


@router.post("/{industry}/publish", response_model=VersionInfo)
def publish(industry: str, body: PublishRequest, session: SessionDep) -> VersionInfo:
    """Publish a draft. It applies to transactions from its effective date on; with
    `rescore`, stored transactions from that date are re-priced now (history kept)."""
    row = store.publish(
        session, industry, body.version, author=body.author, change_note=body.change_note
    )
    info = _info(row, None)
    if body.rescore:
        info.rescored = _rescore_from(session, row)
    return info


@router.post("/{industry}/preview", response_model=ImpactOut)
def preview(industry: str, body: PreviewRequest, session: SessionDep) -> ImpactOut:
    """Re-score stored transactions with a draft (YAML or a saved draft version) and
    return the impact against the live results. Nothing is saved."""
    source = store.DbSource(session, include_drafts=True)
    _require(source, industry)
    draft = preview_svc.draft_config(session, industry, text=body.yaml, version=body.version)
    impact = preview_svc.preview(session, industry, draft, body.date_from, body.date_to)
    return ImpactOut(
        industry=industry,
        draft_version=impact.draft_version,
        date_from=impact.date_from,
        date_to=impact.date_to,
        current=totals_out(impact.current),
        draft=totals_out(impact.draft),
        changed=impact.changed,
        by_outcome=[
            OutcomeImpactOut(
                outcome=o.outcome, current=totals_out(o.current), draft=totals_out(o.draft)
            )
            for o in impact.by_outcome
        ],
    )


@router.post(
    "/{industry}/rollback", response_model=VersionInfo, status_code=status.HTTP_201_CREATED
)
def rollback(
    industry: str, session: SessionDep, to: int = Query(), body: RollbackRequest | None = None
) -> VersionInfo:
    """Publish an earlier version again, as a new version. History is append-only."""
    body = body or RollbackRequest()
    row = store.rollback(session, industry, to, author=body.author, change_note=body.change_note)
    info = _info(row, None)
    if body.rescore:
        info.rescored = _rescore_from(session, row)
    return info
