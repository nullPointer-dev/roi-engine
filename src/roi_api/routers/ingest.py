"""Ingestion: single events, batches, and JSONL or CSV uploads."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Body, HTTPException, UploadFile, status

from roi_api.deps import SessionDep
from roi_api.schemas import IngestResponse, RejectedEvent, ResultBrief
from roi_api.services import parsing, scoring
from roi_engine.models import Event, Result

router = APIRouter(prefix="/transactions", tags=["ingestion"])
MAX_BATCH = 10_000


def brief(r: Result) -> ResultBrief:
    return ResultBrief(
        transaction_id=r.transaction_id,
        industry=r.industry,
        outcome=r.outcome.value,
        custom_label=r.custom_label,
        status=r.status.value,
        method=r.method.value,
        cost_to_serve=r.cost_to_serve,
        outcome_value=r.outcome_value,
        net_value=r.net_value,
        roi=r.roi,
        config_version=r.config_version,
    )


def _response(
    summary: scoring.IngestSummary, extra: list[scoring.Rejected] | None = None
) -> IngestResponse:
    rejected = [*(extra or []), *summary.rejected]
    return IngestResponse(
        accepted=summary.accepted,
        duplicates=summary.duplicates,
        transactions=summary.transactions,
        rejected=[
            RejectedEvent(event_id=r.event_id, reason=r.reason, line=r.line) for r in rejected
        ],
        results=[brief(r) for r in summary.results[:100]],
    )


@router.post("", response_model=IngestResponse, status_code=status.HTTP_202_ACCEPTED)
def ingest_one(event: Event, session: SessionDep) -> IngestResponse:
    """Ingest one event. Its transaction is re-scored from all of its events."""
    return _response(scoring.ingest(session, [event]))


@router.post("/batch", response_model=IngestResponse, status_code=status.HTTP_202_ACCEPTED)
def ingest_batch(session: SessionDep, events: Annotated[list[Event], Body()]) -> IngestResponse:
    if len(events) > MAX_BATCH:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE, f"at most {MAX_BATCH} events per batch"
        )
    return _response(scoring.ingest(session, events))


@router.post("/upload", response_model=IngestResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload(file: UploadFile, session: SessionDep) -> IngestResponse:
    """Upload events as JSON lines (.jsonl) or CSV (.csv). Bad lines are reported, not fatal."""
    text = (await file.read()).decode("utf-8-sig")
    name = (file.filename or "").lower()
    is_csv = name.endswith(".csv") or (file.content_type or "").endswith("csv")
    events, rejected = parsing.parse_csv(text) if is_csv else parsing.parse_jsonl(text)
    return _response(scoring.ingest(session, events), rejected)
