"""The judge at run time: its budget and status, and "Ask the judge now"."""

from __future__ import annotations

import asyncio
import os

from fastapi import APIRouter, Request

from roi_api.deps import SessionDep
from roi_api.routers.transactions import _receipt
from roi_api.schemas import JudgeNowOut, JudgeStatusOut
from roi_api.services.judge_live import LiveJudge

router = APIRouter(tags=["judge"])

OFF = (
    "live judging is off (JUDGE_LIVE and a key at run time), so it waits for the judge or a person"
)


@router.get("/judge/status", response_model=JudgeStatusOut)
def status(request: Request) -> JudgeStatusOut:
    """Whether the API judges new band items now, and the day's free requests left
    (read from OpenRouter's /key, which is not a model request; cached for a minute).
    The key itself is never returned."""
    worker: LiveJudge | None = request.app.state.judge
    if worker is None:
        return JudgeStatusOut(
            live=False,
            key_set=bool(os.environ.get("OPENROUTER_API_KEY")),
            remaining=None,
            limit=None,
            used=None,
            reserve=0,
            max_per_hour=0,
            sent_last_hour=0,
            failed_last_hour=0,
            pending=0,
            stopped=OFF,
            ask_blocked=OFF,
        )
    s = worker.status()
    return JudgeStatusOut(**{k: getattr(s, k) for k in JudgeStatusOut.model_fields})


@router.post("/transactions/{transaction_id}/judge", response_model=JudgeNowOut)
async def ask_now(
    transaction_id: str, request: Request, session: SessionDep, tenant: str = "default"
) -> JudgeNowOut:
    """One request to the judge for one transaction waiting for review. If the judge is
    off, out of budget, fails or times out, it stays waiting for the judge or a person."""
    worker: LiveJudge | None = request.app.state.judge
    if worker is None:
        return JudgeNowOut(status="waiting", detail=OFF)
    results, why = await asyncio.to_thread(worker.ask_now, tenant, transaction_id)
    if not results:
        return JudgeNowOut(status="waiting", detail=why)
    session.expire_all()
    return JudgeNowOut(status="judged", receipt=_receipt(session, transaction_id, tenant))
