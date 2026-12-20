"""Live mode over server-sent events: GET /stream?industry=."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse

from roi_api.services.live import Hub, NoSimulationError

router = APIRouter(tags=["live"])


def _event(name: str, data: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


@router.get("/stream", response_class=StreamingResponse)
async def stream(
    request: Request,
    industry: str,
    limit: Annotated[
        int | None,
        Query(ge=1, description="Close after this many transactions (scripts and tests)."),
    ] = None,
) -> StreamingResponse:
    """The industry's live transactions as they are scored, from one simulator shared by
    every viewer (started by the first, stopped two minutes after the last leaves).

    Events: `hello` once (the industry and the rate), `transaction` per scored
    transaction (id, time, outcome, status, cost to serve, net return, ROI), `update`
    when one is re-scored (the judge decided it, live), and `heartbeat` when nothing
    else was sent for a while. `retry` asks the browser to
    reconnect after 3 s if the connection drops."""
    hub: Hub = request.app.state.live
    beat: float = request.app.state.live_heartbeat
    try:
        queue = await hub.subscribe(industry)
    except NoSimulationError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from None

    async def events() -> AsyncIterator[str]:
        sent = 0
        try:
            yield "retry: 3000\n\n"
            yield _event(
                "hello",
                {
                    "industry": industry,
                    "rate": hub.rate,
                    # the demo clock's day, when live transactions are stamped on it
                    "demo_day": hub.demo_day.isoformat() if hub.demo_day else None,
                },
            )
            while limit is None or sent < limit:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=beat)
                except TimeoutError:
                    yield _event("heartbeat", {})
                    continue
                # the dict is shared by every viewer: read it, never change it
                kind = str(item.get("_event", "transaction"))
                yield _event(kind, {k: v for k, v in item.items() if k != "_event"})
                if kind == "transaction":
                    sent += 1
        finally:
            hub.unsubscribe(industry, queue)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        # no caching, and no buffering by a proxy in front (nginx reads this header)
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
