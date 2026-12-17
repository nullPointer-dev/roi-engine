"""When a transaction is complete.

Closed by a terminal event (`lifecycle.terminal_when`, tested against each event
on its own), or by sitting idle for `lifecycle.close_after_idle`, which also sets
the derived signal `idle_closed`. That is how an unanswered request becomes
no_answer in any industry. Otherwise the transaction is open and is re-scored on
every new event.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from roi_engine.dsl import Predicate
from roi_engine.models import ClosedBy, Event, State


def event_context(event: Event) -> dict[str, Any]:
    ctx = dict(event.signals)
    ctx.update(
        tenant=event.tenant,
        industry=event.industry,
        modality=event.modality,
        transaction_type=event.transaction_type,
        journey=event.journey,
        channel=event.channel,
        team=event.team,
    )
    return ctx


def lifecycle_state(
    events: Sequence[Event], terminal: Predicate | None, idle_seconds: int | None, now: datetime
) -> tuple[State, ClosedBy | None]:
    if terminal is not None and any(terminal(event_context(e)) for e in events):
        return State.CLOSED, ClosedBy.TERMINAL
    if idle_seconds is not None and (now - events[-1].timestamp).total_seconds() >= idle_seconds:
        return State.CLOSED, ClosedBy.IDLE
    return State.OPEN, None
