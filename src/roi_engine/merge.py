"""Merging the signals of a multi-step transaction's events.

Each signal merges by the policy named in `signals.merge`. Unlisted signals take a
default from their type: numbers sum (counters such as tokens or minutes), lists
concatenate (turns), anything else keeps the last value (status fields).
Events are merged in time order, with event_id as the tie-break, so the result
does not depend on arrival order.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from roi_engine.models import Event

MergePolicy = str  # "sum" | "last" | "concat", validated by the config schema


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def default_policy(value: object) -> MergePolicy:
    if _is_number(value):
        return "sum"
    if isinstance(value, list):
        return "concat"
    return "last"


def sort_events(events: Sequence[Event]) -> list[Event]:
    return sorted(events, key=lambda e: (e.timestamp, e.event_id))


def merge_signals(events: Sequence[Event], policies: Mapping[str, MergePolicy]) -> dict[str, Any]:
    """Merge the signals of already time-ordered events."""
    out: dict[str, Any] = {}
    for event in events:
        for key, value in event.signals.items():
            if value is None:
                continue
            policy = policies.get(key) or default_policy(out.get(key, value))
            if key not in out:
                out[key] = (
                    list(value)
                    if policy == "concat" and isinstance(value, list)
                    else ([value] if policy == "concat" else value)
                )
                continue
            current = out[key]
            if policy == "sum" and _is_number(current) and _is_number(value):
                out[key] = current + value
            elif policy == "concat":
                base = current if isinstance(current, list) else [current]
                out[key] = base + (list(value) if isinstance(value, list) else [value])
            else:  # last, or a sum over a non-number (keep the latest rather than fail)
                out[key] = value
    return out
