"""Derived signals, computed by the engine for every industry.

duration_s, event_count, idle_closed, step_repeats, loop_score, loop_start.
The loop source is read from the field named in `signals.loop_detection.source`:
the engine never names a signal itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from roi_engine.config.schema import LoopDetection
from roi_engine.loops import LoopSignals, Similarity, difflib_similarity, sequence_loops, text_loops
from roi_engine.loops.base import NO_LOOP
from roi_engine.models import ClosedBy, Event


def loop_sequence(events: Sequence[Event], merged: dict[str, Any], ld: LoopDetection) -> list[Any]:
    """The items loop detection runs over.

    sequence: the source field, step by step in event order (a list in one event
    counts as several steps). embedding: the merged turns.
    """
    if ld.method == "embedding":
        value = merged.get(ld.source)
        if value is None:
            return []
        return list(value) if isinstance(value, list) else [value]
    steps: list[Any] = []
    for e in events:
        v = e.signals.get(ld.source)
        if v is None:
            continue
        steps.extend(v if isinstance(v, list) else [v])
    return steps


def detect_loops(
    items: Sequence[Any], ld: LoopDetection | None, similarity: Similarity = difflib_similarity
) -> LoopSignals:
    if ld is None or not items:
        return NO_LOOP
    if ld.method == "sequence":
        return sequence_loops(items)
    return text_loops(items, ld.threshold, similarity)


def derived_signals(
    events: Sequence[Event], closed_by: ClosedBy | None, loops: LoopSignals
) -> dict[str, Any]:
    return {
        "duration_s": (events[-1].timestamp - events[0].timestamp).total_seconds(),
        "event_count": len(events),
        "idle_closed": closed_by is ClosedBy.IDLE,
        "step_repeats": loops.step_repeats,
        "loop_score": loops.loop_score,
        "loop_start": loops.loop_start,
    }
