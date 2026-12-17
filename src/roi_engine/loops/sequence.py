"""`sequence` loop detection, for processes without text: the same step or state
coming back in the event sequence (work sent back to a queue it already visited)."""

from __future__ import annotations

import json
from collections.abc import Sequence

from roi_engine.loops.base import NO_LOOP, LoopSignals


def _key(step: object) -> str:
    if isinstance(step, str):
        return step
    return json.dumps(step, sort_keys=True, default=str)


def sequence_loops(steps: Sequence[object]) -> LoopSignals:
    """loop_score = repeated steps / all steps; loop_start = index of the first repeat."""
    if not steps:
        return NO_LOOP
    seen: set[str] = set()
    repeats = 0
    start: int | None = None
    for i, step in enumerate(steps):
        k = _key(step)
        if k in seen:
            repeats += 1
            if start is None:
                start = i
        seen.add(k)
    return LoopSignals(loop_score=repeats / len(steps), step_repeats=repeats, loop_start=start)
