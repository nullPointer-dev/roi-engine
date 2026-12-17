from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class LoopSignals:
    loop_score: float
    """0..1. Sequence: share of repeated steps. Text: max similarity between two turns."""
    step_repeats: int
    """How many steps or turns repeat an earlier one."""
    loop_start: int | None
    """Index of the first repeat, or None. Turns or steps from here on are waste."""


NO_LOOP = LoopSignals(loop_score=0.0, step_repeats=0, loop_start=None)
