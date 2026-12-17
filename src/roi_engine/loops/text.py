"""Text loop detection for conversations: a user asking the same thing again.

The `embedding` method compares user turns pairwise and takes the highest
similarity. Phase 4 plugs in sentence-transformers; until then (and whenever the
model cannot load) the similarity is difflib's ratio on normalised text.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable, Sequence
from functools import lru_cache

from roi_engine.loops.base import NO_LOOP, LoopSignals

Similarity = Callable[[str, str], float]
MAX_TURNS = 50
_NON_WORD = re.compile(r"[^\w\s]")
_SPACE = re.compile(r"\s+")


def normalise(text: str) -> str:
    return _SPACE.sub(" ", _NON_WORD.sub(" ", text.lower())).strip()


@lru_cache(maxsize=65536)
def difflib_similarity(a: str, b: str) -> float:
    """Similarity in 0..1 of two normalised strings. Cached: synthetic turns repeat a lot."""
    if a == b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def text_loops(
    turns: Sequence[object], threshold: float, similarity: Similarity = difflib_similarity
) -> LoopSignals:
    window = list(enumerate(turns))[-MAX_TURNS:]
    items = [(i, normalise(str(t))) for i, t in window if t is not None and str(t).strip()]
    if len(items) < 2:
        return NO_LOOP
    best = 0.0
    repeats = 0
    start: int | None = None
    for j in range(1, len(items)):
        top = max(similarity(items[i][1], items[j][1]) for i in range(j))
        best = max(best, top)
        if top >= threshold:
            repeats += 1
            if start is None:
                start = items[j][0]
    return LoopSignals(loop_score=round(best, 6), step_repeats=repeats, loop_start=start)
