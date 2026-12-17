"""Loop detection. The method and the source signal come from `signals.loop_detection`."""

from roi_engine.loops.base import LoopSignals
from roi_engine.loops.sequence import sequence_loops
from roi_engine.loops.text import Similarity, difflib_similarity, text_loops

__all__ = ["LoopSignals", "Similarity", "difflib_similarity", "sequence_loops", "text_loops"]
