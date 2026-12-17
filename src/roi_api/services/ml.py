"""The ML pieces the API scores with, loaded once per process.

Loop similarity: MiniLM embeddings when they load, else difflib (EMBEDDINGS=off
forces difflib, which the tests use).
"""

from __future__ import annotations

from functools import lru_cache

from roi_engine.loops import Similarity
from roi_engine.loops.embedding import load_similarity


@lru_cache(maxsize=1)
def similarity() -> Similarity:
    return load_similarity()
