"""The ML pieces the API scores with, loaded once per process.

- Loop similarity: MiniLM embeddings when they load, else difflib (EMBEDDINGS=off
  forces difflib, which the tests use).
- The wrong classifier: one trained model per industry from MODELS_DIR
  (scripts/train.py). An industry without a model abstains, so its rules stand.
- Metrics: the hold-out evaluation from scripts/evaluate.py (metrics.json).
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from roi_api.settings import get_settings
from roi_engine.classify import Classifier
from roi_engine.loops import Similarity
from roi_engine.loops.embedding import load_similarity
from roi_engine.ml.text import load


@lru_cache(maxsize=1)
def similarity() -> Similarity:
    return load_similarity()


@lru_cache(maxsize=1)
def classifier() -> Classifier:
    return load(get_settings().models_dir)


def metrics() -> dict[str, Any]:
    path = get_settings().models_dir / "metrics.json"
    if not path.exists():
        return {}
    data: dict[str, Any] = json.loads(path.read_text())
    return data
