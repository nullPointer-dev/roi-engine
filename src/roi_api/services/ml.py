"""The ML pieces the API scores with, loaded once per process.

- Loop similarity: MiniLM embeddings when they load, else difflib (EMBEDDINGS=off
  forces difflib, which the tests use).
- The wrong classifier: the shared model in MODELS_DIR (scripts/train.py), reading
  embeddings through the loop similarity's cache. Without a model, or without
  embeddings for a model that needs them, it abstains, so rules stand.
- Metrics: the hold-out evaluation from scripts/evaluate.py (metrics.json).
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from roi_api.services.judge import OpenRouterJudge, from_env
from roi_api.settings import get_settings
from roi_engine.classify import AbstainingClassifier, Classifier
from roi_engine.loops import Similarity
from roi_engine.loops.embedding import load_similarity
from roi_engine.ml.model import load


@lru_cache(maxsize=1)
def similarity() -> Similarity:
    return load_similarity()


@lru_cache(maxsize=1)
def judge() -> OpenRouterJudge:
    """The LLM judge for the uncertain band: cached answers always, calls with a key."""
    settings = get_settings()
    return from_env(settings.models_dir, settings.judge_cache)


@lru_cache(maxsize=1)
def classifier() -> Classifier:
    encode = getattr(similarity(), "vectors", None)
    model = load(get_settings().models_dir, encode)
    return model if model is not None and model.usable() else AbstainingClassifier()


def metrics() -> dict[str, Any]:
    path = get_settings().models_dir / "metrics.json"
    if not path.exists():
        return {}
    data: dict[str, Any] = json.loads(path.read_text())
    return data
