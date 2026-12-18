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

from sqlalchemy.orm import Session

from roi_api.services.judge import CachedJudge, from_settings
from roi_api.settings import get_settings
from roi_engine.classify import AbstainingClassifier, Classifier
from roi_engine.loops import Similarity
from roi_engine.loops.embedding import load_similarity
from roi_engine.ml.model import load


@lru_cache(maxsize=1)
def similarity() -> Similarity:
    return load_similarity()


@lru_cache(maxsize=1)
def judge() -> CachedJudge:
    """The LLM judge for the uncertain band, from its cached answers only: the API and
    the seed never call a model (scripts/judge_day.py fills the cache)."""
    settings = get_settings()
    return from_settings(settings.models_dir, settings.judge_cache)


@lru_cache(maxsize=1)
def classifier() -> Classifier:
    encode = getattr(similarity(), "vectors", None)
    model = load(get_settings().models_dir, encode)
    return model if model is not None and model.usable() else AbstainingClassifier()


def _exact(test: dict[str, Any]) -> dict[str, Any] | None:
    """The test split's exact interval for automatic wrong-call precision at the share."""
    e = test.get("precision_wrong_exact")
    if not e or not e.get("interval"):
        return None
    tp, fp = e["true_positives"], e["false_positives"]
    return {
        "value": tp / (tp + fp) if tp + fp else None,
        "low": e["interval"][0],
        "high": e["interval"][1],
    }


def metrics() -> dict[str, Any]:
    path = get_settings().models_dir / "metrics.json"
    if not path.exists():
        return {}
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def _read(name: str) -> dict[str, Any]:
    path = get_settings().models_dir / name
    if not path.exists():
        return {}
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def classifier_eval(industry: str) -> dict[str, Any] | None:
    """The classifier's held-out evaluation for one industry, with the judge's, shaped
    for the API (`ClassifierEval`)."""
    report = _read("classifier_metrics.json")
    test = report.get("test", {}).get(industry)
    cal = report.get("calibration", {}).get(industry)
    if not test or not cal:
        return None
    intervals = test.get("intervals", {})
    cascade = test["cascade"]

    def figure(name: str, value: float | None) -> dict[str, float | None]:
        lohi = intervals.get(name) or (None, None)
        return {"value": value, "low": lohi[0], "high": lohi[1]}

    out: dict[str, Any] = {
        "version": report["version"],
        "chosen": report["chosen"],
        "examples": test["examples"],
        "templates": test["templates"],
        "calibration": cal["calibration"],
        "lo": cal["lo"],
        "hi": cal["hi"],
        "pr_auc": figure("pr_auc", test["pr_auc"]),
        "brier": figure("brier", test["brier"]),
        "precision_wrong": figure("precision_wrong", cascade["precision_wrong"]),
        "recall_wrong": figure("recall_wrong", cascade["recall_wrong"]),
        "automatic": figure("automatic", cascade["automatic"]),
        "misattributed_per_1000": figure(
            "misattributed_per_1000", cascade["misattributed_per_1000"]
        ),
        "currency": test["currency"],
        "expected_wrong_share": test.get("expected_wrong_share"),
        "roc_auc": figure("roc_auc", test["roc_auc"]) if "roc_auc" in test else None,
        "automatic_wrong": cal.get("automatic_wrong", True),
        "precision_exact": _exact(test),
    }
    judged = _read("judge_metrics.json").get("industries", {}).get(industry)
    if judged and "cascade" in judged:  # the judge and the classifier both evaluated
        out["judge"] = {
            "model": judged["model"],
            "f1_wrong": judged["judge"]["wrong"]["f1"],
            "agreement_in_band": judged["agreement_in_band"],
            "automatic_with_judge": judged["cascade"]["automatic"],
            "accuracy_with_judge": judged["cascade"]["accuracy"],
            "review_share": judged["cascade"]["review"],
            "cost_per_call": judged["cost"]["per_call"],
            "currency": judged["cost"]["currency"],
        }
    return out


DRIFT = 0.02
"""Two points: an assumption further than this outside the estimate's interval is flagged."""


def prior_by_month(session: Session, industry: str) -> list[dict[str, Any]]:
    """Each month's wrong share, estimated by EM from the p' of every reply the
    classifier read (each un-shifted with the prior its config version assumed), next
    to the share the latest version that month assumes."""
    from collections import defaultdict

    from sqlalchemy import select

    from roi_api.db.tables import ResultRow
    from roi_api.services.configs import DbSource
    from roi_engine.ml.model import estimate_prior, prior_interval, unshift

    rows = session.execute(
        select(ResultRow.month, ResultRow.config_version, ResultRow.p_wrong).where(
            ResultRow.is_current,
            ResultRow.industry == industry,
            ResultRow.p_wrong.is_not(None),
        )
    ).all()
    source = DbSource(session)
    priors: dict[int, float | None] = {}
    clean: dict[str, list[float]] = defaultdict(list)
    latest: dict[str, int] = {}
    for month, version, p in rows:
        if version not in priors:
            priors[version] = source.resolve(
                industry, version
            ).config.classification.ml.expected_wrong_share
        clean[month].append(float(unshift(p, priors[version])))
        latest[month] = max(latest.get(month, version), version)
    out = []
    for month in sorted(clean):
        assumed = priors[latest[month]]
        est = estimate_prior(clean[month], start=assumed or 0.5)
        iv = prior_interval(clean[month], est) if est is not None else None
        # flagged only when the estimate's whole interval is more than 2 points away
        differs = (
            assumed is not None
            and iv is not None
            and (assumed < iv[0] - DRIFT or assumed > iv[1] + DRIFT)
        )
        out.append(
            {
                "month": month,
                "replies": len(clean[month]),
                "assumed": assumed,
                "estimated": est,
                "low": iv[0] if iv else None,
                "high": iv[1] if iv else None,
                "differs": differs,
            }
        )
    return out
