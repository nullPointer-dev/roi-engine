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
    # the point estimate at the same share as the interval: the calls' hit rates on the
    # wrong and the correct replies, mixed at the expected share
    prior = test.get("expected_wrong_share")
    hit = tp / e["wrong"] if e.get("wrong") else 0.0
    false = fp / e["success"] if e.get("success") else 0.0
    if prior is None:
        value = tp / (tp + fp) if tp + fp else None
    else:
        num, den = prior * hit, prior * hit + (1 - prior) * false
        value = num / den if den else None
    return {
        "value": value,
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
        "misattributed_with_band_per_1000": (
            {"value": cascade["misattributed_with_band_per_1000"], "low": None, "high": None}
            if cascade.get("misattributed_with_band_per_1000") is not None
            else None
        ),
        "currency": test["currency"],
        "expected_wrong_share": test.get("expected_wrong_share"),
        "roc_auc": figure("roc_auc", test["roc_auc"]) if "roc_auc" in test else None,
        "automatic_wrong": cal.get("automatic_wrong", True),
        "nested": _nested(cal),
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
    classifier read, next to the share the model assumes. Every p' was shifted with the
    model's own prior (the training config's expected_wrong_share, recorded in its
    report), whatever config version priced the transaction, so that is the prior
    undone here and the one shown as assumed."""
    from collections import defaultdict

    from sqlalchemy import select

    from roi_api.db.tables import ResultRow
    from roi_engine.ml.model import estimate_prior, prior_interval, unshift

    cal = _read("classifier_metrics.json").get("calibration", {}).get(industry, {})
    assumed = cal.get("expected_wrong_share")
    # where EM missed the simulator's true share by more than DRIFT in the held-out
    # evaluation, its estimate is shown without the warning (docs/ml.md)
    em = _read("metrics.json").get(industry, {}).get("checks", {}).get("em", {})
    checked = not em.get("misses", False)
    rows = session.execute(
        select(ResultRow.month, ResultRow.p_wrong).where(
            ResultRow.is_current,
            ResultRow.industry == industry,
            ResultRow.p_wrong.is_not(None),
        )
    ).all()
    clean: dict[str, list[float]] = defaultdict(list)
    for month, p in rows:
        clean[month].append(float(unshift(p, assumed)))
    out = []
    for month in sorted(clean):
        est = estimate_prior(clean[month], start=assumed or 0.5)
        iv = prior_interval(clean[month], est) if est is not None else None
        # flagged only when the estimate's whole interval is more than 2 points away
        differs = (
            checked
            and assumed is not None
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
                "checked": checked,
            }
        )
    return out


def _nested(cal: dict[str, Any]) -> dict[str, Any] | None:
    """The chosen model's nested precision check for one industry, if the report has
    it, and whether automatic wrong calls are on."""
    n = cal.get("nested")
    if not n:
        return None
    return {
        "precision": n.get("precision"),
        "recall": n.get("recall"),
        "calls": n.get("calls", 0),
        "right_calls": n.get("right_calls", 0),
        "min_precision": n.get("min_precision", 0.8),
        "on": cal.get("automatic_wrong_switch", "on") == "on",
    }
