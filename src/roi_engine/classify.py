"""Outcome classification: ordered rules, then the ML hook, then the fallback.

1. Rules run in config order; the first match decides.
2. A matched rule with `verify_with_ml`, or text that no rule matched, goes to the
   configured classifier, which decides between success and wrong.
3. Below `review_threshold` the ML best guess stands as a provisional outcome and
   the result needs review.
4. If the classifier cannot decide (it abstains, which the stub always does until
   the trained classifier exists), a matched rule's outcome stands as provisional,
   and an unmatched transaction takes `classification.fallback` with needs_review.

Every transaction therefore leaves here with an outcome.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from roi_engine.compiled import CompiledConfig
from roi_engine.models import Classification, Method, Outcome


@dataclass(slots=True, frozen=True)
class Prediction:
    outcome: Literal[Outcome.SUCCESS, Outcome.WRONG]
    confidence: float
    reason: str


class Classifier(Protocol):
    """Decides success vs wrong from text. Returns None to abstain.

    A classifier may also have `prepare(items)`, taking (text, ctx) pairs: the
    pipeline calls it once per batch, before any `predict`, so a model can score
    every text in one call instead of one at a time."""

    def predict(self, text: str, ctx: Mapping[str, Any]) -> Prediction | None: ...


def ml_text_of(ctx: Mapping[str, Any], cc: CompiledConfig) -> str | None:
    """The text the classifier reads, from the field named in `signals.ml_text`."""
    field = cc.cfg.signals.ml_text
    raw = ctx.get(field) if field else None
    return raw if isinstance(raw, str) and raw.strip() else None


class AbstainingClassifier:
    """The stand-in until a trained classifier exists: it never decides."""

    def predict(self, text: str, ctx: Mapping[str, Any]) -> Prediction | None:
        return None


def _from_prediction(p: Prediction, threshold: float, rule_id: str | None) -> Classification:
    confident = p.confidence >= threshold
    return Classification(
        outcome=p.outcome,
        custom_label=None,
        method=Method.ML,
        confidence=p.confidence,
        needs_review=not confident,
        provisional=not confident,
        rule_id=rule_id,
        reason=p.reason if confident else f"{p.reason} (confidence below {threshold:g})",
    )


def classify(ctx: Mapping[str, Any], cc: CompiledConfig, classifier: Classifier) -> Classification:
    cfg = cc.cfg
    text = ml_text_of(ctx, cc)
    threshold = cfg.classification.ml.review_threshold

    for cr in cc.rules:
        if not cr.predicate(ctx):
            continue
        if not cr.rule.verify_with_ml:
            return Classification(
                outcome=cr.outcome,
                custom_label=cr.custom_label,
                method=Method.RULE,
                confidence=1.0,
                needs_review=False,
                provisional=False,
                rule_id=cr.rule.id,
                reason=cr.reason,
            )
        prediction = classifier.predict(text, ctx) if text is not None else None
        if prediction is not None:
            return _from_prediction(prediction, threshold, cr.rule.id)
        return Classification(
            outcome=cr.outcome,
            custom_label=cr.custom_label,
            method=Method.RULE,
            confidence=1.0,
            needs_review=False,
            provisional=True,
            rule_id=cr.rule.id,
            reason=f"{cr.reason}; waiting for the classifier to verify it",
        )

    fallback = cfg.classification.fallback
    if text is not None:
        prediction = classifier.predict(text, ctx)
        if prediction is not None:
            return _from_prediction(prediction, threshold, None)
        reason = "no rule matched and no classifier could read the text"
    else:
        reason = "no rule matched and there is no text to classify"
    return Classification(
        outcome=fallback.outcome,
        custom_label=None,
        method=Method.FALLBACK,
        confidence=0.0,
        needs_review=True,
        provisional=True,
        rule_id=None,
        reason=reason,
    )


def human_classification(label: str, reason: str, cc: CompiledConfig) -> Classification:
    """A person's decision (review or a late outcome). It overrides rules and the classifier."""
    cfg = cc.cfg
    custom = label if label in cfg.outcomes.custom_labels else None
    return Classification(
        outcome=cfg.outcome_of(label),
        custom_label=custom,
        method=Method.HUMAN,
        confidence=1.0,
        needs_review=False,
        provisional=False,
        rule_id=None,
        reason=reason,
    )
