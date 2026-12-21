"""Outcome classification, as a cascade: rules, then the classifier, then the LLM
judge for the uncertain band, then a person.

1. Rules run in config order; the first match decides.
2. A matched rule with `verify_with_ml`, or text that no rule matched, goes to the
   configured classifier, which decides between success and wrong. A calibrated
   classifier says whether its score cleared its thresholds (`decided`); one without
   thresholds is held to `review_threshold` instead.
3. In the band between the thresholds, the judge is asked. When it agrees with the
   classifier's leaning, it decides; when they disagree, or there is no judge (no
   API key), the result needs review and the best guess stands as provisional.
4. If the classifier cannot decide (it abstains), a matched rule's outcome stands as
   provisional, and an unmatched transaction takes `classification.fallback` with
   needs_review.

Every transaction therefore leaves here with an outcome.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from roi_engine.compiled import CompiledConfig
from roi_engine.config.schema import IndustryConfig
from roi_engine.models import Classification, Guard, Method, ModelStamp, Outcome, Verdict


@dataclass(slots=True, frozen=True)
class Prediction:
    outcome: Literal[Outcome.SUCCESS, Outcome.WRONG]
    """The leaning: which side of 0.5 the probability of wrong falls."""
    confidence: float
    reason: str
    decided: bool | None = None
    """True: the score cleared the classifier's thresholds. False: it is in the
    uncertain band. None: a classifier without thresholds (`review_threshold` applies)."""
    p_wrong: float | None = None
    model: ModelStamp | None = None
    guard: Guard | None = None
    """When the guard blocked an automatic call: which line, and how the text alone reads."""


class Judge(Protocol):
    """Reads one request and reply against the journey's policy and says success or
    wrong. Returns None when it cannot be asked (no key, over its spend cap)."""

    def __call__(
        self, request: str | None, reply: str, ctx: Mapping[str, Any], cc: CompiledConfig
    ) -> Verdict | None: ...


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


def request_of_signal(ctx: Mapping[str, Any], field: str | None) -> str | None:
    """The request a reply answers, from the named signal (a list gives its first item)."""
    raw = ctx.get(field) if field else None
    if isinstance(raw, list):
        raw = raw[0] if raw else None
    return raw if isinstance(raw, str) and raw.strip() else None


def request_of(ctx: Mapping[str, Any], cc: CompiledConfig) -> str | None:
    """The request, from `classification.ml.features.request`."""
    return request_of_signal(ctx, cc.cfg.classification.ml.features.request)


@dataclass(slots=True, frozen=True)
class Exchange:
    """What a person asked and what came back, as everything that reads them sees it:
    the classifier, the judge, Review and the receipt."""

    request: str | None
    """The message the reply answers: the first item of the request signal."""
    reply: str | None
    context: list[str]
    """The person's other messages, in order, shown for context only."""


def exchange_of(signals: Mapping[str, Any], cfg: IndustryConfig) -> Exchange:
    """The request, the reply and the other messages, by the config's field names. The
    request comes from `classification.ml.features.request` (or, when a config names
    none, the loop detection's source), read by the same function the classifier uses."""
    field = cfg.classification.ml.features.request
    ld = cfg.signals.loop_detection
    if field is None and ld is not None and ld.method == "embedding":
        field = ld.source
    raw = signals.get(field) if field else None
    others = raw[1:] if isinstance(raw, list) else []
    reply = signals.get(cfg.signals.ml_text) if cfg.signals.ml_text else None
    return Exchange(
        request=request_of_signal(signals, field),
        reply=str(reply) if isinstance(reply, str) and reply.strip() else None,
        context=[str(t) for t in others if isinstance(t, str) and t.strip()],
    )


def _from_prediction(
    p: Prediction,
    cc: CompiledConfig,
    rule_id: str | None,
    ctx: Mapping[str, Any],
    text: str,
    judge: Judge | None,
) -> Classification:
    if p.decided is None:  # no thresholds: the review threshold decides
        threshold = cc.cfg.classification.ml.review_threshold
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
            model=p.model,
            p_wrong=p.p_wrong,
            guard=p.guard,
        )
    if p.decided:
        return Classification(
            outcome=p.outcome,
            custom_label=None,
            method=Method.ML,
            confidence=p.confidence,
            needs_review=False,
            provisional=False,
            rule_id=rule_id,
            reason=p.reason,
            model=p.model,
            p_wrong=p.p_wrong,
            guard=p.guard,
        )
    verdict = judge(request_of(ctx, cc), text, ctx, cc) if judge is not None else None
    if verdict is None:
        # two different waits: a config version without a judge waits for a person
        # whatever the budget; one with a judge waits until the judge answers
        why = (
            "this config version has no judge, so it waits for a person"
            if cc.cfg.classification.ml.judge is None
            else "the judge has not answered it yet"
        )
        return Classification(
            outcome=p.outcome,
            custom_label=None,
            method=Method.ML,
            confidence=p.confidence,
            needs_review=True,
            provisional=True,
            rule_id=rule_id,
            reason=f"{p.reason}; it is in the uncertain band and {why}",
            model=p.model,
            p_wrong=p.p_wrong,
            guard=p.guard,
        )
    agree = verdict.outcome == p.outcome
    return Classification(
        outcome=verdict.outcome,
        custom_label=None,
        method=Method.JUDGE,
        confidence=verdict.confidence,
        needs_review=not agree,
        provisional=not agree,
        rule_id=rule_id,
        reason=(
            f"the judge reads the reply as {verdict.outcome.value}: {verdict.reason}"
            if agree
            else f"the judge ({verdict.outcome.value}) and the classifier "
            f"({p.outcome.value}) disagree: {verdict.reason}"
        ),
        verdict=verdict,
        model=p.model,
        p_wrong=p.p_wrong,
        guard=p.guard,
    )


def reaches_classifier(ctx: Mapping[str, Any], cc: CompiledConfig) -> bool:
    """Whether classification would ask the classifier: the first matching rule has
    `verify_with_ml`, or no rule matches and there is text."""
    for cr in cc.rules:
        if cr.predicate(ctx):
            return cr.rule.verify_with_ml
    return ml_text_of(ctx, cc) is not None


def classify(
    ctx: Mapping[str, Any],
    cc: CompiledConfig,
    classifier: Classifier,
    judge: Judge | None = None,
) -> Classification:
    cfg = cc.cfg
    text = ml_text_of(ctx, cc)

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
        if prediction is not None and text is not None:
            return _from_prediction(prediction, cc, cr.rule.id, ctx, text, judge)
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
            return _from_prediction(prediction, cc, None, ctx, text, judge)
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
