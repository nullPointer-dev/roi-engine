"""Evaluation of the whole classification chain (rules, loop detection, the classifier)
against true outcomes: accuracy, macro F1, per-class precision, recall and F1, and the
confusion matrix (rows true, columns decided). Pure Python, so it needs no ML extra."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import Any

from roi_engine.models import Outcome

CLASSES = [o.value for o in Outcome]


def _ratio(a: float, b: float) -> float:
    return a / b if b else 0.0


def evaluate(
    truth: Mapping[str, str], decided: Mapping[str, str], methods: Mapping[str, str]
) -> dict[str, Any]:
    """`truth` and `decided` map a transaction id to a canonical outcome; `methods` to
    what decided it (rule, ml, human, fallback). Only ids present in both count."""
    ids = sorted(set(truth) & set(decided))
    confusion = {t: dict.fromkeys(CLASSES, 0) for t in CLASSES}
    for i in ids:
        confusion[truth[i]][decided[i]] += 1
    per_class: dict[str, dict[str, float]] = {}
    for c in CLASSES:
        tp = confusion[c][c]
        predicted = sum(confusion[t][c] for t in CLASSES)
        support = sum(confusion[c].values())
        precision, recall = _ratio(tp, predicted), _ratio(tp, support)
        per_class[c] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(_ratio(2 * precision * recall, precision + recall), 4),
            "support": support,
        }
    present = [c for c in CLASSES if per_class[c]["support"]]
    correct = sum(confusion[c][c] for c in CLASSES)
    shares = Counter(methods[i] for i in ids if i in methods)
    return {
        "transactions": len(ids),
        "accuracy": round(_ratio(correct, len(ids)), 4),
        "macro_f1": round(_ratio(sum(per_class[c]["f1"] for c in present), len(present)), 4),
        "per_class": per_class,
        "confusion": confusion,
        "decided_by": {m: round(n / len(ids), 4) for m, n in sorted(shares.items())} if ids else {},
    }
