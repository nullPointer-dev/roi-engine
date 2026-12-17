"""The `sklearn` wrong classifier: TF-IDF and logistic regression on the reply text
named in `signals.ml_text`, one model per industry, deciding success against wrong.

Trained by `scripts/train.py` on labelled replies from the demo generator. The
hold-out set is split by template, so no reply written from a held-out template is
ever trained on, and both sets carry paraphrase noise: the score measures
generalisation, not memory. scikit-learn and joblib are imported only when used
(the `ml` extra).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from roi_engine.classify import Prediction
from roi_engine.models import Outcome

_DIGITS = re.compile(r"\d")
TEST_SHARE = 25
"""Percent of templates held out for evaluation."""


def clean(text: str) -> str:
    """Lower case, digits masked: order numbers and amounts carry no meaning here."""
    return _DIGITS.sub("0", text.lower())


def held_out(template: str | None, salt: str = "") -> bool:
    """Whether a template belongs to the hold-out set (stable across runs)."""
    if template is None:
        return False
    digest = hashlib.sha256(f"{salt}{template}".encode()).hexdigest()
    return int(digest[:8], 16) % 100 < TEST_SHARE


def train(rows: Sequence[Mapping[str, Any]]) -> Any:
    """Fit TF-IDF (words and word pairs) and logistic regression on labelled replies."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    model = make_pipeline(
        TfidfVectorizer(preprocessor=clean, ngram_range=(1, 2), sublinear_tf=True, min_df=1),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    model.fit([str(r["text"]) for r in rows], [str(r["label"]) for r in rows])
    return model


class TextClassifier:
    """Implements the engine's Classifier with one trained model per industry. An
    industry without a model abstains, so its rules stand as provisional."""

    def __init__(self, models: Mapping[str, Any]) -> None:
        self.models = dict(models)

    def predict(self, text: str, ctx: Mapping[str, Any]) -> Prediction | None:
        model = self.models.get(str(ctx.get("industry")))
        if model is None:
            return None
        classes = list(model.classes_)
        if "wrong" not in classes or "success" not in classes:
            return None
        p_wrong = float(model.predict_proba([text])[0][classes.index("wrong")])
        confidence = max(p_wrong, 1 - p_wrong)
        reason = f"({confidence:.2f})"
        if p_wrong >= 0.5:
            return Prediction(
                Outcome.WRONG,
                round(confidence, 4),
                f"the classifier reads the reply as wrong {reason}",
            )
        return Prediction(
            Outcome.SUCCESS,
            round(confidence, 4),
            f"the classifier reads the reply as success {reason}",
        )


def save(models: Mapping[str, Any], folder: Path) -> list[Path]:
    import joblib

    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for industry, model in sorted(models.items()):
        path = folder / f"{industry}.joblib"
        joblib.dump(model, path, compress=3)
        paths.append(path)
    return paths


def load(folder: Path, industries: Iterable[str] | None = None) -> TextClassifier:
    """Every `<industry>.joblib` in `folder`; a missing folder or extra gives no models."""
    try:
        import joblib
    except ImportError:
        return TextClassifier({})
    wanted = set(industries) if industries is not None else None
    models = {
        p.stem: joblib.load(p)
        for p in sorted(folder.glob("*.joblib"))
        if wanted is None or p.stem in wanted
    }
    return TextClassifier(models)
