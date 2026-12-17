"""The wrong classifier: one shared model across the text industries, calibrated and
thresholded per industry from the config's own economics.

**Features** (names from each config's `classification.ml.features`):
- MiniLM embeddings of the request and of the reply, and their cosine similarity:
  whether the reply answers what was asked;
- behaviour after the reply, as four 0..1 columns (rephrased, escalated, negative,
  recontacted): it correlates with the label but never decides alone (see below);
- the industry, one-hot, so a small industry borrows strength from the others.

**Candidates**, compared by grouped cross-validation (groups are reply templates) on
the training split only, by PR-AUC with "wrong" as the positive class:
- `rules_only`: no learning, the share of behaviour flags raised (what a rule could do);
- `tfidf_lr`: TF-IDF of the request and reply with logistic regression;
- `embedding_lr`: the features above, standardised, L2-regularised logistic regression;
- `gbm`: histogram gradient boosting on the same features.

**Calibration**, per industry, on the calibration split: isotonic or Platt, whichever
has the lower Brier score in cross-validation there.

**Thresholds**, per industry, on the calibration split's out-of-fold calibrated scores:
call it wrong at or above `hi`, success below `lo`, and send the band between to the
judge. They minimise expected cost in the config's own money:
- calling a good reply wrong misstates net return by (value of success - value of wrong);
- missing a wrong one misstates it the same way and leaves the harm the penalty stands
  for unseen, so it costs that plus the penalty;
- the band costs `review_cost` per transaction;
subject to precision on automatic wrong calls of at least `min_precision`.

**Behaviour never decides alone.** A text-only twin of the chosen model (no behaviour
columns) must lean the same way for an automatic call; when behaviour alone pulls
the score across a threshold, the transaction goes to the band instead.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from roi_engine.classify import Prediction, request_of_signal
from roi_engine.config.schema import BEHAVIOURS, MLFeatures
from roi_engine.loops.text import normalise
from roi_engine.models import ModelStamp, Outcome

Encoder = Callable[[list[str]], Any]
"""Texts in, unit-length vectors out (n, d)."""

ARTEFACT = "wrong_model.joblib"


# ---------------------------------------------------------------- feature rows


@dataclass(slots=True)
class Rows:
    """Inputs for a batch, in the shape every candidate reads."""

    industry: list[str]
    request: list[str]
    reply: list[str]
    behaviour: Any  # (n, 4) array in BEHAVIOURS order

    def __len__(self) -> int:
        return len(self.reply)

    def take(self, idx: Sequence[int]) -> Rows:
        return Rows(
            [self.industry[i] for i in idx],
            [self.request[i] for i in idx],
            [self.reply[i] for i in idx],
            self.behaviour[list(idx)],
        )


def make_rows(items: Sequence[tuple[str, str | None, str, Mapping[str, float]]]) -> Rows:
    """From (industry, request, reply, behaviour kind -> 0..1)."""
    import numpy as np

    return Rows(
        [i for i, _, _, _ in items],
        [r or "" for _, r, _, _ in items],
        [t for _, _, t, _ in items],
        np.array([[float(b.get(k, 0.0)) for k in BEHAVIOURS] for _, _, _, b in items]).reshape(
            -1, len(BEHAVIOURS)
        ),
    )


def embedding_matrix(
    rows: Rows, encode: Encoder, industries: Sequence[str], behaviour: bool = True
) -> Any:
    import numpy as np

    # Normalised as loop detection normalises turns, so a request's vector comes from
    # the loop cache (MiniLM is uncased, so little changes but the cache key).
    req = np.asarray(encode([normalise(t) for t in rows.request]), dtype=np.float32)
    rep = np.asarray(encode([normalise(t) for t in rows.reply]), dtype=np.float32)
    empty = np.array([not r for r in rows.request])
    req[empty] = 0.0
    cos = (req * rep).sum(axis=1, keepdims=True)
    onehot = np.array([[float(i == name) for name in industries] for i in rows.industry])
    parts = [req, rep, cos, onehot.reshape(len(rows), len(industries))]
    if behaviour:
        parts.append(rows.behaviour)
    return np.hstack(parts)


# ---------------------------------------------------------------- candidates


@dataclass(slots=True)
class Candidate:
    """One model family with fixed hyperparameters."""

    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    behaviour: bool = True
    industries: list[str] = field(default_factory=list)
    fitted: Any = None

    @property
    def name(self) -> str:
        extra = ", ".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        return f"{self.kind}({extra})" if extra else self.kind

    def text_only(self) -> Candidate:
        return Candidate(self.kind, dict(self.params), False, list(self.industries))

    def fit(self, rows: Rows, y: Sequence[int], encode: Encoder | None) -> Candidate:
        if self.kind == "rules_only":
            return self
        self.fitted = self._estimator()
        self.fitted.fit(self._x(rows, encode), list(y))
        return self

    def score(self, rows: Rows, encode: Encoder | None) -> Any:
        """Uncalibrated probability of wrong, one per row."""
        import numpy as np

        if self.kind == "rules_only":
            return np.asarray(rows.behaviour, dtype=float).mean(axis=1)
        return self.fitted.predict_proba(self._x(rows, encode))[:, 1]

    def _x(self, rows: Rows, encode: Encoder | None) -> Any:
        if self.kind == "tfidf_lr":
            return [
                f"{i} | {q} | {r}"
                for i, q, r in zip(rows.industry, rows.request, rows.reply, strict=True)
            ]
        assert encode is not None, "embedding features need an encoder"
        return embedding_matrix(rows, encode, self.industries, self.behaviour)

    def _estimator(self) -> Any:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        from roi_engine.ml.text import clean

        if self.kind == "tfidf_lr":
            return make_pipeline(
                TfidfVectorizer(preprocessor=clean, ngram_range=(1, 2), sublinear_tf=True),
                LogisticRegression(alpha=1 / self.params.get("C", 1.0), max_iter=3000),
            )
        if self.kind == "embedding_lr":
            return make_pipeline(
                StandardScaler(),
                LogisticRegression(alpha=1 / self.params.get("C", 0.1), max_iter=3000),
            )
        if self.kind == "gbm":
            return HistGradientBoostingClassifier(
                learning_rate=self.params.get("learning_rate", 0.1),
                max_leaf_nodes=self.params.get("max_leaf_nodes", 31),
                min_samples_leaf=self.params.get("min_samples_leaf", 20),
                l2_regularization=self.params.get("l2_regularization", 0.0),
                max_iter=self.params.get("max_iter", 150),
                random_state=0,
            )
        raise ValueError(f"unknown candidate {self.kind!r}")


def candidates(industries: Sequence[str]) -> list[Candidate]:
    """The model families and the hyperparameters cross-validation chooses between."""
    ind = list(industries)
    return [
        Candidate("rules_only", industries=ind),
        *[Candidate("tfidf_lr", {"C": c}, industries=ind) for c in (0.3, 1.0, 3.0)],
        *[
            Candidate("embedding_lr", {"C": c}, industries=ind)
            for c in (0.001, 0.003, 0.01, 0.03, 0.1)
        ],
        *[
            Candidate(
                "gbm",
                {
                    "learning_rate": 0.1,
                    "max_leaf_nodes": n,
                    "min_samples_leaf": m,
                    "l2_regularization": l2,
                },
                industries=ind,
            )
            for n, m, l2 in ((15, 20, 0.0), (31, 20, 0.0), (7, 50, 1.0), (15, 50, 1.0))
        ],
    ]


# ---------------------------------------------------------------- calibration


@dataclass(slots=True)
class Calibrator:
    method: str  # isotonic | platt
    fitted: Any

    def __call__(self, raw: Any) -> Any:
        import numpy as np

        raw = np.asarray(raw, dtype=float)
        if self.method == "isotonic":
            return np.clip(self.fitted.predict(raw), 0.0, 1.0)
        return self.fitted.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]


def _logit(p: Any) -> Any:
    import numpy as np

    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_calibrator(raw: Any, y: Any, method: str) -> Calibrator:
    import numpy as np
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    raw, y = np.asarray(raw, dtype=float), np.asarray(y)
    if method == "isotonic":
        return Calibrator(method, IsotonicRegression(out_of_bounds="clip").fit(raw, y))
    return Calibrator(
        method, LogisticRegression(alpha=1e-6, max_iter=1000).fit(_logit(raw).reshape(-1, 1), y)
    )


def out_of_fold(raw: Any, y: Any, method: str, folds: int = 5, seed: int = 0) -> Any:
    """Calibrated scores where each is predicted by a calibrator that never saw it."""
    import numpy as np
    from sklearn.model_selection import StratifiedKFold

    raw, y = np.asarray(raw, dtype=float), np.asarray(y)
    out = np.zeros(len(raw))
    k = max(2, min(folds, int(np.bincount(y).min())))
    for train, held in StratifiedKFold(k, shuffle=True, random_state=seed).split(raw, y):
        out[held] = fit_calibrator(raw[train], y[train], method)(raw[held])
    return out


def choose_calibration(raw: Any, y: Any) -> tuple[str, dict[str, float], Any]:
    """isotonic or platt by out-of-fold Brier score: (method, Brier of each, its scores)."""
    import numpy as np

    briers: dict[str, float] = {}
    scores: dict[str, Any] = {}
    for method in ("isotonic", "platt"):
        scores[method] = out_of_fold(raw, y, method)
        briers[method] = float(np.mean((scores[method] - np.asarray(y)) ** 2))
    best = min(briers, key=lambda m: briers[m])
    return best, briers, scores[best]


# ---------------------------------------------------------------- thresholds


@dataclass(slots=True, frozen=True)
class Costs:
    """Per example: the cost of each mistake, and of the band."""

    false_wrong: Any  # array: a good reply called wrong
    missed_wrong: Any  # array: a wrong reply called success
    band: float


def costs_of(value_success: Any, value_wrong: Any, review_cost: float) -> Costs:
    import numpy as np

    ok, bad = np.asarray(value_success, dtype=float), np.asarray(value_wrong, dtype=float)
    swing = np.abs(ok - bad)
    return Costs(
        false_wrong=swing, missed_wrong=swing + np.abs(np.minimum(bad, 0.0)), band=review_cost
    )


@dataclass(slots=True, frozen=True)
class Thresholds:
    lo: float
    hi: float
    expected_cost: float
    """Per transaction, on the calibration split."""
    precision_wrong: float | None
    band_share: float


def choose_thresholds(
    p: Any, y: Any, costs: Costs, min_precision: float, grid: int = 101
) -> Thresholds:
    """(lo, hi) minimising expected cost, with precision on automatic wrong calls of at
    least `min_precision`. Ties go to the narrower band."""
    import numpy as np

    p, y = np.asarray(p, dtype=float), np.asarray(y)
    steps = np.round(np.linspace(0.0, 1.0, grid), 4)
    best: Thresholds | None = None
    for hi in steps:
        auto_wrong = p >= hi
        n_wrong = int(auto_wrong.sum())
        precision = float(y[auto_wrong].mean()) if n_wrong else None
        if precision is not None and precision < min_precision:
            continue
        fp = float(costs.false_wrong[auto_wrong & (y == 0)].sum())
        for lo in steps[steps <= hi]:
            auto_ok = p < lo
            fn = float(costs.missed_wrong[auto_ok & (y == 1)].sum())
            band = (~auto_wrong) & (~auto_ok)
            total = (fp + fn + costs.band * float(band.sum())) / len(p)
            candidate = Thresholds(float(lo), float(hi), total, precision, float(band.mean()))
            if (
                best is None
                or total < best.expected_cost - 1e-12
                or (abs(total - best.expected_cost) <= 1e-12 and hi - lo < best.hi - best.lo)
            ):
                best = candidate
    assert best is not None  # hi = 1.0 with no automatic wrong calls is always allowed
    return best


# ---------------------------------------------------------------- the artefact


@dataclass(slots=True)
class IndustryModel:
    calibrator: Calibrator
    thresholds: Thresholds
    features: MLFeatures
    """The signal names the corpus was built from, read the same way at scoring time."""


@dataclass(slots=True)
class WrongModel:
    version: str
    model: Candidate
    text_only: Candidate | None
    industries: dict[str, IndustryModel]
    embedding: str | None
    """The embedding model the features need, or None (TF-IDF, rules)."""

    def raw(self, rows: Rows, encode: Encoder | None) -> tuple[Any, Any]:
        """(uncalibrated score, text-only twin's score or None)."""
        full = self.model.score(rows, encode)
        twin = self.text_only.score(rows, encode) if self.text_only else None
        return full, twin


def save(model: WrongModel, folder: Path) -> Path:
    import joblib

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ARTEFACT
    joblib.dump(model, path, compress=3)
    return path


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


# ---------------------------------------------------------------- at scoring time


class ModelClassifier:
    """The engine's Classifier over a trained WrongModel: calibrated probability,
    per-industry thresholds, the text-only guard, and batch scoring through `prepare`."""

    def __init__(self, model: WrongModel, encode: Encoder | None, stamp: ModelStamp) -> None:
        self.model = model
        self.encode = encode
        self.stamp = stamp
        self._cache: dict[tuple[Any, ...], Prediction] = {}

    def usable(self) -> bool:
        return self.model.embedding is None or self.encode is not None

    def _key(self, text: str, ctx: Mapping[str, Any]) -> tuple[Any, ...] | None:
        industry = str(ctx.get("industry"))
        im = self.model.industries.get(industry)
        if im is None:
            return None
        return (
            industry,
            request_of_signal(ctx, im.features.request),
            text,
            *_behaviour(ctx, im.features),
        )

    def prepare(self, items: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
        import numpy as np

        if not self.usable():
            return
        todo: dict[tuple[Any, ...], None] = {}
        for text, ctx in items:
            key = self._key(text, ctx)
            if key is not None and key not in self._cache:
                todo[key] = None
        if not todo:
            return
        keys = list(todo)
        rows = make_rows(
            [(k[0], k[1], k[2], dict(zip(BEHAVIOURS, k[3:], strict=True))) for k in keys]
        )
        full, twin = self.model.raw(rows, self.encode)
        calibrated = np.zeros(len(keys))
        for industry in {k[0] for k in keys}:  # one calibrator call per industry
            idx = np.array([i for i, k in enumerate(keys) if k[0] == industry])
            calibrated[idx] = self.model.industries[industry].calibrator(np.asarray(full)[idx])
        for i, key in enumerate(keys):
            im = self.model.industries[key[0]]
            text_leans_wrong = None if twin is None else bool(twin[i] >= 0.5)
            self._cache[key] = self._prediction(
                float(calibrated[i]), text_leans_wrong, im.thresholds
            )

    def predict(self, text: str, ctx: Mapping[str, Any]) -> Prediction | None:
        key = self._key(text, ctx)
        if key is None or not self.usable():
            return None
        if key not in self._cache:
            self.prepare([(text, ctx)])
        return self._cache[key]

    def _prediction(self, p: float, text_wrong: bool | None, t: Thresholds) -> Prediction:
        leans_wrong = p >= 0.5
        outcome = Outcome.WRONG if leans_wrong else Outcome.SUCCESS
        decided = (p >= t.hi and text_wrong is not False) or (p < t.lo and text_wrong is not True)
        why = f"the classifier puts the chance the reply is wrong at {p:.2f}"
        if decided:
            edge = f"it calls wrong from {t.hi:.2f}" if leans_wrong else f"success below {t.lo:.2f}"
            reason = f"{why} ({edge})"
        elif t.lo <= p < t.hi:
            reason = f"{why}, between {t.lo:.2f} and {t.hi:.2f}"
        else:
            reason = f"{why}, but the text alone leans the other way"
        return Prediction(
            outcome,  # type: ignore[arg-type]
            round(max(p, 1 - p), 4),
            reason,
            decided=decided,
            p_wrong=round(p, 4),
            model=self.stamp,
        )


def _behaviour(ctx: Mapping[str, Any], features: MLFeatures) -> tuple[float, ...]:
    from roi_engine.ml.corpus import _level

    return tuple(
        _level(ctx.get(features.behaviour[k])) if k in features.behaviour else 0.0
        for k in BEHAVIOURS
    )


def load(folder: Path, encode: Encoder | None) -> ModelClassifier | None:
    """The trained model in `folder`, or None when there is none (or no ml extra)."""
    path = folder / ARTEFACT
    if not path.exists():
        return None
    try:
        import joblib
    except ImportError:
        return None
    model: WrongModel = joblib.load(path)
    return ModelClassifier(model, encode, ModelStamp(model.version, file_hash(path)))
