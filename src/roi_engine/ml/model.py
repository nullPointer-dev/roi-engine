"""The wrong classifier: one shared model across the text industries, calibrated and
thresholded per industry from the config's own economics.

**Features** (names from each config's `classification.ml.features`):
- MiniLM embeddings of the request and of the reply, and their cosine similarity:
  whether the reply answers what was asked;
- behaviour after the reply, as four 0..1 columns (rephrased, escalated, negative,
  recontacted): it correlates with the label but never decides alone (see below);
- the industry, one-hot, so a small industry borrows strength from the others.

**Candidates**, compared by grouped cross-validation (groups are reply templates) on
the training split only, by PR-AUC with "wrong" as the positive class: behaviour rules
as a reference, and L2-regularised logistic regression and gradient boosting on each
feature set in `FEATURE_SETS` (see `candidates`).

**Calibration**, per industry: Platt scaling with the label noise modelled
(`noisy_platt`), fitted on scores no model trained on the scored template produced
(cross-fitting): out-of-fold scores on the training templates, plus the final model's
scores on the calibration split. So it sees 80% of the templates, not 20%.

**Thresholds**, per industry, on that pool's out-of-fold calibrated scores:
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
from roi_engine.models import Guard, ModelStamp, Outcome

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


FEATURE_SETS = ("A", "AX", "B", "D", "C")
"""Feature sets, simplest first:
- A: cosine of the request and reply embeddings, behaviour, industry;
- AX: A plus a cross-encoder's relevance score for the pair: one more column, which
  reads whether the reply answers the request even when it shares few words with it;
- B: A plus |u - v| and u * v, the matching features of InferSent (Conneau et al. 2017);
- D: B plus the cross-encoder's score;
- C: B plus the raw embeddings u and v.
Logistic regression standardises every column (the cross-encoder's score included);
boosting does not need it."""

CROSS_SETS = ("AX", "D")
"""Feature sets that need the cross-encoder."""

CrossScorer = Callable[[list[tuple[str, str]]], Any]
"""(request, reply) pairs in, one relevance score each out."""


def embedding_matrix(
    rows: Rows,
    encode: Encoder,
    industries: Sequence[str],
    behaviour: bool = True,
    features: str = "C",
) -> Any:
    """The feature matrix for one feature set. A cross-encoder (sets AX and D) is read from the
    encoder's `cross` attribute, so one object carries every scorer a model needs."""
    import numpy as np

    # Normalised as loop detection normalises turns, so a request's vector comes from
    # the loop cache (MiniLM is uncased, so little changes but the cache key).
    req = np.asarray(encode([normalise(t) for t in rows.request]), dtype=np.float32)
    rep = np.asarray(encode([normalise(t) for t in rows.reply]), dtype=np.float32)
    empty = np.array([not r for r in rows.request])
    req[empty] = 0.0
    cos = (req * rep).sum(axis=1, keepdims=True)
    onehot = np.array([[float(i == name) for name in industries] for i in rows.industry])
    parts = [cos, onehot.reshape(len(rows), len(industries))]
    if behaviour:
        parts.append(rows.behaviour)
    if features in ("B", "C", "D"):
        parts += [np.abs(req - rep), req * rep]
    if features == "C":
        parts += [req, rep]
    if features in CROSS_SETS:
        cross: CrossScorer | None = getattr(encode, "cross", None)
        if cross is None:
            raise ValueError(f"feature set {features} needs a cross-encoder")
        scores = np.asarray(cross(list(zip(rows.request, rows.reply, strict=True))), dtype=float)
        scores[empty] = 0.0
        parts.append(scores.reshape(-1, 1))
    return np.hstack(parts)


class Scorers:
    """The text encoder a model reads, callable like an Encoder, and, when a model's
    features need one (sets AX and D), a cross-encoder as `.cross`. The cross-encoder loads on
    first use and caches its scores by pair, as the encoder caches vectors by text."""

    def __init__(self, encode: Encoder, cross_model: str | None = None) -> None:
        self.encode = encode
        self.cross_model = cross_model
        self._model: Any = None
        self._scores: dict[tuple[str, str], float] = {}
        if cross_model is not None:
            self.cross = self._cross

    def __call__(self, texts: list[str]) -> Any:
        return self.encode(texts)

    def _cross(self, pairs: list[tuple[str, str]]) -> Any:
        import numpy as np

        todo = list(dict.fromkeys(p for p in pairs if p not in self._scores and p[0]))
        if todo:
            if self._model is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._model = TextCrossEncoder(str(self.cross_model))
            got = self._model.rerank_pairs([(normalise(q), normalise(r)) for q, r in todo])
            self._scores.update(zip(todo, (float(x) for x in got), strict=True))
        return np.array([self._scores.get(p, 0.0) for p in pairs], dtype=float)


# ---------------------------------------------------------------- candidates


@dataclass(slots=True)
class Candidate:
    """One learner on one feature set with fixed hyperparameters."""

    kind: str  # rules_only | lr | gbm
    params: dict[str, Any] = field(default_factory=dict)
    behaviour: bool = True
    industries: list[str] = field(default_factory=list)
    features: str = "C"
    fitted: Any = None

    @property
    def name(self) -> str:
        if self.kind == "rules_only":
            return self.kind
        extra = ", ".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        return f"{self.kind}[{self.features}]({extra})"

    @property
    def needs_cross(self) -> bool:
        return self.kind != "rules_only" and self.features in CROSS_SETS

    def simplicity(self) -> tuple[Any, ...]:
        """Sort key, simplest first, for the one-standard-error rule: feature set
        A < AX < B < D < C, logistic regression before boosting, then stronger regularisation
        (smaller C), fewer leaves and fewer iterations."""
        if self.kind == "rules_only":
            return (-1,)
        learner = 0 if self.kind == "lr" else 1
        if self.kind == "lr":
            knobs: tuple[float, ...] = (self.params.get("C", 1.0),)
        else:
            knobs = (self.params.get("max_leaf_nodes", 31), self.params.get("max_iter", 100))
        return (FEATURE_SETS.index(self.features), learner, *knobs)

    def text_only(self) -> Candidate:
        return Candidate(self.kind, dict(self.params), False, list(self.industries), self.features)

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
        assert encode is not None, "embedding features need an encoder"
        return embedding_matrix(rows, encode, self.industries, self.behaviour, self.features)

    def _estimator(self) -> Any:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        if self.kind == "lr":
            return make_pipeline(
                StandardScaler(),
                LogisticRegression(alpha=1 / self.params.get("C", 0.1), max_iter=3000),
            )
        if self.kind == "gbm":
            return HistGradientBoostingClassifier(
                learning_rate=self.params.get("learning_rate", 0.1),
                max_leaf_nodes=self.params.get("max_leaf_nodes", 7),
                min_samples_leaf=self.params.get("min_samples_leaf", 50),
                l2_regularization=self.params.get("l2_regularization", 1.0),
                max_iter=self.params.get("max_iter", 100),
                early_stopping=False,
                random_state=0,
            )
        raise ValueError(f"unknown candidate {self.kind!r}")


def candidates(
    industries: Sequence[str], feature_sets: Sequence[str] = FEATURE_SETS
) -> list[Candidate]:
    """Every learner on every feature set, plus behaviour rules as a reference that is
    never chosen. Small on purpose: three L2 strengths for logistic regression, two
    regularised boosting settings, so `make train` stays near a quarter of an hour."""
    ind = list(industries)
    out = [Candidate("rules_only", industries=ind)]
    for fs in feature_sets:
        out += [Candidate("lr", {"C": c}, industries=ind, features=fs) for c in (0.01, 0.1, 1.0)]
        out += [
            Candidate(
                "gbm",
                {
                    "learning_rate": lr,
                    "max_leaf_nodes": leaves,
                    "max_iter": iters,
                    "min_samples_leaf": 50,
                    "l2_regularization": 1.0,
                },
                industries=ind,
                features=fs,
            )
            for leaves, iters, lr in ((7, 100, 0.1), (15, 200, 0.05))
        ]
    return out


# ---------------------------------------------------------------- calibration


@dataclass(slots=True)
class Calibrator:
    method: str  # noisy_platt (current) | isotonic | platt (older models)
    fitted: Any
    noise: float = 0.0
    """The label noise the calibrator was fitted with (noisy_platt fits it inside)."""

    @property
    def clean(self) -> bool:
        """Whether it already gives p_clean, the probability with the noise taken out."""
        return self.method == "noisy_platt"

    def __call__(self, raw: Any) -> Any:
        import numpy as np

        raw = np.asarray(raw, dtype=float)
        if self.method == "noisy_platt":
            a, b = self.fitted
            return _sigmoid(a * _logit(raw) + b)
        if self.method == "isotonic":
            return np.clip(self.fitted.predict(raw), 0.0, 1.0)
        return self.fitted.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]


def _logit(p: Any) -> Any:
    import numpy as np

    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(z: Any) -> Any:
    import numpy as np

    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def fit_calibrator(raw: Any, y: Any, method: str = "noisy_platt", noise: float = 0.0) -> Calibrator:
    """`noisy_platt` (the one used): Platt scaling with the label noise inside the
    likelihood, so it is never clipped away afterwards. The labels are noisy, so it
    models P(noisy label wrong | s) = noise + (1 - 2 noise) sigmoid(a s + b), with s the
    score's logit, fits a and b by maximum likelihood, and gives sigmoid(a s + b): the
    clean probability, which approaches 0 and 1 but never reaches them (forward loss
    correction: Natarajan et al. 2013; Patrini et al. 2017)."""
    import numpy as np
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    raw, y = np.asarray(raw, dtype=float), np.asarray(y)
    if method == "isotonic":
        return Calibrator(method, IsotonicRegression(out_of_bounds="clip").fit(raw, y))
    if method == "platt":
        return Calibrator(
            method, LogisticRegression(alpha=1e-6, max_iter=1000).fit(_logit(raw).reshape(-1, 1), y)
        )
    from scipy.optimize import minimize

    s = _logit(raw)
    rho = float(noise)

    ridge = 1.0  # a light L2 penalty on the slope: on near-separable scores the
    # likelihood alone lets it grow until sigmoid(a s + b) rounds to exactly 0 or 1

    def nll(theta: Any) -> tuple[float, Any]:
        a, b = theta
        sig = _sigmoid(a * s + b)
        q = np.clip(rho + (1 - 2 * rho) * sig, 1e-12, 1 - 1e-12)
        loss = -float(np.sum(y * np.log(q) + (1 - y) * np.log(1 - q))) + ridge * a * a
        dq = (1 - 2 * rho) * sig * (1 - sig)  # dq / dz
        dz = -(y / q - (1 - y) / (1 - q)) * dq
        return loss, np.array([float(np.sum(dz * s)) + 2 * ridge * a, float(np.sum(dz))])

    start = LogisticRegression(alpha=1e-6, max_iter=1000).fit(s.reshape(-1, 1), y)
    theta0 = np.array([float(start.coef_[0][0]), float(start.intercept_[0])])
    fit = minimize(nll, theta0, jac=True, method="L-BFGS-B")
    return Calibrator("noisy_platt", (float(fit.x[0]), float(fit.x[1])), rho)


def out_of_fold(
    raw: Any, y: Any, method: str, groups: Sequence[str], folds: int = 5, noise: float = 0.0
) -> Any:
    """Calibrated scores where each is predicted by a calibrator fitted without any
    example of its template (folds grouped by reply template)."""
    import numpy as np
    from sklearn.model_selection import GroupKFold

    raw, y = np.asarray(raw, dtype=float), np.asarray(y)
    out = np.zeros(len(raw))
    k = max(2, min(folds, len(set(groups))))
    for train, held in GroupKFold(k).split(raw, y, list(groups)):
        out[held] = fit_calibrator(raw[train], y[train], method, noise)(raw[held])
    return out


# ---------------------------------------------------------------- the prior


def shift(p: Any, noise: float, prior: float | None) -> Any:
    """From the classifier's calibrated probability to the probability in traffic.

    1. Undo symmetric label noise: the calibrator learned labels with a share `noise`
       flipped, so even a certain case reads as 1 - noise. With p = noise + (1 - 2
       noise) p_clean, p_clean = (p - noise) / (1 - 2 noise), clipped to [0, 1].
    2. Move from the balanced training prior (0.5) to `prior`, the expected share of
       wrong replies (Saerens, Latinne and Decaestecker 2002):
       p' = prior p_clean / (prior p_clean + (1 - prior)(1 - p_clean)).
    Without a prior only the noise is undone."""
    import numpy as np

    p = np.asarray(p, dtype=float)
    clean = np.clip((p - noise) / (1 - 2 * noise), 0.0, 1.0) if noise > 0 else p
    if prior is None:
        return clean
    num = prior * clean
    den = num + (1 - prior) * (1 - clean)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


def unshift(p: Any, prior: float | None) -> Any:
    """The inverse of the prior step: p_clean from p' (for monitoring the prior)."""
    import numpy as np

    p = np.asarray(p, dtype=float)
    if prior is None:
        return p
    num = p * (1 - prior)
    den = num + (1 - p) * prior
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


def estimate_prior(p_clean: Any, start: float = 0.5, iterations: int = 200) -> float | None:
    """The share of wrong replies in a set of scored replies, by EM (Saerens, Latinne
    and Decaestecker 2002; with a calibrated classifier, as Alexandari, Kundaje and
    Shrikumar 2020 recommend). `p_clean` are probabilities at the balanced training
    prior with the label noise undone. Each step re-weights them to the current
    estimate and takes the mean, until it stops moving."""
    import numpy as np

    pc = np.clip(np.asarray(p_clean, dtype=float), 1e-6, 1 - 1e-6)
    if not len(pc):
        return None
    prior = start
    for _ in range(iterations):
        q = prior * pc / (prior * pc + (1 - prior) * (1 - pc))
        new = float(q.mean())
        if abs(new - prior) < 1e-7:
            return new
        prior = new
    return prior


def prior_interval(p_clean: Any, estimate: float, z: float = 1.96) -> tuple[float, float] | None:
    """A 95% interval for the EM estimate, from the Fisher information of the mixture
    likelihood: each reply contributes (2 p_clean - 1)^2 / (prior p_clean + (1 - prior)
    (1 - p_clean))^2."""
    import numpy as np

    pc = np.clip(np.asarray(p_clean, dtype=float), 1e-6, 1 - 1e-6)
    if not len(pc):
        return None
    m = estimate * pc + (1 - estimate) * (1 - pc)
    info = float(np.sum((2 * pc - 1) ** 2 / m**2))
    if info <= 0:
        return None
    se = 1 / np.sqrt(info)
    return max(0.0, estimate - z * se), min(1.0, estimate + z * se)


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


NO_AUTOMATIC_WRONG = 1.000001
"""`hi` when no threshold reaches the minimum precision: nothing is called wrong
automatically, and every reply that leans wrong goes to the judge or a person."""


@dataclass(slots=True, frozen=True)
class Thresholds:
    lo: float
    hi: float
    expected_cost: float
    """Per transaction at the expected wrong share, on the calibration split."""
    precision_wrong: float | None
    band_share: float
    lean: float = 0.5
    """In the band, the classifier leans wrong from here: where p' times the cost of a
    missed wrong reply equals (1 - p') times the cost of a false wrong call."""

    @property
    def automatic_wrong(self) -> bool:
        return self.hi < NO_AUTOMATIC_WRONG


def lean_of(costs: Costs) -> float:
    """p' at which leaning wrong and leaning success cost the same on average."""
    import numpy as np

    c_false = float(np.mean(costs.false_wrong))
    c_missed = float(np.mean(costs.missed_wrong))
    return c_false / (c_false + c_missed) if c_false + c_missed > 0 else 0.5


def prior_weights(y: Any, prior: float | None) -> Any:
    """Importance weights that turn a sample's mix of wrong and success into the
    expected share: wrong examples times prior / share, the rest times
    (1 - prior) / (1 - share)."""
    import numpy as np

    y = np.asarray(y)
    if prior is None:
        return np.ones(len(y))
    share = float(y.mean())
    return np.where(y == 1, prior / share, (1 - prior) / (1 - share))


def choose_thresholds(
    p: Any,
    y: Any,
    costs: Costs,
    min_precision: float,
    prior: float | None = None,
    quantiles: int = 200,
    *,
    automatic_wrong: bool = True,
) -> Thresholds:
    """(lo, hi) minimising expected cost at the expected wrong share, with precision on
    automatic wrong calls of at least `min_precision`, measured at that share too.

    `p` are out-of-fold probabilities already shifted to the prior, and `y` the labels
    of an audited sample (the corpus's true labels play that part). Examples are
    reweighted to the prior. The search runs over the scores' quantiles, not an even
    grid, because at a low prior the useful thresholds crowd near 0 and 1. If no
    threshold reaches the precision, nothing is called wrong automatically. Ties go to
    the narrower band. With `automatic_wrong` False (an industry whose nested precision
    check failed), nothing is called wrong automatically and only lo is chosen."""
    import numpy as np

    p, y = np.asarray(p, dtype=float), np.asarray(y)
    w = prior_weights(y, prior)
    total_w = float(w.sum())
    grid = np.unique(np.quantile(p, np.linspace(0.0, 1.0, quantiles + 1)))
    his = [*grid.tolist(), NO_AUTOMATIC_WRONG] if automatic_wrong else [NO_AUTOMATIC_WRONG]
    los = [0.0, *grid.tolist(), NO_AUTOMATIC_WRONG]
    fw = np.asarray(costs.false_wrong) * w
    mw = np.asarray(costs.missed_wrong) * w
    best: Thresholds | None = None
    for hi in his:
        auto_wrong = p >= hi
        called = float(w[auto_wrong].sum())
        precision = float(w[auto_wrong & (y == 1)].sum() / called) if called > 0 else None
        if precision is not None and precision < min_precision:
            continue
        fp = float(fw[auto_wrong & (y == 0)].sum())
        for lo in los:
            if lo > hi:
                break
            auto_ok = p < lo
            fn = float(mw[auto_ok & (y == 1)].sum())
            band = (~auto_wrong) & (~auto_ok)
            band_w = float(w[band].sum())
            total = (fp + fn + costs.band * band_w) / total_w
            if (
                best is None
                or total < best.expected_cost - 1e-12
                or (abs(total - best.expected_cost) <= 1e-12 and hi - lo < best.hi - best.lo)
            ):
                best = Thresholds(
                    float(lo), float(hi), total, precision, band_w / total_w, lean_of(costs)
                )
    assert best is not None  # no automatic wrong calls is always allowed
    return best


# ---------------------------------------------------------------- the artefact


@dataclass(slots=True)
class IndustryModel:
    calibrator: Calibrator
    thresholds: Thresholds
    features: MLFeatures
    """The signal names the corpus was built from, read the same way at scoring time."""
    noise: float = 0.0
    """The corpus's label noise, undone before the prior is applied."""
    prior: float | None = None
    """The expected wrong share in traffic (`classification.ml.expected_wrong_share`)."""
    twin_calibrator: Calibrator | None = None
    """The text-only twin's own calibrator, fitted on the same pool: a reply the guard
    sends to the band leans by the twin's p', as the classifier leans by its own."""

    def adjust(self, p: Any) -> Any:
        """Calibrated probability to p' in traffic. A noise-aware calibrator already
        gives p_clean, so only the prior moves; older calibrators had the noise undone
        here, by clipping."""
        noise = 0.0 if self.calibrator.clean else self.noise
        return shift(p, noise, self.prior)

    def twin_prime(self, raw: Any) -> Any:
        """The twin's p' in traffic, or None when the model has no twin calibrator."""
        tc = getattr(self, "twin_calibrator", None)  # older artefacts have none
        return None if tc is None else shift(tc(raw), 0.0, self.prior)


@dataclass(slots=True)
class WrongModel:
    version: str
    model: Candidate
    text_only: Candidate | None
    industries: dict[str, IndustryModel]
    embedding: str | None
    """The embedding model the features need, or None (rules)."""
    cross: str | None = None
    """The cross-encoder the features need (feature sets AX and D), or None."""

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
        adjusted = np.zeros(len(keys))
        twin_lean = np.full(len(keys), np.nan)
        for industry in {k[0] for k in keys}:  # one calibrator call per industry
            idx = np.array([i for i, k in enumerate(keys) if k[0] == industry])
            im = self.model.industries[industry]
            adjusted[idx] = im.adjust(im.calibrator(np.asarray(full)[idx]))
            if twin is not None:
                tp = im.twin_prime(np.asarray(twin)[idx])
                if tp is not None:
                    twin_lean[idx] = tp
        for i, key in enumerate(keys):
            t = self.model.industries[key[0]].thresholds
            # the guard reads the twin's direction at the balanced prior (raw, 0.5)
            text_p = None if twin is None else float(np.asarray(twin)[i])
            lean_p = None if np.isnan(twin_lean[i]) else float(twin_lean[i])
            self._cache[key] = self._prediction(float(adjusted[i]), text_p, t, lean_p)

    def predict(self, text: str, ctx: Mapping[str, Any]) -> Prediction | None:
        key = self._key(text, ctx)
        if key is None or not self.usable():
            return None
        if key not in self._cache:
            self.prepare([(text, ctx)])
        return self._cache[key]

    def _prediction(
        self, p: float, text_p: float | None, t: Thresholds, text_prime: float | None = None
    ) -> Prediction:
        """`p` is p', the chance in traffic; `text_p` the text-only twin's probability at
        the balanced prior, and `text_prime` its calibrated p' in traffic. In the band the
        classifier leans by expected cost (t.lean), not by 0.5. When the guard blocks an
        automatic call (behaviour pulled the score across a threshold the text alone does
        not cross), it leans the way the text alone leans, by the twin's p' against the
        same t.lean: behaviour never decides alone, and a leaning is booked in ROI."""
        text_wrong = None if text_p is None else text_p >= 0.5
        wants_wrong = p >= t.hi and t.automatic_wrong
        blocked = (wants_wrong and text_wrong is False) or (p < t.lo and text_wrong is True)
        decided = (wants_wrong or p < t.lo) and not blocked
        why = f"the classifier puts the chance the reply is wrong at {p:.2f}"
        guard: Guard | None = None
        if blocked:
            assert text_p is not None
            assert text_wrong is not None
            # the twin's own leaning at the share; at the balanced prior if uncalibrated
            leans_wrong = text_wrong if text_prime is None else text_prime >= t.lean
            q = text_p if text_prime is None else text_prime
            text_side = q if leans_wrong else 1 - q
            which = "wrong" if leans_wrong else "a success"
            reason = (
                f"{why}, but behaviour pulled it across; the text alone reads it as "
                f"{which} ({text_side:.2f}), so it leans that way"
            )
            confidence = text_side
            guard = Guard(
                crossed="wrong" if wants_wrong else "success",
                line=round(t.hi if wants_wrong else t.lo, 4),
                text_p=round(text_p, 4),
                text_prime=None if text_prime is None else round(text_prime, 4),
                leans="wrong" if leans_wrong else "success",
                text_side=round(text_side, 4),
            )
        else:
            leans_wrong = p >= t.lean
            confidence = p if leans_wrong else 1 - p
            if decided:
                edge = (
                    f"it calls wrong from {t.hi:.2f}"
                    if leans_wrong
                    else f"success below {t.lo:.2f}"
                )
                reason = f"{why} ({edge})"
            else:
                upper = f"{t.hi:.2f}" if t.automatic_wrong else "1 (no automatic wrong calls)"
                reason = f"{why}, between {t.lo:.2f} and {upper}"
        outcome = Outcome.WRONG if leans_wrong else Outcome.SUCCESS
        return Prediction(
            outcome,  # type: ignore[arg-type]
            round(confidence, 4),
            reason,
            decided=decided,
            p_wrong=round(p, 4),
            model=self.stamp,
            guard=guard,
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
    cross = getattr(model, "cross", None)
    if cross is not None and encode is not None and getattr(encode, "cross", None) is None:
        encode = Scorers(encode, cross)  # sets AX and D: the cross-encoder loads on first use
    return ModelClassifier(model, encode, ModelStamp(model.version, file_hash(path)))
