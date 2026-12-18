"""Evaluating the wrong classifier on held-out templates.

Everything here takes plain arrays: labels (1 = wrong), calibrated probabilities,
the text-only twin's scores, thresholds and per-example money. Intervals come from a
cluster bootstrap over reply templates: templates, not single replies, are the unit
that varies between splits, so resampling them gives honest 95% intervals.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import Any

from roi_engine.ml.model import Costs, Thresholds


def pr_auc(y: Any, p: Any, w: Any = None) -> float | None:
    """Average precision, wrong as the positive class. With weights `w` (to a prior),
    it is the PR-AUC at that prior: precision depends on how common wrong replies are."""
    import numpy as np
    from sklearn.metrics import average_precision_score

    y = np.asarray(y)
    if y.min() == y.max():
        return None
    return float(average_precision_score(y, p, sample_weight=w))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float] | None:
    """Exact binomial interval for k of n, valid at 0 and at n, where a percentile
    bootstrap cannot move."""
    from scipy.stats import beta

    if n <= 0:
        return None
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Wilson score interval for a proportion observed directly (traffic)."""
    import math

    if n <= 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def precision_at_share(
    tp: int, n_wrong: int, fp: int, n_ok: int, prior: float | None
) -> tuple[float, float] | None:
    """An exact interval for the precision of wrong calls at the expected share, from
    Clopper-Pearson intervals of the true-positive rate (tp of n_wrong) and the
    false-positive rate (fp of n_ok): precision = prior TPR / (prior TPR + (1 - prior)
    FPR), lowest with the lowest TPR and the highest FPR, and the reverse."""
    if prior is None:
        prior = n_wrong / (n_wrong + n_ok) if n_wrong + n_ok else 0.5
    tpr, fpr = clopper_pearson(tp, n_wrong), clopper_pearson(fp, n_ok)
    if tpr is None or fpr is None:
        return None

    def prec(t: float, f: float) -> float:
        den = prior * t + (1 - prior) * f
        return prior * t / den if den > 0 else 0.0

    return prec(tpr[0], fpr[1]), prec(tpr[1], fpr[0])


def roc_auc(y: Any, p: Any) -> float | None:
    """Does not depend on the prior, so it needs no weights."""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    if y.min() == y.max():
        return None
    return float(roc_auc_score(y, p))


def brier(y: Any, p: Any, w: Any = None) -> float:
    import numpy as np

    return float(np.average((np.asarray(p, dtype=float) - np.asarray(y)) ** 2, weights=w))


def per_class(y: Any, pred: Any) -> dict[str, Any]:
    """Precision, recall and F1 for success and wrong, and the 2x2 confusion matrix."""
    import numpy as np

    y, pred = np.asarray(y), np.asarray(pred)
    out: dict[str, Any] = {}
    for name, cls in (("success", 0), ("wrong", 1)):
        tp = int(((pred == cls) & (y == cls)).sum())
        called = int((pred == cls).sum())
        actual = int((y == cls).sum())
        precision = tp / called if called else 0.0
        recall = tp / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[name] = {"precision": precision, "recall": recall, "f1": f1, "support": actual}
    out["confusion"] = {
        truth: {
            called: int(((y == t) & (pred == c)).sum())
            for called, c in (("success", 0), ("wrong", 1))
        }
        for truth, t in (("success", 0), ("wrong", 1))
    }
    return out


def decisions(p: Any, twin: Any | None, t: Thresholds) -> Any:
    """1 automatic wrong, 0 automatic success, -1 the band (judge or a person). `p` is
    p' at the expected share. The guard asks only which way the text points, which does
    not depend on the share: `twin` is the text-only twin's probability at the balanced
    prior, and an automatic wrong call needs it at 0.5 or more, an automatic success
    below 0.5. (Symmetric label noise keeps 0.5 where it is, so the twin's raw score
    needs no correction for this.)"""
    import numpy as np

    p = np.asarray(p, dtype=float)
    out = np.full(len(p), -1)
    if twin is None:
        out[p >= t.hi] = 1
        out[p < t.lo] = 0
        return out
    text_wrong = np.asarray(twin, dtype=float) >= 0.5
    out[(p >= t.hi) & text_wrong] = 1
    out[(p < t.lo) & ~text_wrong] = 0
    return out


def leanings(p: Any, twin: Any | None, t: Thresholds, twin_prime: Any | None = None) -> Any:
    """1 where the classifier's outcome is wrong (an automatic call or a leaning in the
    band), else 0. In the band it leans by expected cost (`t.lean`), except when the
    guard blocked an automatic call: behaviour never decides alone, so it then leans the
    way the text alone leans, by the twin's p' in traffic (`twin_prime`) against the
    same `t.lean` (by the twin's direction at the balanced prior if it has no p')."""
    import numpy as np

    p = np.asarray(p, dtype=float)
    out = (p >= t.lean).astype(int)
    if twin is None:
        return out
    text_wrong = np.asarray(twin, dtype=float) >= 0.5
    blocked = ((p >= t.hi) & t.automatic_wrong & ~text_wrong) | ((p < t.lo) & text_wrong)
    text_leans = text_wrong if twin_prime is None else np.asarray(twin_prime, dtype=float) >= t.lean
    out[blocked] = text_leans[blocked].astype(int)
    return out


def cascade(y: Any, d: Any, costs: Costs, w: Any = None, lean: Any | None = None) -> dict[str, Any]:
    """What the automatic calls get right and wrong, and the money their mistakes
    misattribute (each mistake swaps a success's value for a penalty or back). With
    weights `w`, every share and the money per 1,000 are at the weights' prior.

    With `lean` (the outcome each reply is booked with, `leanings`), a second figure
    also counts the band: a reply in the band is booked provisionally the way the
    classifier leans until the judge or a person decides, so its leaning's mistakes
    misattribute money in the meantime. Switching automatic calls off moves replies into
    the band, which lowers the first figure but not necessarily the second."""
    import numpy as np

    y, d = np.asarray(y), np.asarray(d)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    total = float(w.sum())
    auto = d >= 0
    called_wrong = d == 1

    def share(mask: Any, of: Any) -> float | None:
        base = float(w[of].sum())
        return float(w[mask & of].sum()) / base if base > 0 else None

    mistakes = auto & (d != y)
    misattributed = float((np.asarray(costs.false_wrong) * w)[mistakes].sum())
    n = len(y)
    extra: dict[str, Any] = {}
    if lean is not None:
        booked_wrong = np.where(auto, d, np.asarray(lean)) != y
        with_band = float((np.asarray(costs.false_wrong) * w)[booked_wrong].sum())
        extra = {
            "misattributed_with_band": with_band,
            "misattributed_with_band_per_1000": with_band / total * 1000 if total else 0.0,
        }
    return {
        "transactions": n,
        "automatic": float(w[auto].sum()) / total if total else 0.0,
        "band": float(w[d == -1].sum()) / total if total else 0.0,
        "auto_accuracy": share(d == y, auto),
        "precision_wrong": share(y == 1, called_wrong),
        "recall_wrong": share(called_wrong, y == 1),
        "misattributed": misattributed,
        "misattributed_per_1000": misattributed / total * 1000 if total else 0.0,
        **extra,
    }


def reliability(y: Any, p: Any, bins: int = 10, w: Any = None) -> list[dict[str, float]]:
    """Mean predicted probability against the observed share wrong, per bin (weighted
    to a prior when `w` is given)."""
    import numpy as np

    y, p = np.asarray(y), np.asarray(p, dtype=float)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    edges = np.round(np.linspace(0, 1, bins + 1), 4)
    out = []
    for lo, hi in itertools.pairwise(edges):
        inside = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if inside.any():
            out.append(
                {
                    "lo": float(lo),
                    "hi": float(hi),
                    "predicted": float(np.average(p[inside], weights=w[inside])),
                    "observed": float(np.average(y[inside], weights=w[inside])),
                    "n": int(inside.sum()),
                }
            )
    return out


def bootstrap(
    statistic: Callable[[Any], float | None],
    groups: Sequence[str],
    *,
    n: int = 1000,
    seed: int = 0,
) -> tuple[float, float] | None:
    """95% interval of `statistic(indices)` under a cluster bootstrap over `groups`."""
    import numpy as np

    rng = np.random.default_rng(seed)
    by_group: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)
    clusters = list(by_group.values())
    values = []
    for _ in range(n):
        picked = rng.integers(0, len(clusters), len(clusters))
        idx = np.concatenate([clusters[i] for i in picked])
        v = statistic(idx)
        if v is not None:
            values.append(v)
    if len(values) < n // 2:
        return None
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)
