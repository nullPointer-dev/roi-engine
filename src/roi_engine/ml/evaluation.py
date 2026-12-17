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


def pr_auc(y: Any, p: Any) -> float | None:
    import numpy as np
    from sklearn.metrics import average_precision_score

    y = np.asarray(y)
    if y.min() == y.max():
        return None
    return float(average_precision_score(y, p))


def brier(y: Any, p: Any) -> float:
    import numpy as np

    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y)) ** 2))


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
    """1 automatic wrong, 0 automatic success, -1 the band (judge or a person). The
    text-only twin must lean the same way for an automatic call."""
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


def cascade(y: Any, d: Any, costs: Costs) -> dict[str, Any]:
    """What the automatic calls get right and wrong, and the money their mistakes
    misattribute (each mistake swaps a success's value for a penalty or back)."""
    import numpy as np

    y, d = np.asarray(y), np.asarray(d)
    auto = d >= 0
    called_wrong = d == 1
    tp = int((called_wrong & (y == 1)).sum())
    precision = tp / int(called_wrong.sum()) if called_wrong.any() else None
    recall = tp / int((y == 1).sum()) if (y == 1).any() else None
    mistakes = auto & (d != y)
    misattributed = float(np.asarray(costs.false_wrong)[mistakes].sum())
    n = len(y)
    return {
        "transactions": n,
        "automatic": float(auto.mean()) if n else 0.0,
        "band": float((d == -1).mean()) if n else 0.0,
        "auto_accuracy": float((d[auto] == y[auto]).mean()) if auto.any() else None,
        "precision_wrong": precision,
        "recall_wrong": recall,
        "misattributed": misattributed,
        "misattributed_per_1000": misattributed / n * 1000 if n else 0.0,
    }


def reliability(y: Any, p: Any, bins: int = 10) -> list[dict[str, float]]:
    """Mean predicted probability against the observed share wrong, per bin."""
    import numpy as np

    y, p = np.asarray(y), np.asarray(p, dtype=float)
    edges = np.round(np.linspace(0, 1, bins + 1), 4)
    out = []
    for lo, hi in itertools.pairwise(edges):
        inside = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if inside.any():
            out.append(
                {
                    "lo": float(lo),
                    "hi": float(hi),
                    "predicted": float(p[inside].mean()),
                    "observed": float(y[inside].mean()),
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
