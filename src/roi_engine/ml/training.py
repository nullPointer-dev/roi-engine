"""Train, choose, calibrate, threshold and evaluate the wrong classifier.

The order is the method's guarantee:
1. Generate each text industry's corpus (`corpus.generate`), split by template.
2. On the **training split only**, compare every candidate by 5-fold
   cross-validation on PR-AUC, with the corpus's template folds (a request or reply
   template is never on both sides of a fold), and keep the best. Its
   learning curve (training against validation PR-AUC as the training set grows)
   comes from the same folds.
3. Fit the chosen model, and its text-only twin, on the whole training split.
4. On the **calibration split**, per industry: choose isotonic or Platt by
   out-of-fold Brier score, then the thresholds on the out-of-fold calibrated scores.
5. Score the **test split once**, at the end, and report with bootstrap intervals.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from roi_engine.config.schema import IndustryConfig
from roi_engine.ml.corpus import FOLDS, Example, fingerprint
from roi_engine.ml.evaluation import (
    bootstrap,
    brier,
    cascade,
    decisions,
    per_class,
    pr_auc,
    reliability,
)
from roi_engine.ml.model import (
    Candidate,
    Encoder,
    IndustryModel,
    Rows,
    WrongModel,
    candidates,
    choose_calibration,
    choose_thresholds,
    costs_of,
    fit_calibrator,
    make_rows,
)

CURVE = (0.1, 0.25, 0.5, 0.75, 1.0)


@dataclass(slots=True)
class Trained:
    model: WrongModel
    report: dict[str, Any]


@dataclass(slots=True)
class _Set:
    rows: Rows
    y: Any
    groups: list[str]
    examples: list[Example] = field(default_factory=list)


def _set(examples: Sequence[Example], *, truth: bool = False) -> _Set:
    """Rows, labels and template groups. Training and calibration fit the noisy labels,
    as real labels are noisy; `truth` scores against the label each example was
    written to have."""
    import numpy as np

    return _Set(
        make_rows([(e.industry, e.request, e.reply, e.behaviour) for e in examples]),
        np.array([1 if (e.true_label if truth else e.label) == "wrong" else 0 for e in examples]),
        [f"{e.industry}:{e.reply_template}" for e in examples],
        list(examples),
    )


def _fold_of(e: Example, group: str) -> int:
    """The corpus fold; an example without one (a person's label) by a stable hash of
    its group, so it stays in one fold."""
    if e.fold is not None:
        return e.fold
    return int(hashlib.sha256(group.encode()).hexdigest(), 16) % FOLDS


def _cv(
    cand: Candidate, data: _Set, encode: Encoder | None, fraction: float = 1.0
) -> dict[str, Any]:
    """K-fold on the corpus's template folds: mean validation PR-AUC (and training
    PR-AUC, for the curve)."""
    import numpy as np

    rng = np.random.default_rng(0)
    val, fit = [], []
    folds = np.array([_fold_of(e, g) for e, g in zip(data.examples, data.groups, strict=True)])
    for k in range(FOLDS):
        train_idx = np.flatnonzero(folds != k).tolist()
        val_idx = np.flatnonzero(folds == k).tolist()
        if not val_idx:
            continue
        if fraction < 1.0:
            kept = sorted({data.groups[i] for i in train_idx})
            keep = set(rng.choice(kept, max(2, int(len(kept) * fraction)), replace=False))
            train_idx = [i for i in train_idx if data.groups[i] in keep]
        y_train = data.y[train_idx]
        if y_train.min() == y_train.max():
            continue
        c = Candidate(cand.kind, dict(cand.params), cand.behaviour, list(cand.industries))
        c.fit(data.rows.take(train_idx), y_train, encode)
        v = pr_auc(data.y[val_idx], c.score(data.rows.take(val_idx), encode))
        f = pr_auc(y_train, c.score(data.rows.take(train_idx), encode))
        if v is not None:
            val.append(v)
        if f is not None:
            fit.append(f)
    return {
        "pr_auc": float(np.mean(val)) if val else None,
        "pr_auc_sd": float(np.std(val)) if val else None,
        "train_pr_auc": float(np.mean(fit)) if fit else None,
        "folds": len(val),
    }


def train(
    corpora: dict[str, list[Example]],
    configs: dict[str, IndustryConfig],
    encode: Encoder | None,
    *,
    embedding: str | None,
    extra_training: Sequence[Example] = (),
    bootstrap_n: int = 1000,
    log: Any = print,
    pool: Sequence[Candidate] | None = None,
    curve: Sequence[float] = CURVE,
) -> Trained:
    """`corpora` and `configs` by industry; `extra_training` (people's review labels)
    joins the training split."""

    industries = sorted(corpora)
    examples = [e for name in industries for e in corpora[name]]
    train_set = _set([e for e in examples if e.split == "train"] + list(extra_training))
    cal_ex = [e for e in examples if e.split == "calibration"]
    test_ex = [e for e in examples if e.split == "test"]

    # 2. choose by grouped cross-validation on the training split
    pool = [
        c
        for c in (pool if pool is not None else candidates(industries))
        if encode is not None or c.kind in ("rules_only", "tfidf_lr")
    ]
    compared = []
    for cand in pool:
        result = _cv(cand, train_set, encode)
        compared.append({"candidate": cand.name, "kind": cand.kind, **result})
        log(
            f"  cv {cand.name}: PR-AUC {result['pr_auc']:.3f}"
            if result["pr_auc"]
            else f"  cv {cand.name}: n/a"
        )
    best_row = max(compared, key=lambda r: r["pr_auc"] or -1)
    best = next(c for c in pool if c.name == best_row["candidate"])
    learning = [{"fraction": f, **_cv(best, train_set, encode, f)} for f in curve]

    # 3. fit on the whole training split
    model = best.fit(train_set.rows, train_set.y, encode)
    twin = None
    if best.kind not in ("rules_only", "tfidf_lr"):
        twin = best.text_only().fit(train_set.rows, train_set.y, encode)

    # 4. per industry: calibration and thresholds on the calibration split
    per_industry: dict[str, IndustryModel] = {}
    cal_report: dict[str, Any] = {}
    for name in industries:
        ex = [e for e in cal_ex if e.industry == name]
        if len({e.label for e in ex}) < 2:
            log(f"  {name}: calibration split lacks a class; skipped")
            continue
        data = _set(ex)
        raw = model.score(data.rows, encode)
        method, briers, oof = choose_calibration(raw, data.y)
        ml = configs[name].classification.ml
        cost = costs_of([e.value_success for e in ex], [e.value_wrong for e in ex], ml.review_cost)
        t = choose_thresholds(oof, data.y, cost, ml.min_precision)
        per_industry[name] = IndustryModel(fit_calibrator(raw, data.y, method), t, ml.features)
        cal_report[name] = {
            "examples": len(ex),
            "calibration": method,
            "brier_oof": briers,
            "lo": t.lo,
            "hi": t.hi,
            "expected_cost": t.expected_cost,
            "precision_wrong": t.precision_wrong,
            "band_share": t.band_share,
            "review_cost": ml.review_cost,
            "min_precision": ml.min_precision,
        }

    digest = hashlib.sha256(
        json.dumps([(e.industry, e.request, e.reply, e.label) for e in examples]).encode()
    ).hexdigest()[:8]
    wrong_model = WrongModel(
        version=f"{best.kind}-{digest}",
        model=model,
        text_only=twin,
        industries=per_industry,
        embedding=embedding if best.kind in ("embedding_lr", "gbm") else None,
    )

    # 5. the test split, once
    test_report = evaluate_test(wrong_model, test_ex, configs, encode, bootstrap_n)
    report = {
        "version": wrong_model.version,
        "chosen": best.name,
        "embedding": wrong_model.embedding,
        "corpus": {
            name: {
                split: sum(1 for e in corpora[name] if e.split == split)
                for split in ("train", "calibration", "test")
            }
            for name in industries
        },
        "review_labels_used": len(extra_training),
        "candidates": compared,
        "learning_curve": learning,
        "calibration": cal_report,
        "test": test_report,
    }
    return Trained(wrong_model, report)


def evaluate_test(
    model: WrongModel,
    examples: Sequence[Example],
    configs: dict[str, IndustryConfig],
    encode: Encoder | None,
    bootstrap_n: int,
) -> dict[str, Any]:
    """Per industry and overall, on the held-out templates."""

    out: dict[str, Any] = {}
    by_industry: dict[str, list[Example]] = {}
    for e in examples:
        if e.industry in model.industries:
            by_industry.setdefault(e.industry, []).append(e)
    for name, ex in sorted(by_industry.items()):
        data = _set(ex, truth=True)
        noisy = _set(ex).y
        im = model.industries[name]
        raw, twin = model.raw(data.rows, encode)
        p = im.calibrator(raw)
        d = decisions(p, twin, im.thresholds)
        ml = configs[name].classification.ml
        cost = costs_of([e.value_success for e in ex], [e.value_wrong for e in ex], ml.review_cost)
        y = data.y
        pred = (p >= 0.5).astype(int)
        guard_blocked = 0
        if twin is not None:
            plain = decisions(p, None, im.thresholds)
            guard_blocked = int(((plain >= 0) & (d == -1)).sum())

        cas = cascade(y, d, cost)
        classes = per_class(y, pred)
        intervals = _intervals(y, p, pred, d, cost, data.groups, bootstrap_n)
        out[name] = {
            "examples": len(ex),
            "templates": len(set(data.groups)),
            "pr_auc": pr_auc(y, p),
            "brier": brier(y, p),
            "per_class": {k: v for k, v in classes.items() if k != "confusion"},
            "confusion": classes["confusion"],
            "cascade": cas,
            "guard_blocked": guard_blocked,
            "reliability": reliability(y, p),
            "intervals": intervals,
            "currency": configs[name].currency,
            "labels": "true",
            "against_noisy_labels": {
                "pr_auc": pr_auc(noisy, p),
                "brier": brier(noisy, p),
                "per_class": {k: v for k, v in per_class(noisy, pred).items() if k != "confusion"},
                "cascade": cascade(noisy, d, cost),
            },
            "fingerprint": fingerprint(ex),
        }
    return out


def _intervals(
    y: Any, p: Any, pred: Any, d: Any, cost: Any, groups: list[str], n: int
) -> dict[str, tuple[float, float] | None]:
    """95% cluster-bootstrap intervals (resampling reply templates) for the key figures."""
    import numpy as np

    def at(i: Any) -> dict[str, Any]:
        return cascade(y[i], d[i], _take(cost, i))

    figures: dict[str, Any] = {
        "pr_auc": lambda i: pr_auc(y[i], p[i]),
        "brier": lambda i: brier(y[i], p[i]),
        "f1_wrong": lambda i: per_class(y[i], pred[i])["wrong"]["f1"],
        "precision_wrong": lambda i: at(i)["precision_wrong"],
        "recall_wrong": lambda i: at(i)["recall_wrong"],
        "automatic": lambda i: at(i)["automatic"],
        "misattributed_per_1000": lambda i: at(i)["misattributed_per_1000"],
    }

    def stat(fn: Callable[[Any], float | None]) -> Callable[[Any], float | None]:
        return lambda idx: fn(np.asarray(idx))

    return {name: bootstrap(stat(fn), groups, n=n) for name, fn in figures.items()}


def _take(c: Any, idx: Any) -> Any:
    from roi_engine.ml.model import Costs

    return Costs(c.false_wrong[idx], c.missed_wrong[idx], c.band)
