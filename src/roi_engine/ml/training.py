"""Train, choose, calibrate, threshold and evaluate the wrong classifier.

The order is the method's guarantee:
1. Generate each text industry's corpus (`corpus.generate`), split by template. The
   training split is drawn three times (three seeds); calibration and test once.
2. On the **training split only**, every candidate is scored by repeated
   cross-validation: the 3 draws times the corpus's 5 template folds, 15 PR-AUCs, each
   at the industries' expected wrong shares (the test's weights), the folds the same
   for every candidate, so differences are paired. The **one-standard-
   error rule** (Hastie, Tibshirani and Friedman, *The Elements of Statistical
   Learning*, section 7.10) then takes the simplest candidate whose paired difference
   from the best is within one standard error of that difference. A cross-encoder
   (feature set D) must beat the best candidate without one by more than one standard
   error to be considered at all, because it costs memory and time at scoring. (Sets
   AX and D carry it.)
3. Fit the chosen model, and its text-only twin, on the first draw's training split.
4. **Cross-fitted calibration**, per industry, on a pool of scores no model trained on
   the scored template produced: out-of-fold scores on the training split (the 5
   template folds) and the final model's scores on the calibration split, so 80% of
   the templates instead of 20%. A correct reply worded far from its question is rare
   among templates; with 20% of them the calibrator often never sees one, and then
   underrates how many correct replies score high. Platt scaling with the label noise
   inside the likelihood gives the clean probability without clipping; shift to the
   expected wrong share, and choose the thresholds on the pool's out-of-fold scores
   against the true labels (the audited sample's part), weighted to the expected share.
5. Score the **test split once**, at the end, against its true labels and at each
   industry's expected wrong share, with cluster-bootstrap intervals.
"""

from __future__ import annotations

import hashlib
import time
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
    leanings,
    per_class,
    pr_auc,
    precision_at_share,
    reliability,
    roc_auc,
)
from roi_engine.ml.model import (
    Candidate,
    Encoder,
    IndustryModel,
    Rows,
    WrongModel,
    candidates,
    choose_thresholds,
    costs_of,
    fit_calibrator,
    make_rows,
    out_of_fold,
    prior_weights,
    shift,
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


def band_cost_of(ml: Any) -> float:
    """What sending one reply to the band costs: `band_cost` (the judge in front of a
    person), else `review_cost` (a person's check)."""
    band = getattr(ml, "band_cost", None)
    return float(band if band is not None else ml.review_cost)


def share_weights(examples: Sequence[Example], y: Any, priors: dict[str, float | None]) -> Any:
    """Per example, the weight that turns each industry's mix in `examples` into its
    expected wrong share: wrong ones by share / observed, successes by the rest."""
    import numpy as np

    w = np.ones(len(y))
    names = np.array([e.industry for e in examples])
    for name, prior in priors.items():
        mask = names == name
        if prior is None or not mask.any():
            continue
        observed = float(y[mask].mean())
        if 0 < observed < 1:
            w[mask & (y == 1)] = prior / observed
            w[mask & (y == 0)] = (1 - prior) / (1 - observed)
    return w


def _fold_of(e: Example, group: str) -> int:
    """The corpus fold; an example without one (a person's label) by a stable hash of
    its group, so it stays in one fold."""
    if e.fold is not None:
        return e.fold
    return int(hashlib.sha256(group.encode()).hexdigest(), 16) % FOLDS


def _cv(
    cand: Candidate,
    data: _Set,
    encode: Encoder | None,
    fraction: float = 1.0,
    priors: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    """K-fold on the corpus's template folds: per-fold validation PR-AUC, the mean
    training PR-AUC (the gap shows memorising), and the time it took. With `priors`,
    both PR-AUCs are at each industry's expected wrong share, as the test is."""
    import numpy as np

    rng = np.random.default_rng(0)
    val: list[float | None] = []
    fit: list[float] = []
    started = time.perf_counter()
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
            val.append(None)
            continue
        c = Candidate(
            cand.kind, dict(cand.params), cand.behaviour, list(cand.industries), cand.features
        )
        c.fit(data.rows.take(train_idx), y_train, encode)
        ex_val = [data.examples[i] for i in val_idx]
        ex_fit = [data.examples[i] for i in train_idx]
        w_val = share_weights(ex_val, data.y[val_idx], priors) if priors else None
        w_fit = share_weights(ex_fit, y_train, priors) if priors else None
        val.append(pr_auc(data.y[val_idx], c.score(data.rows.take(val_idx), encode), w_val))
        f = pr_auc(y_train, c.score(data.rows.take(train_idx), encode), w_fit)
        if f is not None:
            fit.append(f)
    return {
        "folds": val,
        "train_pr_auc": float(np.mean(fit)) if fit else None,
        "seconds": time.perf_counter() - started,
    }


def one_se_choice(
    scores: dict[str, list[float]], pool: Sequence[Candidate]
) -> tuple[Candidate, dict[str, dict[str, float]], str | None]:
    """The simplest candidate within one standard error of the best (paired folds).

    Returns the choice; each candidate's mean, standard error, paired difference from
    the best and that difference's standard error; and, when there are candidates with
    and without the cross-encoder, how the best of each compared."""
    import numpy as np

    by_name = {c.name: c for c in pool}
    arr = {n: np.asarray(v, dtype=float) for n, v in scores.items()}

    def paired(a: str, b: str) -> tuple[float, float]:
        d = arr[a] - arr[b]
        return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))

    # behaviour rules are a reference, chosen only when nothing else could be trained
    eligible = [n for n in arr if by_name[n].kind != "rules_only"] or list(arr)
    note = None
    with_d = [n for n in eligible if by_name[n].needs_cross]
    without_d = [n for n in eligible if not by_name[n].needs_cross]
    if with_d and without_d:
        best_d = max(with_d, key=lambda n: arr[n].mean())
        best_plain = max(without_d, key=lambda n: arr[n].mean())
        gain, se = paired(best_d, best_plain)
        note = (
            f"the cross-encoder's best ({best_d}) beats the best without it "
            f"({best_plain}) by {gain:+.4f}"
        )
        if gain <= se:
            eligible = without_d
            note += f", within one standard error ({se:.4f}): set aside"
        else:
            note += f", more than one standard error ({se:.4f}): kept"
    best = max(eligible, key=lambda n: arr[n].mean())
    stats: dict[str, dict[str, float]] = {}
    for n, v in arr.items():
        diff, dse = paired(best, n) if n != best else (0.0, 0.0)
        stats[n] = {
            "mean": float(v.mean()),
            "se": float(v.std(ddof=1) / np.sqrt(len(v))),
            "diff_from_best": diff,
            "diff_se": dse,
        }
    within = [n for n in eligible if stats[n]["diff_from_best"] <= stats[n]["diff_se"]]
    chosen = min(within, key=lambda n: by_name[n].simplicity())
    return by_name[chosen], stats, note


def train(
    corpora: dict[str, list[Example]],
    configs: dict[str, IndustryConfig],
    encode: Encoder | None,
    *,
    embedding: str | None,
    cross: str | None = None,
    extra_draws: Sequence[Sequence[Example]] = (),
    extra_training: Sequence[Example] = (),
    bootstrap_n: int = 1000,
    log: Any = print,
    pool: Sequence[Candidate] | None = None,
    curve: Sequence[float] = CURVE,
) -> Trained:
    """`corpora` and `configs` by industry; `extra_draws` are the training split drawn
    under other seeds, for repeated cross-validation; `extra_training` (people's review
    labels) joins every draw's training split. `cross` names the cross-encoder the
    encoder carries, if any."""
    import numpy as np

    industries = sorted(corpora)
    examples = [e for name in industries for e in corpora[name]]
    draws = [
        _set([e for e in examples if e.split == "train"] + list(extra_training)),
        *[_set(list(d) + list(extra_training)) for d in extra_draws],
    ]
    cal_ex = [e for e in examples if e.split == "calibration"]
    test_ex = [e for e in examples if e.split == "test"]

    # 2. repeated cross-validation on the training split, then the one-SE rule
    has_cross = getattr(encode, "cross", None) is not None
    pool = [
        c
        for c in (pool if pool is not None else candidates(industries))
        if (encode is not None or c.kind == "rules_only") and (has_cross or not c.needs_cross)
    ]
    compared: dict[str, dict[str, Any]] = {}
    scores: dict[str, list[float]] = {}
    priors = {n: configs[n].classification.ml.expected_wrong_share for n in industries}
    for cand in pool:
        runs = [_cv(cand, d, encode, priors=priors) for d in draws]
        folds = [f for r in runs for f in r["folds"]]
        if any(f is None for f in folds):
            log(f"  cv {cand.name}: a fold lacked a class; left out")
            continue
        scores[cand.name] = [float(f) for f in folds]
        compared[cand.name] = {
            "candidate": cand.name,
            "kind": cand.kind,
            "features": cand.features if cand.kind != "rules_only" else None,
            "folds": len(folds),
            "train_pr_auc": float(np.mean([r["train_pr_auc"] for r in runs])),
            "seconds": float(sum(r["seconds"] for r in runs)),
        }
        log(
            f"  cv {cand.name}: PR-AUC {np.mean(folds):.4f} ({compared[cand.name]['seconds']:.0f}s)"
        )
    best, stats, cross_note = one_se_choice(scores, pool)
    for name, s in stats.items():
        compared[name].update(s)
        compared[name]["gap"] = compared[name]["train_pr_auc"] - s["mean"]
    top = max(stats, key=lambda n: (not n.startswith("rules"), stats[n]["mean"]))
    log(f"  best by mean: {top}; chosen by the one-SE rule: {best.name}")
    if cross_note:
        log(f"  {cross_note}")
    learning = [{"fraction": f, **_cv(best, draws[0], encode, f, priors)} for f in curve]
    for row in learning:
        vals = [v for v in row["folds"] if v is not None]
        row["pr_auc"] = float(np.mean(vals)) if vals else None

    # 3. fit on the first draw's training split
    started = time.perf_counter()
    model = best.fit(draws[0].rows, draws[0].y, encode)
    twin = None
    if best.kind != "rules_only":
        twin = best.text_only().fit(draws[0].rows, draws[0].y, encode)
    fit_seconds = time.perf_counter() - started

    # 4. per industry: cross-fitted calibration, the prior, and thresholds
    pool_ex, pool_raw, pool_twin = _calibration_pool(best, draws[0], cal_ex, model, twin, encode)
    per_industry: dict[str, IndustryModel] = {}
    cal_report: dict[str, Any] = {}
    for name in industries:
        idx = [i for i, e in enumerate(pool_ex) if e.industry == name]
        ex = [pool_ex[i] for i in idx]
        if len({e.label for e in ex}) < 2:
            log(f"  {name}: calibration pool lacks a class; skipped")
            continue
        noisy = _set(ex)
        truth = _set(ex, truth=True).y
        raw = pool_raw[idx]
        ml = configs[name].classification.ml
        noise, prior = ml.corpus.label_noise, ml.expected_wrong_share
        # p_clean, out of fold, from a calibrator with the label noise inside it
        oof = out_of_fold(raw, noisy.y, "noisy_platt", noisy.groups, noise=noise)
        calibrator = fit_calibrator(raw, noisy.y, "noisy_platt", noise)
        q = noise + (1 - 2 * noise) * oof  # the noisy label's probability, for its Brier
        cost = costs_of(
            [e.value_success for e in ex], [e.value_wrong for e in ex], band_cost_of(ml)
        )
        p_traffic = shift(oof, 0.0, prior)
        t = choose_thresholds(p_traffic, truth, cost, ml.min_precision, prior)
        # the twin gets its own calibrator on the same pool, for its leaning in the band
        twin_cal = (
            fit_calibrator(pool_twin[idx], noisy.y, "noisy_platt", noise)
            if pool_twin is not None
            else None
        )
        per_industry[name] = IndustryModel(calibrator, t, ml.features, noise, prior, twin_cal)
        cal_report[name] = {
            "examples": len(ex),
            "pool": {
                split: sum(e.split == split for e in ex) for split in ("train", "calibration")
            },
            "templates": len(set(noisy.groups)),
            "calibration": calibrator.method,
            "a": calibrator.fitted[0],
            "b": calibrator.fitted[1],
            "twin_a_b": list(twin_cal.fitted) if twin_cal is not None else None,
            "brier_oof_noisy": float(np.mean((q - noisy.y) ** 2)),
            "p_clean_range": [float(np.min(oof)), float(np.max(oof))],
            "band_cost": band_cost_of(ml),
            "label_noise": noise,
            "expected_wrong_share": prior,
            "lo": t.lo,
            "hi": t.hi,
            "automatic_wrong": t.automatic_wrong,
            "lean": t.lean,
            "expected_cost": t.expected_cost,
            "precision_wrong": t.precision_wrong,
            "band_share": t.band_share,
            "review_cost": ml.review_cost,
            "min_precision": ml.min_precision,
        }

    wrong_model = WrongModel(
        version="",
        model=model,
        text_only=twin,
        industries=per_industry,
        embedding=embedding if best.kind != "rules_only" else None,
        cross=cross if best.needs_cross else None,
    )
    wrong_model.version = model_version(best, wrong_model)

    # 5. the test split, once
    test_report = evaluate_test(wrong_model, test_ex, configs, encode, bootstrap_n)
    report = {
        "version": wrong_model.version,
        "chosen": best.name,
        "best_by_mean": top,
        "cross_encoder": cross_note,
        "embedding": wrong_model.embedding,
        "cross": wrong_model.cross,
        "draws": len(draws),
        "fit_seconds": fit_seconds,
        "corpus": {
            name: {
                split: sum(1 for e in corpora[name] if e.split == split)
                for split in ("train", "calibration", "test")
            }
            for name in industries
        },
        "review_labels_used": len(extra_training),
        "candidates": list(compared.values()),
        "learning_curve": learning,
        "calibration": cal_report,
        "test": test_report,
    }
    return Trained(wrong_model, report)


def model_version(best: Candidate, model: WrongModel) -> str:
    """The learner and feature set, then a hash of everything fitted (the model, its
    twin, and each industry's calibrator and thresholds): a retrain that changes any of
    them changes the version, so receipts and Review can tell models apart."""
    import joblib

    fitted = (
        best.name,
        model.model.fitted,
        model.text_only.fitted if model.text_only is not None else None,
        {
            n: (
                im.calibrator.method,
                im.calibrator.fitted,
                im.thresholds,
                im.prior,
                im.twin_calibrator.fitted if im.twin_calibrator is not None else None,
            )
            for n, im in sorted(model.industries.items())
        },
    )
    features = best.features if best.kind != "rules_only" else ""
    return f"{best.kind}{features}-{joblib.hash(fitted)[:8]}"


def _calibration_pool(
    best: Candidate,
    train: _Set,
    cal_ex: Sequence[Example],
    model: Candidate,
    twin: Candidate | None,
    encode: Encoder | None,
) -> tuple[list[Example], Any, Any]:
    """The examples and raw scores calibration fits on, for the model and its twin: each
    training example scored by copies fitted without its fold (the corpus's template
    folds, so without its templates), and each calibration example by the final ones."""
    import numpy as np

    folds = np.array([_fold_of(e, g) for e, g in zip(train.examples, train.groups, strict=True)])
    raw = np.zeros(len(train.examples))
    twin_raw = np.zeros(len(train.examples))
    for k in range(FOLDS):
        held = np.flatnonzero(folds == k)
        fit = np.flatnonzero(folds != k)
        if not len(held):
            continue
        rows_fit, rows_held = train.rows.take(fit.tolist()), train.rows.take(held.tolist())
        copy = Candidate(
            best.kind, dict(best.params), best.behaviour, list(best.industries), best.features
        )
        raw[held] = copy.fit(rows_fit, train.y[fit], encode).score(rows_held, encode)
        if twin is not None:
            text = best.text_only().fit(rows_fit, train.y[fit], encode)
            twin_raw[held] = text.score(rows_held, encode)
    cal = _set(cal_ex)
    pool_raw = np.concatenate([raw, np.asarray(model.score(cal.rows, encode), dtype=float)])
    pool_twin = (
        np.concatenate([twin_raw, np.asarray(twin.score(cal.rows, encode), dtype=float)])
        if twin is not None
        else None
    )
    return list(train.examples) + list(cal_ex), pool_raw, pool_twin


def evaluate_test(
    model: WrongModel,
    examples: Sequence[Example],
    configs: dict[str, IndustryConfig],
    encode: Encoder | None,
    bootstrap_n: int,
) -> dict[str, Any]:
    """Per industry, on the held-out templates, against the true labels: ROC-AUC (which
    does not depend on the prior), and PR-AUC, Brier, precision, recall, automatic
    share and money misattributed at the expected wrong share (importance weights),
    each with a cluster-bootstrap interval. The figures against the noisy labels are
    kept alongside."""
    import numpy as np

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
        p = np.asarray(im.adjust(im.calibrator(raw)), dtype=float)
        # the guard asks which way the text points, at the balanced prior: no shift
        twin_p = None if twin is None else np.asarray(twin, dtype=float)
        twin_prime = None if twin is None else im.twin_prime(twin_p)
        t = im.thresholds
        d = decisions(p, twin_p, t)
        ml = configs[name].classification.ml
        cost = costs_of(
            [e.value_success for e in ex], [e.value_wrong for e in ex], band_cost_of(ml)
        )
        y = data.y
        w = prior_weights(y, im.prior)
        pred = leanings(p, twin_p, t, twin_prime)
        guard_blocked = 0
        if twin_p is not None:
            plain = decisions(p, None, t)
            guard_blocked = int(((plain >= 0) & (d == -1)).sum())
        cas = cascade(y, d, cost, w)
        tp, fp = int(((d == 1) & (y == 1)).sum()), int(((d == 1) & (y == 0)).sum())
        exact = precision_at_share(tp, int((y == 1).sum()), fp, int((y == 0).sum()), im.prior)
        classes = per_class(y, pred)
        out[name] = {
            "examples": len(ex),
            "templates": len(set(data.groups)),
            "expected_wrong_share": im.prior,
            "roc_auc": roc_auc(y, p),
            "pr_auc": pr_auc(y, p, w),
            "brier": brier(y, p, w),
            "per_class": {k: v for k, v in classes.items() if k != "confusion"},
            "confusion": classes["confusion"],
            "cascade": cas,
            "guard_blocked": guard_blocked,
            "reliability": reliability(y, p, w=w),
            "intervals": _intervals(y, p, w, d, cost, data.groups, bootstrap_n),
            "precision_wrong_exact": {
                "interval": list(exact) if exact else None,
                "true_positives": tp,
                "false_positives": fp,
                "wrong": int((y == 1).sum()),
                "success": int((y == 0).sum()),
            },
            "currency": configs[name].currency,
            "labels": "true",
            "at": "expected wrong share",
            "against_noisy_labels": {
                "pr_auc": pr_auc(noisy, p, prior_weights(noisy, im.prior)),
                "cascade": cascade(noisy, d, cost, prior_weights(noisy, im.prior)),
            },
            "fingerprint": fingerprint(ex),
        }
    return out


def _intervals(
    y: Any, p: Any, w: Any, d: Any, cost: Any, groups: list[str], n: int
) -> dict[str, tuple[float, float] | None]:
    """95% cluster-bootstrap intervals (resampling reply templates) for the key figures,
    at the expected wrong share."""
    import numpy as np

    def at(i: Any) -> dict[str, Any]:
        return cascade(y[i], d[i], _take(cost, i), w[i])

    figures: dict[str, Any] = {
        "roc_auc": lambda i: roc_auc(y[i], p[i]),
        "pr_auc": lambda i: pr_auc(y[i], p[i], w[i]),
        "brier": lambda i: brier(y[i], p[i], w[i]),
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
