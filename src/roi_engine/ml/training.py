"""Train, choose, calibrate, threshold and evaluate the wrong classifier.

The order is the method's guarantee:
1. Generate each text industry's corpus (`corpus.generate`), split by template. The
   training split is drawn three times (three seeds); calibration and test once.
2. On the **training split only**, every candidate is scored by repeated
   cross-validation: the 3 draws times the corpus's 5 template folds. Candidates are
   fitted on the noisy labels and **scored against the true labels** (the audited
   labels thresholds and the test split use): at a low wrong share, label noise caps
   PR-AUC against noisy labels (`noise_cap`) and hides the false calls at the top of the
   ranking. In each fold PR-AUC is computed **per industry**, at that industry's
   expected wrong share, and the fold's score is their mean: deployment never ranks
   one industry's replies against another's. The draws share each fold's held-out
   templates, so they are averaged within the fold and the standard error is the
   K-fold one over the 5 fold means (sd / sqrt 5), paired across candidates. The
   **one-standard-error rule** (Hastie, Tibshirani and Friedman, *The Elements of
   Statistical Learning*, section 7.10) takes the simplest candidate whose paired
   difference from the best is within one standard error of that difference. A
   cross-encoder must beat the best candidate without one by more than one standard
   error to be considered at all, because it costs memory and time at scoring. (Sets
   AX and D carry it.)
   A **nested precision check** is computed for every candidate but never chooses:
   per fold, the calibrator and thresholds are fitted on the other folds' out-of-fold
   scores and applied to the fold, and the automatic wrong calls are pooled over folds
   and draws at the expected share. For the chosen model it is the per-industry switch
   for automatic wrong calls (step 4).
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
   Where the chosen model's nested precision falls below `min_precision`, that
   industry makes no automatic wrong calls, and only lo is chosen.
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


@dataclass(slots=True, frozen=True)
class Policy:
    """What the nested precision check needs from an industry's config."""

    noise: float
    prior: float | None
    min_precision: float
    band_cost: float


def _per_industry(
    examples: Sequence[Example], y: Any, p: Any, w: Any | None
) -> dict[str, float | None]:
    """PR-AUC per industry (each at its own share when `w` carries the share weights):
    deployment never ranks one industry's replies against another's, since each has
    its own calibrator and thresholds."""
    import numpy as np

    names = np.array([e.industry for e in examples])
    out: dict[str, float | None] = {}
    for name in sorted(set(names.tolist())):
        m = names == name
        out[name] = pr_auc(y[m], p[m], None if w is None else w[m])
    return out


def _mean_of(by_industry: dict[str, float | None]) -> float | None:
    vals = [v for v in by_industry.values() if v is not None]
    return float(sum(vals) / len(vals)) if vals else None


def _nested_calls(
    raw: Any,
    folds: Any,
    examples: Sequence[Example],
    noisy: Any,
    policies: dict[str, Policy],
) -> dict[str, dict[str, float]]:
    """The precision check that can fail. For each template fold k and industry, the
    calibrator and thresholds are fitted as training fits them (noise-aware Platt, then
    thresholds on the template-grouped out-of-fold calibrated scores at the expected
    share, against the true labels) but on the other folds' out-of-fold scores only,
    then applied to fold k. Returns, per industry, the automatic wrong calls summed over
    folds: weighted to the expected share (`called`, `right`, `wrong`) and as counts."""
    import numpy as np

    names = np.array([e.industry for e in examples])
    truth = np.array([1 if e.true_label == "wrong" else 0 for e in examples])
    groups = np.array([f"{e.industry}:{e.reply_template}" for e in examples])
    out: dict[str, dict[str, float]] = {}
    for name, pol in policies.items():
        acc = {"called": 0.0, "right": 0.0, "wrong": 0.0, "calls": 0.0, "right_calls": 0.0}
        for k in range(FOLDS):
            fit = np.flatnonzero((names == name) & (folds != k) & ~np.isnan(raw))
            held = np.flatnonzero((names == name) & (folds == k) & ~np.isnan(raw))
            if not len(held) or len(set(noisy[fit].tolist())) < 2 or truth[fit].min() == 1:
                continue
            oof = out_of_fold(
                raw[fit], noisy[fit], "noisy_platt", groups[fit].tolist(), noise=pol.noise
            )
            ex = [examples[int(i)] for i in fit]
            cost = costs_of(
                [e.value_success for e in ex], [e.value_wrong for e in ex], pol.band_cost
            )
            t = choose_thresholds(
                shift(oof, 0.0, pol.prior), truth[fit], cost, pol.min_precision, pol.prior
            )
            calibrator = fit_calibrator(raw[fit], noisy[fit], "noisy_platt", pol.noise)
            p = shift(calibrator(raw[held]), 0.0, pol.prior)
            y = truth[held]
            w = _share_of(y, pol.prior)
            call = p >= t.hi
            acc["called"] += float(w[call].sum())
            acc["right"] += float(w[call & (y == 1)].sum())
            acc["wrong"] += float(w[y == 1].sum())
            acc["calls"] += float(call.sum())
            acc["right_calls"] += float((call & (y == 1)).sum())
        out[name] = acc
    return out


def _share_of(y: Any, prior: float | None) -> Any:
    """`prior_weights`, safe when a fold holds only one class."""
    import numpy as np

    if prior is None or y.min() == y.max():
        return np.ones(len(y))
    return prior_weights(y, prior)


def _cv(
    cand: Candidate,
    data: _Set,
    encode: Encoder | None,
    fraction: float = 1.0,
    priors: dict[str, float | None] | None = None,
    policies: dict[str, Policy] | None = None,
) -> dict[str, Any]:
    """K-fold on the corpus's template folds. Candidates are fitted on the noisy labels,
    as real labels are noisy, and scored against the true labels (the audited labels
    `choose_thresholds` and the test split use): at a low wrong share, symmetric label
    noise caps PR-AUC against noisy labels near `noise_cap`, under which it barely sees
    the false calls at the top of the ranking that precision depends on.

    Per fold, the validation PR-AUC of each industry (at its expected wrong share with
    `priors`) and their mean, which is the fold's score; the same against the noisy
    labels, for the record; the mean training PR-AUC against the true labels (the gap
    shows memorising); and the time it took. With `policies`, also the nested precision
    check on the out-of-fold scores (`_nested_calls`)."""
    import numpy as np

    rng = np.random.default_rng(0)
    truth = _truth(data.examples)
    val: list[float | None] = []
    by_ind: list[dict[str, float | None]] = []
    noisy_val: list[float | None] = []
    noisy_by_ind: list[dict[str, float | None]] = []
    fit: list[float] = []
    started = time.perf_counter()
    folds = np.array([_fold_of(e, g) for e, g in zip(data.examples, data.groups, strict=True)])
    raw = np.full(len(data.examples), np.nan)
    for k in range(FOLDS):
        train_idx = np.flatnonzero(folds != k).tolist()
        val_idx = np.flatnonzero(folds == k).tolist()
        if not val_idx:
            val.append(None)
            by_ind.append({})
            noisy_val.append(None)
            noisy_by_ind.append({})
            continue
        if fraction < 1.0:
            kept = sorted({data.groups[i] for i in train_idx})
            keep = set(rng.choice(kept, max(2, int(len(kept) * fraction)), replace=False))
            train_idx = [i for i in train_idx if data.groups[i] in keep]
        y_train = data.y[train_idx]
        if y_train.min() == y_train.max():
            val.append(None)
            by_ind.append({})
            noisy_val.append(None)
            noisy_by_ind.append({})
            continue
        c = Candidate(
            cand.kind, dict(cand.params), cand.behaviour, list(cand.industries), cand.features
        )
        c.fit(data.rows.take(train_idx), y_train, encode)
        ex_val = [data.examples[i] for i in val_idx]
        ex_fit = [data.examples[i] for i in train_idx]
        t_val, t_fit = truth[val_idx], truth[train_idx]
        w_val = share_weights(ex_val, t_val, priors) if priors else None
        w_fit = share_weights(ex_fit, t_fit, priors) if priors else None
        s_val = np.asarray(c.score(data.rows.take(val_idx), encode), dtype=float)
        raw[val_idx] = s_val
        scores = _per_industry(ex_val, t_val, s_val, w_val)
        by_ind.append(scores)
        val.append(_mean_of(scores))
        n_val = data.y[val_idx]
        w_noisy = share_weights(ex_val, n_val, priors) if priors else None
        noisy = _per_industry(ex_val, n_val, s_val, w_noisy)
        noisy_by_ind.append(noisy)
        noisy_val.append(_mean_of(noisy))
        s_fit = np.asarray(c.score(data.rows.take(train_idx), encode), dtype=float)
        f = _mean_of(_per_industry(ex_fit, t_fit, s_fit, w_fit))
        if f is not None:
            fit.append(f)
    out: dict[str, Any] = {
        "folds": val,
        "by_industry": by_ind,
        "noisy_folds": noisy_val,
        "noisy_by_industry": noisy_by_ind,
        "train_pr_auc": float(np.mean(fit)) if fit else None,
    }
    if policies is not None:
        out["calls"] = _nested_calls(raw, folds, data.examples, data.y, policies)
    out["seconds"] = time.perf_counter() - started
    return out


def _truth(examples: Sequence[Example]) -> Any:
    import numpy as np

    return np.array([1 if e.true_label == "wrong" else 0 for e in examples])


def noise_cap(prior: float, noise: float) -> float:
    """The precision a perfect ranker reaches against labels with symmetric noise
    `noise`, at a wrong share `prior`: among the truly wrong replies it ranks first, a
    share `noise` carry a success label, and at a low share they outweigh the rest,
    prior (1 - noise) / (prior (1 - noise) + (1 - prior) noise). PR-AUC against noisy
    labels sits near it whatever the ranking does at the top."""
    return prior * (1 - noise) / (prior * (1 - noise) + (1 - prior) * noise)


def nested_precision(calls: dict[str, float]) -> float | None:
    """Precision of the automatic wrong calls at the expected share; None without calls."""
    return calls["right"] / calls["called"] if calls["called"] > 0 else None


def passes(calls: dict[str, float], min_precision: float) -> bool:
    """Whether an industry keeps automatic wrong calls: its nested precision at the
    expected share reaches `min_precision` (no nested calls: nothing to fail)."""
    prec = nested_precision(calls)
    return prec is None or prec >= min_precision


def one_se_choice(
    scores: dict[str, list[float]],
    pool: Sequence[Candidate],
) -> tuple[Candidate, dict[str, dict[str, float]], str | None]:
    """The simplest candidate within one standard error of the best.

    `scores` are each candidate's per-fold scores, one per template fold (the draws
    already averaged within a fold: draws share their held-out templates, so their
    scores are not independent). Differences are paired by fold and their standard
    error is the K-fold one, sd / sqrt(K) (ESL section 7.10).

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
    policies = {
        n: Policy(
            configs[n].classification.ml.corpus.label_noise,
            configs[n].classification.ml.expected_wrong_share,
            configs[n].classification.ml.min_precision,
            band_cost_of(configs[n].classification.ml),
        )
        for n in industries
    }
    for cand in pool:
        runs = [_cv(cand, d, encode, priors=priors, policies=policies) for d in draws]
        grid = [r["folds"] for r in runs]  # draws x folds
        if any(f is None for row in grid for f in row):
            log(f"  cv {cand.name}: a fold lacked a class; left out")
            continue
        # the draws share each fold's held-out templates: average them within the fold
        fold_means = np.mean(np.asarray(grid, dtype=float), axis=0)
        scores[cand.name] = [float(f) for f in fold_means]
        noisy_grid = [r["noisy_folds"] for r in runs]
        noisy_means = (
            np.mean(np.asarray(noisy_grid, dtype=float), axis=0)
            if not any(f is None for row in noisy_grid for f in row)
            else None
        )
        calls = {
            n: {k: float(sum(r["calls"][n][k] for r in runs)) for k in runs[0]["calls"][n]}
            for n in industries
        }
        check = {
            n: {
                "precision": nested_precision(c),
                "recall": c["right"] / c["wrong"] if c["wrong"] > 0 else None,
                "calls": int(c["calls"]),
                "right_calls": int(c["right_calls"]),
                "min_precision": policies[n].min_precision,
                "passes": passes(c, policies[n].min_precision),
            }
            for n, c in calls.items()
        }
        compared[cand.name] = {
            "candidate": cand.name,
            "kind": cand.kind,
            "features": cand.features if cand.kind != "rules_only" else None,
            "folds": len(fold_means),
            "draws": len(runs),
            "fold_scores": [float(f) for f in fold_means],
            "scores": [r["by_industry"] for r in runs],  # draw x fold x industry, true labels
            "noisy_mean": float(noisy_means.mean()) if noisy_means is not None else None,
            "noisy_fold_scores": (
                [float(f) for f in noisy_means] if noisy_means is not None else None
            ),
            "noisy_scores": [r["noisy_by_industry"] for r in runs],
            "precision_check": check,  # for the record: it switches calls, never chooses
            "train_pr_auc": float(np.mean([r["train_pr_auc"] for r in runs])),
            "seconds": float(sum(r["seconds"] for r in runs)),
        }
        failed = [n for n in industries if not check[n]["passes"]]
        log(
            f"  cv {cand.name}: PR-AUC {np.mean(fold_means):.4f} against true labels"
            f"{'' if not failed else '; nested check fails in ' + ', '.join(failed)}"
            f" ({compared[cand.name]['seconds']:.0f}s)"
        )
    best, stats, cross_note = one_se_choice(scores, pool)
    chosen_check = compared[best.name]["precision_check"]
    for name, s in stats.items():
        compared[name].update(s)
        compared[name]["gap"] = compared[name]["train_pr_auc"] - s["mean"]
        compared[name]["ratio"] = s["diff_from_best"] / s["diff_se"] if s["diff_se"] > 0 else 0.0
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
        # the chosen model's nested check is the switch for automatic wrong calls: where
        # its out-of-fold precision at the share falls short, nothing is called wrong
        # automatically, and lo is re-chosen for that
        nested = chosen_check.get(name)
        calls_on = nested is None or bool(nested["passes"])
        t = choose_thresholds(
            p_traffic, truth, cost, ml.min_precision, prior, automatic_wrong=calls_on
        )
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
            "automatic_wrong_switch": "on" if calls_on else "off",
            "nested": nested,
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
        cas = cascade(y, d, cost, w, lean=pred)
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
