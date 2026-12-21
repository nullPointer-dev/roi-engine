"""Evaluate the LLM judge on its sample of the frozen test split (`make evaluate-judge`).

Runs from the committed cache (`models/judge_cache.jsonl`), with no key and no network.
The sample is `models/judge_sample.json` (scripts/judge_data.py): 120 items per text
industry, stratified by journey and true label. Writes `models/judge_metrics.json`:

- **The judge alone**, against each item's true label: accuracy, and precision, recall
  and F1 by class, with exact 95% intervals on items (Clopper-Pearson; F1's from the
  bounds on precision and recall), and the number of reply templates the sample covers
  (items from one template are correlated, so the intervals are optimistic); per
  industry, and per answering model.
- **Agreement with the classifier's leaning**, overall and in its uncertain band, and
  the judge's accuracy where the two agree.
- **The cascade with and without the judge** at the industry's expected wrong share
  (`classification.ml.expected_wrong_share`): the sampled items are weighted to the test
  split's mix of journey and label, then to that prior. Reported: the share decided
  automatically, the precision of automatic wrong calls, the money misattributed per
  1,000 replies, and the share left for review.
- **Tokens per item**, including reasoning.

Until the classifier is retrained on this corpus, its figures here are provisional:
the model in `models/` was trained before the templates grew, and its training split
may hold templates that are now in this test split. The judge's own figures are not
affected.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from judge_data import TestSplit, load_sample, test_splits
from roi_api.services.judge import PROMPT_VERSION, Answer, read_cache
from roi_engine.ml.evaluation import decisions, leanings, per_class
from roi_engine.ml.model import costs_of, load, make_rows
from train import encoder


def exact(k: int, n: int) -> list[float] | None:
    """The 95% Clopper-Pearson interval for k successes in n items: exact, so it stays
    honest at 120 of 120 (0.970 to 1.000), where a bootstrap collapses to a point."""
    if n <= 0:
        return None
    from scipy.stats import beta

    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def _f1(p: float, r: float) -> float:
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def judge_alone(y: Any, jy: Any, groups: list[str]) -> dict[str, Any]:
    """Accuracy, and precision, recall and F1 by class, each with an exact interval on
    items (Clopper-Pearson). F1's interval comes from the bounds on precision and recall.
    Items from one reply template are correlated, so these intervals are optimistic; the
    number of templates the sample covers is reported with them."""
    n = len(y)
    right = int((y == jy).sum())
    out: dict[str, Any] = {
        "items": n,
        "templates": len(set(groups)),
        "interval": "clopper-pearson",
        "accuracy": right / n if n else None,
        "accuracy_counts": [right, n],
        "accuracy_interval": exact(right, n),
    }
    classes = per_class(y, jy)
    for name, label in (("success", 0), ("wrong", 1)):
        tp = int(((jy == label) & (y == label)).sum())
        called = int((jy == label).sum())
        actual = int((y == label).sum())
        p_iv, r_iv = exact(tp, called), exact(tp, actual)
        f1_iv = (
            [round(_f1(p_iv[0], r_iv[0]), 4), round(_f1(p_iv[1], r_iv[1]), 4)]
            if p_iv and r_iv
            else None
        )
        out[name] = {
            **{k: classes[name][k] for k in ("precision", "recall", "f1")},
            "counts": {"right": tp, "called": called, "actual": actual},
            "intervals": {"precision": p_iv, "recall": r_iv, "f1": f1_iv},
        }
    out["confusion"] = classes["confusion"]
    return out


def weighted_cascade(y: Any, final: Any, w: Any, swing: Any) -> dict[str, Any]:
    """Shares and money under importance weights: final is 1 wrong, 0 success, -1 review."""
    auto = final >= 0
    called = final == 1
    total = float(w.sum())
    mistakes = auto & (final != y)
    return {
        "automatic": float(w[auto].sum() / total),
        "precision_wrong": float(w[called & (y == 1)].sum() / w[called].sum())
        if called.any()
        else None,
        "accuracy_automatic": float(w[auto & (final == y)].sum() / w[auto].sum())
        if auto.any()
        else None,
        "misattributed_per_1000": float(1000 * (w[mistakes] * swing[mistakes]).sum() / total),
        "review": float(w[~auto].sum() / total),
    }


def evaluate(
    split: TestSplit,
    rows: list[dict[str, Any]],
    cache: dict[str, Answer],
    classifier: Any,
    encode: Any,
) -> dict[str, Any]:
    ex = [split.examples[r["index"]] for r in rows]
    keys = [split.item(e)[1].key for e in ex]
    models = split.judge.models  # an answer from a model no longer listed is not counted
    answers = [a if (a := cache.get(k)) is not None and a.model in models else None for k in keys]
    answered = np.array([a is not None for a in answers])
    y = np.array([1 if e.true_label == "wrong" else 0 for e in ex])
    jy = np.array([1 if a is not None and a.label == "wrong" else 0 for a in answers])
    groups = [f"{e.reply_template}" for e in ex]
    out: dict[str, Any] = {
        "sample": len(ex),
        "answered": int(answered.sum()),
        "prompt_version": PROMPT_VERSION,
    }
    if not answered.any():
        return out
    a_ix = np.flatnonzero(answered)
    ga = [groups[i] for i in a_ix]
    out["judge"] = judge_alone(y[a_ix], jy[a_ix], ga)
    answered_by = Counter(a.model for a in answers if a is not None)
    out["model"] = answered_by.most_common(1)[0][0]
    out["by_model"] = {
        m: {
            "items": n,
            "accuracy": float(
                np.mean([y[i] == jy[i] for i in a_ix if answers[i].model == m])  # type: ignore[union-attr]
            ),
        }
        for m, n in answered_by.most_common()
    }
    got = [a for a in answers if a is not None]
    out["tokens_per_item"] = {
        "in": float(np.mean([a.tokens_in for a in got])),
        "out": float(np.mean([a.tokens_out for a in got])),
        "reasoning": float(np.mean([a.reasoning_tokens for a in got])),
    }

    # the classifier on the same items
    name = split.name
    if classifier is None or name not in classifier.model.industries:
        return out
    model = classifier.model
    raw, twin = model.raw(
        make_rows([(e.industry, e.request, e.reply, e.behaviour) for e in ex]), encode
    )
    im = model.industries[name]
    # p' at the expected share, as the thresholds and the leaning are set (the same
    # steps as training's evaluate_test and the API's classifier)
    p = np.asarray(im.adjust(im.calibrator(raw)), dtype=float)
    twin_p = None if twin is None else np.asarray(twin, dtype=float)
    twin_prime = None if twin_p is None else im.twin_prime(twin_p)
    d = decisions(p, twin_p, im.thresholds)
    leaning = leanings(p, twin_p, im.thresholds, twin_prime)
    band = d == -1
    agree = answered & (jy == leaning)
    out["classifier_provisional"] = True
    out["agreement"] = float(agree[answered].mean())
    out["agreement_in_band"] = (
        float(agree[band & answered].mean()) if (band & answered).any() else None
    )
    out["accuracy_where_agree"] = float((jy[agree] == y[agree]).mean()) if agree.any() else None
    out["band_share_in_sample"] = float(band.mean())

    # weights: to the test split's mix of journey and label, then to the prior
    pi = split.cfg.classification.ml.expected_wrong_share
    cells = Counter((split.journey(e), e.true_label) for e in split.examples)
    picked = Counter((r["journey"], r["true_label"]) for r in rows)
    w = np.array(
        [
            cells[(r["journey"], r["true_label"])] / picked[(r["journey"], r["true_label"])]
            for r in rows
        ]
    )
    share = float(np.mean([e.true_label == "wrong" for e in split.examples]))
    if pi is not None:
        w = w * np.where(y == 1, pi / share, (1 - pi) / (1 - share))
    swing = costs_of([e.value_success for e in ex], [e.value_wrong for e in ex], 0.0).false_wrong
    with_judge = d.copy()
    with_judge[band & agree] = jy[band & agree]
    out["expected_wrong_share"] = pi
    out["currency"] = split.cfg.currency
    out["cascade_without_judge"] = weighted_cascade(y, d, w, swing)
    out["cascade"] = weighted_cascade(y, with_judge, w, swing)
    out["cascade"]["accuracy"] = out["cascade"]["accuracy_automatic"]
    jc = split.judge
    out["cost"] = {
        "currency": jc.currency,
        "per_call": 0.0
        if not (jc.price_in or jc.price_out)
        else float(
            np.mean([(a.tokens_in * jc.price_in + a.tokens_out * jc.price_out) / 1e6 for a in got])
        ),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--no-classifier", action="store_true", help="the judge alone")
    args = parser.parse_args()
    splits = test_splits(args.configs)
    sample = load_sample(args.models, splits)
    cache = read_cache(args.models / "judge_cache.jsonl")
    classifier = encode = None
    if not args.no_classifier:
        classifier = load(args.models, None)
        if classifier is not None and classifier.model.embedding:
            encode = encoder(classifier.model.embedding, getattr(classifier.model, "cross", None))
    report: dict[str, Any] = {"prompt_version": PROMPT_VERSION, "industries": {}}
    for name, s in sorted(sample.items()):
        r = evaluate(splits[name], s["items"], cache, classifier, encode)
        report["industries"][name] = r
        if "judge" not in r:
            print(f"{name}: 0 of {r['sample']} sampled items judged yet")
            continue
        j = r["judge"]
        line = (
            f"{name}: {r['answered']} of {r['sample']} judged, accuracy {j['accuracy']:.3f}, "
            f"F1 on wrong {j['wrong']['f1']:.2f}"
        )
        if "cascade" in r:
            line += (
                f"; at {r['expected_wrong_share']:.1%} wrong: automatic "
                f"{r['cascade_without_judge']['automatic']:.0%} without the judge, "
                f"{r['cascade']['automatic']:.0%} with it"
            )
        print(line)
    out = args.models / "judge_metrics.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
