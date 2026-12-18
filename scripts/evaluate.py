"""Evaluate the whole classification chain on the held-out set: rules, loop detection
and the classifier, against each transaction's true outcome.

    uv run python scripts/evaluate.py         # writes models/metrics.json

The hold-out set is every transaction whose reply was written from a template in the
classifier's test split (docs/ml.md), plus a stable quarter of the transactions with
no reply text. Served at GET /ml/metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ml_data import industries
from roi_engine.loops.embedding import load_similarity, similarity_name
from roi_engine.ml.corpus import template_splits
from roi_engine.ml.metrics import evaluate
from roi_engine.ml.model import load
from roi_engine.ml.text import held_out
from roi_engine.models import State
from roi_engine.pipeline import score_batch

DRIFT = 0.02
"""Review warns when the assumed share is more than this outside EM's interval."""


def kind_of(r: Any) -> str:
    """How a wrong call was made: by a rule, in the band (a leaning that waits for the
    judge or a person), or automatically by the classifier."""
    if r.method.value == "rule":
        return "rule"
    if r.status.value == "needs_review" or r.method.value in ("judge", "human"):
        return "band"
    return "automatic"


def _em_by_month(
    months: dict[str, list[tuple[float, bool]]], prior: float | None
) -> list[dict[str, Any]]:
    """Per month: EM's estimate of the wrong share and its interval, against the truth."""
    from roi_engine.ml.model import estimate_prior, prior_interval

    by_month = []
    for m, v in sorted(months.items()):
        pc = [p for p, _ in v]
        est = estimate_prior(pc, start=prior or 0.5)
        iv = prior_interval(pc, est) if est is not None else None
        by_month.append(
            {
                "month": m,
                "replies": len(v),
                "true_share": sum(w for _, w in v) / len(v),
                "estimated": est,
                "interval": list(iv) if iv else None,
                "assumed": prior,
            }
        )
    return by_month


def checks(ind: Any, test: dict[str, Any], closed: dict[str, Any], models: Path) -> dict[str, Any]:
    """Two checks of the classifier on simulated traffic, which is already at the real
    share of wrong replies:
    - wrong calls on the held-out transactions, split by how they were made; the
      precision of the automatic ones, with a Wilson interval, is checked against the
      corpus test split's exact interval at the expected share (Clopper-Pearson); where
      the industry's automatic wrong calls are off, the check is not applicable (None);
    - each month's wrong share estimated by EM from the replies the classifier read,
      with its interval, against the share the simulator wrote."""
    from collections import defaultdict

    from roi_engine.ml.evaluation import wilson
    from roi_engine.ml.model import unshift
    from roi_engine.models import Outcome

    cfg = ind.latest.config
    prior = cfg.classification.ml.expected_wrong_share
    kinds: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # calls, right
    true_wrong = 0
    auto_right = 0
    read = 0  # held-out replies the classifier read
    in_band = 0
    for txn, row in test.items():
        r = closed.get(txn)
        if r is None:
            continue
        is_wrong = cfg.outcome_of(row["outcome"]) is Outcome.WRONG
        true_wrong += is_wrong
        if r.p_wrong is not None:
            read += 1
            in_band += kind_of(r) == "band"
        if r.outcome is not Outcome.WRONG:
            continue
        kind = kind_of(r)
        kinds[kind][0] += 1
        kinds[kind][1] += is_wrong
        auto_right += kind == "automatic" and is_wrong
    calls, right = kinds["automatic"]
    interval = wilson(right, calls)
    clf_report = json.loads((models / "classifier_metrics.json").read_text())
    exact = (
        clf_report.get("test", {})
        .get(ind.name, {})
        .get("precision_wrong_exact", {})
        .get("interval")
    )
    precision = right / calls if calls else None
    # an industry whose automatic wrong calls are switched off (the nested check, or no
    # threshold precise enough) has no traffic precision to check: not applicable
    cal = clf_report.get("calibration", {}).get(ind.name, {})
    calls_on = bool(cal.get("automatic_wrong", True))
    months: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    for txn, r in closed.items():
        if r.p_wrong is None:
            continue
        truth = ind.generated.truth.get(txn)
        wrong = truth is not None and cfg.outcome_of(truth["outcome"]) is Outcome.WRONG
        months[r.ts.strftime("%Y-%m")].append((float(unshift(r.p_wrong, prior)), wrong))
    by_month = _em_by_month(months, prior)
    # the same on held-out templates only: a model that remembers its training
    # templates reads them better than it would read new wording
    held: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    for txn in test:
        r = closed.get(txn)
        if r is None or r.p_wrong is None:
            continue
        truth = ind.generated.truth.get(txn)
        wrong = truth is not None and cfg.outcome_of(truth["outcome"]) is Outcome.WRONG
        held[r.ts.strftime("%Y-%m")].append((float(unshift(r.p_wrong, prior)), wrong))
    held_out_months = _em_by_month(held, prior)

    # EM checked against the share the simulator wrote, on all traffic and on held-out
    # templates only: where it misses by more than the warning's 2 points in either, the
    # API shows its estimate without the warning
    gaps = [
        max(m["true_share"] - m["interval"][1], m["interval"][0] - m["true_share"], 0.0)
        for m in [*by_month, *held_out_months]
        if m["interval"]
    ]
    return {
        "em": {
            "worst_gap": float(max(gaps)) if gaps else None,
            "misses": bool(gaps) and float(max(gaps)) > DRIFT,
        },
        "automatic": {
            "calls": calls,
            "right": right,
            "precision": precision,
            "interval": list(interval) if interval else None,
            "recall": auto_right / true_wrong if true_wrong else None,
            "source": "held-out simulated traffic",
        },
        "band": {
            "calls": kinds["band"][0],
            "right": kinds["band"][1],
            "precision": kinds["band"][1] / kinds["band"][0] if kinds["band"][0] else None,
            "replies": in_band,
            "share": in_band / read if read else None,
        },
        "classified": read,
        "rule": {"calls": kinds["rule"][0], "right": kinds["rule"][1]},
        "true_wrong": true_wrong,
        "test_interval_at_prior": exact,
        "automatic_wrong_on": calls_on,
        "inside": (
            (bool(exact) and precision is not None and exact[0] <= precision <= exact[1])
            if calls_on
            else None
        ),
        "prior_by_month": by_month,
        "prior_by_month_held_out": held_out_months,
    }


HARD = "hard_templates.json"


def hard_templates(
    ind: Any, closed: dict[str, Any], split_of: dict[str, str]
) -> list[dict[str, Any]]:
    """Every correct-reply template, over all of the simulated traffic (every split),
    hardest first: ranked by how much they add to EM's estimate of
    the wrong share (the sum, over their replies, of P(wrong) at the true share), with
    their mean p_clean and how often they go to the band or are called wrong."""
    from collections import defaultdict

    from roi_engine.ml.model import unshift
    from roi_engine.models import Outcome

    cfg = ind.latest.config
    prior = cfg.classification.ml.expected_wrong_share
    rows = []
    for txn, r in closed.items():
        if r.p_wrong is None:
            continue
        truth = ind.generated.truth.get(txn)
        wrong = truth is not None and cfg.outcome_of(truth["outcome"]) is Outcome.WRONG
        rows.append((float(unshift(r.p_wrong, prior)), wrong, truth, r))
    if not rows:
        return []
    share = sum(w for _, w, _, _ in rows) / len(rows)
    groups: dict[str, list[tuple[float, float, Any]]] = defaultdict(list)
    for pc, wrong, truth, r in rows:
        if wrong or truth is None or not truth["template"]:
            continue
        q = share * pc / (share * pc + (1 - share) * (1 - pc)) if 0 < pc < 1 else pc
        groups[truth["template"]].append((pc, q, r))
    out = []
    for template, v in groups.items():
        n = len(v)
        band = [r for _, _, r in v if kind_of(r) == "band"]
        out.append(
            {
                "template": template,
                "split": split_of.get(template),
                "replies": n,
                "p_clean": sum(pc for pc, _, _ in v) / n,
                "em_excess": sum(q for _, q, _ in v),
                "band": len(band) / n,
                "band_leaning_wrong": sum(r.outcome is Outcome.WRONG for r in band) / n,
                "called_wrong": sum(
                    kind_of(r) == "automatic" and r.outcome is Outcome.WRONG for _, _, r in v
                )
                / n,
            }
        )
    out.sort(key=lambda x: -x["em_excess"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument(
        "--scale", type=float, default=1.0, help="1 for a bigger held-out set; the demo is 0.25"
    )
    args = parser.parse_args()
    similarity = load_similarity()
    classifier = load(args.models, getattr(similarity, "vectors", None))
    report: dict[str, Any] = {}
    hard: dict[str, Any] = {}
    for ind in industries(args.configs, args.scale):
        if classifier is None or ind.name not in classifier.model.industries:
            print(f"{ind.name}: no trained model, skipped")
            continue
        # the corpus's own split of each template: an answer takes its question's split
        split_of = template_splits(ind.name, ind.latest.config)
        test = {
            txn: row
            for txn, row in ind.generated.truth.items()
            if (
                split_of.get(row["template"]) == "test"
                if row["template"]
                else held_out(txn, ind.name)
            )
        }
        cfg = ind.latest.config
        results = score_batch(
            ind.generated.events,
            {ind.name: ind.versions},
            now=ind.end,
            classifier=classifier,
            similarity=similarity,
        ).results
        closed = {r.transaction_id: r for r in results if r.state is State.CLOSED}
        truth = {t: cfg.outcome_of(row["outcome"]).value for t, row in test.items() if t in closed}
        decided = {t: closed[t].outcome.value for t in truth}
        methods = {t: closed[t].method.value for t in truth}
        metrics = evaluate(truth, decided, methods)
        metrics["model"] = classifier.model.version
        metrics["loop_similarity"] = similarity_name(similarity)
        metrics["held_out_templates"] = len({r["template"] for r in test.values() if r["template"]})
        metrics["scale"] = args.scale
        metrics["checks"] = checks(ind, test, closed, args.models)
        report[ind.name] = metrics
        hard[ind.name] = hard_templates(ind, closed, split_of)
        print(
            f"{ind.name}: {metrics['transactions']:,} held out, "
            f"accuracy {metrics['accuracy']:.3f}, macro F1 {metrics['macro_f1']:.3f}, wrong recall "
            f"{metrics['per_class']['wrong']['recall']:.2f}"
        )
    args.models.mkdir(parents=True, exist_ok=True)
    (args.models / "metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (args.models / HARD).write_text(json.dumps(hard, indent=2) + "\n")
    print(f"wrote {args.models / 'metrics.json'} and {args.models / HARD}")


if __name__ == "__main__":
    main()
