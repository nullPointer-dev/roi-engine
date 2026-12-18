"""Evaluate the LLM judge on the classifier's held-out test split.

    uv run python scripts/evaluate_judge.py      # needs OPENROUTER_API_KEY, or a full cache

The same corpus and test templates as scripts/train.py. For every test example the
judge is asked (answers come from models/judge_cache.jsonl when cached, so a re-run
costs nothing), and the report gives, per industry:
- the judge alone: precision, recall and F1 by class, PR-AUC from its confidence;
- how often it agrees with the classifier's leaning, overall and in the band;
- the cascade with the judge: what is decided automatically (the classifier outside
  the band, the judge inside it when the two agree), how accurate that is, and what
  still goes to a person;
- what the judge costs, per call and per 1,000 transactions scored.

Writes models/judge_metrics.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from roi_api.services.judge import OpenRouterJudge, from_env
from roi_engine import load_dir, resolve
from roi_engine.compiled import compile_config
from roi_engine.ml.evaluation import decisions, per_class, pr_auc
from roi_engine.ml.model import load, make_rows
from roi_engine.models import Outcome
from train import encoder, text_industries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--cache", type=Path, default=Path("models/judge_cache.jsonl"))
    args = parser.parse_args()

    classifier = load(args.models, None)
    if classifier is None:
        sys.exit("no trained model: run scripts/train.py first")
    model = classifier.model
    encode = encoder(model.embedding) if model.embedding else None
    judge = from_env(args.models, args.cache)
    source = load_dir(args.configs)
    report: dict[str, Any] = {}
    for name, (cfg, examples) in text_industries(args.configs).items():
        if name not in model.industries or cfg.classification.ml.judge is None:
            continue
        cc = compile_config(resolve(name, max(source.versions(name)), source))
        test = [e for e in examples if e.split == "test"]
        report[name] = evaluate(name, test, model, encode, judge, cc)
        r = report[name]
        print(
            f"{name}: judge F1 on wrong {r['judge']['wrong']['f1']:.2f}, "
            f"agrees with the classifier in the band {r['agreement_in_band']:.0%}, "
            f"automatic {r['cascade']['automatic']:.0%} "
            f"at accuracy {r['cascade']['accuracy']:.3f}, "
            f"to review {r['cascade']['review']:.0%}"
        )
    out = args.models / "judge_metrics.json"
    out.write_text(json.dumps({"model": _model_of(report), "industries": report}, indent=2) + "\n")
    print(f"wrote {out}; {judge.calls} calls made, {judge.cached} answers cached")


def _model_of(report: dict[str, Any]) -> str | None:
    return next((r["model"] for r in report.values()), None)


def evaluate(
    name: str, test: list[Any], model: Any, encode: Any, judge: OpenRouterJudge, cc: Any
) -> dict[str, Any]:
    rows = make_rows([(e.industry, e.request, e.reply, e.behaviour) for e in test])
    raw, twin = model.raw(rows, encode)
    im = model.industries[name]
    p = im.calibrator(raw)
    d = decisions(p, twin, im.thresholds)
    y = np.array([1 if e.label == "wrong" else 0 for e in test])
    journeys = [_journey(cc, e.transaction_type) for e in test]

    judge.prepare(
        [(e.request, e.reply, {"journey": j}, cc) for e, j in zip(test, journeys, strict=True)]
    )
    verdicts = [
        judge(e.request, e.reply, {"journey": j}, cc) for e, j in zip(test, journeys, strict=True)
    ]
    answered = np.array([v is not None for v in verdicts])
    jy = np.array([1 if v is not None and v.outcome is Outcome.WRONG else 0 for v in verdicts])
    score = np.array(
        [
            (v.confidence if v.outcome is Outcome.WRONG else 1 - v.confidence) if v else 0.5
            for v in verdicts
        ]
    )
    leaning = (p >= 0.5).astype(int)
    band = d == -1

    # the cascade: the classifier outside the band; in it, the judge when they agree
    final = d.copy()
    agree = answered & (jy == leaning)
    final[band & agree] = jy[band & agree]
    auto = final >= 0
    cost = [v.cost for v in verdicts if v is not None]
    jc = cc.cfg.classification.ml.judge
    return {
        "model": jc.models[0],
        "examples": len(test),
        "answered": int(answered.sum()),
        "judge": per_class(y[answered], jy[answered]),
        "judge_pr_auc": pr_auc(y[answered], score[answered]),
        "agreement": float((jy[answered] == leaning[answered]).mean()) if answered.any() else None,
        "agreement_in_band": float((jy[band & answered] == leaning[band & answered]).mean())
        if (band & answered).any()
        else None,
        "band": float(band.mean()),
        "cascade": {
            "automatic": float(auto.mean()),
            "accuracy": float((final[auto] == y[auto]).mean()) if auto.any() else None,
            "review": float((~auto).mean()),
            "classifier_only_automatic": float((d >= 0).mean()),
            "classifier_only_accuracy": float((d[d >= 0] == y[d >= 0]).mean())
            if (d >= 0).any()
            else None,
        },
        "cost": {
            "currency": jc.currency,
            "per_call": float(np.mean(cost)) if cost else None,
            "tokens_per_call": float(
                np.mean([v.tokens_in + v.tokens_out for v in verdicts if v is not None])
            )
            if cost
            else None,
            "per_1000_scored": float(np.mean(cost)) * float(band.mean()) * 1000 if cost else None,
        },
    }


def _journey(cc: Any, ttype: str) -> str | None:
    from roi_engine.derive import derive_dimensions

    ctx: dict[str, Any] = {"transaction_type": ttype}
    derive_dimensions(ctx, cc.derive)
    return ctx.get("journey")


if __name__ == "__main__":
    main()
