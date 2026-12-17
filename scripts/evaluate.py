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

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ml_data import industries
from roi_engine.loops.embedding import load_similarity, similarity_name
from roi_engine.ml.corpus import splits_of
from roi_engine.ml.metrics import evaluate
from roi_engine.ml.model import load
from roi_engine.ml.text import held_out
from roi_engine.models import State
from roi_engine.pipeline import score_batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--scale", type=float, default=0.25)
    args = parser.parse_args()
    similarity = load_similarity()
    classifier = load(args.models, getattr(similarity, "vectors", None))
    report = {}
    for ind in industries(args.configs, args.scale):
        if classifier is None or ind.name not in classifier.model.industries:
            print(f"{ind.name}: no trained model, skipped")
            continue
        texts = ind.latest.config.simulation.texts if ind.latest.config.simulation else {}

        def in_test(template: str, name: str = ind.name, texts: dict = texts) -> bool:
            pool, _, i = template.rpartition("#")
            size = len(texts.get(pool, []))
            return bool(size) and splits_of(name, pool, size)[int(i)] == "test"

        test = {
            txn: row
            for txn, row in ind.generated.truth.items()
            if (in_test(row["template"]) if row["template"] else held_out(txn, ind.name))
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
        report[ind.name] = metrics
        print(
            f"{ind.name}: {metrics['transactions']:,} held out, "
            f"accuracy {metrics['accuracy']:.3f}, macro F1 {metrics['macro_f1']:.3f}, wrong recall "
            f"{metrics['per_class']['wrong']['recall']:.2f}"
        )
    args.models.mkdir(parents=True, exist_ok=True)
    (args.models / "metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.models / 'metrics.json'}")


if __name__ == "__main__":
    main()
