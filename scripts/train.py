"""Train the wrong classifier: one TF-IDF and logistic regression model per industry.

    uv run python scripts/train.py            # writes models/<industry>.joblib

Trains on labelled replies from the demo generator, leaving out every template the
hold-out split keeps for `scripts/evaluate.py`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ml_data import industries
from roi_engine.ml.text import held_out, save, train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--out", type=Path, default=Path("models"))
    parser.add_argument("--scale", type=float, default=0.25)
    args = parser.parse_args()
    models = {}
    for ind in industries(args.configs, args.scale):
        rows = [r for r in ind.generated.labelled if not held_out(r["template"], ind.name)]
        labels = {r["label"] for r in rows}
        if labels != {"success", "wrong"}:
            print(f"{ind.name}: needs both success and wrong replies to train, skipped")
            continue
        models[ind.name] = train(rows)
        wrong = sum(r["label"] == "wrong" for r in rows)
        print(f"{ind.name}: trained on {len(rows):,} replies ({wrong:,} wrong)")
    for path in save(models, args.out):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
