"""Score the Step 4b model on the current test split, for like-for-like before-and-afters.

The Step 4b report (`models/classifier_metrics.json` at cbea4c5) scored the test split as
it was before Step 4c re-froze it (chatbot fingerprint 3b99bb12... then, 624ee41b... now).
This scores the same artefact with `evaluate_test` on the current split and writes
`runs/before-4b-current-split.json`.

    uv run python docs/measurements/step4c/score_before.py [path/to/wrong_model.joblib]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from train import encoder, text_industries  # noqa: E402

from roi_engine.ml.training import evaluate_test  # noqa: E402


def main() -> None:
    import joblib

    from roi_engine.loops.embedding import MODEL
    from roi_engine.ml.model import file_hash

    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models" / "wrong_model.joblib"
    model = joblib.load(path)
    found = text_industries(ROOT / "configs")
    configs = {n: c for n, (c, _) in found.items()}
    test = [e for _, (_, ex) in sorted(found.items()) for e in ex if e.split == "test"]
    report = {
        "version": model.version,
        "hash": file_hash(path),
        "note": "the Step 4b artefact scored on the current test split",
        "test": evaluate_test(model, test, configs, encoder(MODEL, None), 1000),
    }
    out = Path(__file__).resolve().parent / "runs" / "before-4b-current-split.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")
    for name, t in report["test"].items():
        c = t["cascade"]
        print(
            f"  {name}: fingerprint {t['fingerprint']}, PR-AUC {t['pr_auc']:.3f}, "
            f"precision {c['precision_wrong']}, recall {c['recall_wrong']:.2f}"
        )


if __name__ == "__main__":
    main()
