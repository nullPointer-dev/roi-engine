"""How often a reply the classifier reads is wrong in each industry's simulated traffic.

    uv run python scripts/wrong_share.py     # writes models/wrong_share.json

`classification.ml.expected_wrong_share` is a business assumption, set per industry.
For the demo industries it is set from this report: the demo data is generated at
SEED_SCALE 1 over the 90-day window, scored by the rules and loop detection, and every
reply the rules hand to the classifier is counted, with the outcome its recipe was
written to produce. A reply with no written outcome (an escalated chat whose bot reply
was a right answer) counts as not wrong, and the report says how many there were.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ml_data import industries
from roi_engine.classify import AbstainingClassifier
from roi_engine.loops.embedding import load_similarity
from roi_engine.models import Outcome, State
from roi_engine.pipeline import score_batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--scale", type=float, default=1.0)
    args = parser.parse_args()
    similarity = load_similarity()
    report: dict[str, Any] = {"scale": args.scale}
    for ind in industries(args.configs, args.scale):
        results = score_batch(
            ind.generated.events,
            {ind.name: ind.versions},
            now=ind.end,
            classifier=AbstainingClassifier(),
            similarity=similarity,
        ).results
        cfg = ind.latest.config
        verify = {r.id for r in cfg.classification.rules if r.verify_with_ml and r.id}
        # The rule that hands a reply to the classifier decided it: the classifier read it.
        asked = {
            r.transaction_id for r in results if r.state is State.CLOSED and r.rule_id in verify
        }
        truth = ind.generated.truth
        wrong = unknown = 0
        for txn in asked:
            row = truth.get(txn)
            if row is None:
                unknown += 1
            elif cfg.outcome_of(row["outcome"]) is Outcome.WRONG:
                wrong += 1
        read = len(asked)
        report[ind.name] = {
            "version": ind.latest.version,
            "replies_read": read,
            "wrong": wrong,
            "no_written_outcome": unknown,
            "share": round(wrong / read, 4) if read else None,
        }
        print(
            f"{ind.name} v{ind.latest.version}: {wrong:,} wrong of {read:,} replies read "
            f"({wrong / read:.1%}); {unknown:,} with no written outcome"
        )
    path = args.models / "wrong_share.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
