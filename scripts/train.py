"""Train the wrong classifier: one TF-IDF and logistic regression model per industry.

    uv run python scripts/train.py            # writes models/<industry>.joblib

Trains on labelled replies from the demo generator, leaving out every template the
hold-out split keeps for `scripts/evaluate.py`. With --with-reviews, the replies
people labelled in review (from DATABASE_URL) join the training set too.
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
    parser.add_argument("--with-reviews", action="store_true", help="add review labels")
    args = parser.parse_args()
    reviewed = review_rows() if args.with_reviews else {}
    models = {}
    for ind in industries(args.configs, args.scale):
        rows = [r for r in ind.generated.labelled if not held_out(r["template"], ind.name)]
        rows += reviewed.get(ind.name, [])
        labels = {r["label"] for r in rows}
        if labels != {"success", "wrong"}:
            print(f"{ind.name}: needs both success and wrong replies to train, skipped")
            continue
        models[ind.name] = train(rows)
        wrong = sum(r["label"] == "wrong" for r in rows)
        print(f"{ind.name}: trained on {len(rows):,} replies ({wrong:,} wrong)")
    for path in save(models, args.out):
        print(f"wrote {path}")


def review_rows() -> dict[str, list[dict[str, str]]]:
    """Replies people labelled success or wrong in review, by industry."""
    from sqlalchemy import select

    from roi_api.db.session import make_engine, session_factory
    from roi_api.db.tables import LabelRow, ResultRow
    from roi_api.settings import get_settings

    out: dict[str, list[dict[str, str]]] = {}
    with session_factory(make_engine(get_settings().database_url))() as session:
        q = (
            select(ResultRow.industry, LabelRow.text_snapshot, LabelRow.label)
            .join(ResultRow, ResultRow.id == LabelRow.result_id)
            .where(LabelRow.source == "review", LabelRow.text_snapshot.is_not(None))
        )
        for industry, text, label in session.execute(q):
            if label in ("success", "wrong"):
                out.setdefault(industry, []).append({"text": text, "label": label})
    return out


if __name__ == "__main__":
    main()
