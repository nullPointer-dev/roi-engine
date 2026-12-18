"""Train the wrong classifier: corpus, model choice, calibration, thresholds, test.

    uv run python scripts/train.py                   # models/wrong_model.joblib
    uv run python scripts/train.py --with-reviews    # people's review labels join training
    uv run python scripts/train.py --cross           # also the cross-encoder sets A+X and D

For every text industry (its latest config uses the `sklearn` classifier and names
`features.request`), a labelled corpus is generated from the config's templates and
split by template into train, calibration and test. The candidates are compared by
repeated cross-validation on the training split (3 draws x 5 template folds) and chosen
by the one-standard-error rule; the choice is calibrated, shifted to each industry's
expected wrong share and thresholded on the calibration split; the test split is
scored once.
The report goes to models/classifier_metrics.json (see docs/ml.md).

The cross-encoder candidates (feature sets A+X and D) are left out by default, so `make
train` gives the model that is deployed. With the cross-encoder the rule chose A+X in
Step 4c, but the deploy image then peaked at 478.6 MiB of its 512 MiB while scoring new
text, over the 450 MB ceiling set for adopting it, and the first batch of new text took
85 s instead of 20 s (docs/measurements/step4c/runs/final-*). `--cross` puts them back.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from roi_engine import load_dir, resolve
from roi_engine.compiled import compile_config
from roi_engine.config.schema import IndustryConfig
from roi_engine.ml.corpus import Example, generate
from roi_engine.ml.model import file_hash, save
from roi_engine.ml.training import train

METRICS = "classifier_metrics.json"


def text_industries(
    configs: Path, size: int | None = None, train_seed: int | None = None
) -> dict[str, tuple[IndustryConfig, list[Example]]]:
    source = load_dir(configs)
    out = {}
    for name in source.industries():
        rc = resolve(name, max(source.versions(name)), source)
        ml = rc.config.classification.ml
        if ml.wrong_classifier != "sklearn" or not ml.features.request:
            continue
        cfg = rc.config
        if size is not None:  # a smaller corpus, for quick runs
            corpus = ml.corpus.model_copy(update={"size": size})
            ml = ml.model_copy(update={"corpus": corpus})
            cfg = cfg.model_copy(
                update={"classification": cfg.classification.model_copy(update={"ml": ml})}
            )
        if train_seed is None:
            examples = generate(name, cfg, compile_config(rc))
        else:  # another draw of the training split only, for repeated cross-validation
            examples = generate(
                name, cfg, compile_config(rc), train_seed=train_seed, splits=("train",)
            )
        if examples:
            out[name] = (cfg, examples)
    return out


CROSS = "Xenova/ms-marco-MiniLM-L-6-v2"
"""The cross-encoder feature sets A+X and D read (fastembed, ONNX), with `--cross`."""
DRAW_SEEDS = (12, 13)
"""Two more draws of the training split; with the first, 3 x 5 folds."""


def encoder(model: str, cross: str | None = None):  # type: ignore[no-untyped-def]
    from roi_engine.loops.embedding import EmbeddingSimilarity, onnx_encoder
    from roi_engine.ml.model import Scorers

    return Scorers(EmbeddingSimilarity(onnx_encoder(model)).vectors, cross)


def main() -> None:
    from roi_engine.loops.embedding import MODEL

    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--out", type=Path, default=Path("models"))
    parser.add_argument("--with-reviews", action="store_true", help="add review labels")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--no-embeddings", action="store_true", help="behaviour rules only")
    parser.add_argument(
        "--cross",
        action="store_true",
        help="also the cross-encoder sets A+X and D (not deployed: memory, see the docstring)",
    )
    parser.add_argument("--draws", type=int, default=3, help="draws of the training split")
    parser.add_argument("--size", type=int, default=None, help="examples per industry")
    args = parser.parse_args()

    started = time.time()
    found = text_industries(args.configs, args.size)
    configs = {n: c for n, (c, _) in found.items()}
    corpora = {n: ex for n, (_, ex) in found.items()}
    draws = [
        [
            e
            for _, (_, ex) in sorted(text_industries(args.configs, args.size, seed).items())
            for e in ex
        ]
        for seed in DRAW_SEEDS[: max(0, args.draws - 1)]
    ]
    for name, ex in corpora.items():
        print(f"{name}: {len(ex):,} examples ({sum(e.label == 'wrong' for e in ex):,} wrong)")
    extra = review_examples(configs) if args.with_reviews else []
    cross = CROSS if args.cross else None
    encode = None if args.no_embeddings else encoder(MODEL, cross)
    trained = train(
        corpora,
        configs,
        encode,
        embedding=MODEL,
        cross=cross,
        extra_draws=draws,
        extra_training=extra,
        bootstrap_n=args.bootstrap,
    )
    path = save(trained.model, args.out)
    report = {**trained.report, "hash": file_hash(path), "seconds": round(time.time() - started)}
    (args.out / METRICS).write_text(json.dumps(report, indent=2) + "\n")
    print(f"chose {report['chosen']}; wrote {path} ({report['hash']}) and {args.out / METRICS}")
    print(f"took {report['seconds']} s")
    for name, r in report["test"].items():
        c = r["cascade"]
        print(
            f"  {name} at {r['expected_wrong_share'] or 0:.1%} wrong: ROC-AUC {r['roc_auc']:.3f}, "
            f"PR-AUC {r['pr_auc']:.3f}, automatic {c['automatic']:.0%}, "
            f"precision on wrong calls {c['precision_wrong'] or 0:.2f}"
        )


def review_examples(configs: dict[str, IndustryConfig]) -> list[Example]:
    """Transactions people labelled success or wrong in review, as training examples
    (each its own group, so cross-validation keeps it in one fold)."""
    from sqlalchemy import select

    from roi_api.db.session import make_engine, session_factory
    from roi_api.db.tables import LabelRow, TransactionRow
    from roi_api.settings import get_settings
    from roi_engine.classify import request_of_signal
    from roi_engine.ml.corpus import _level

    out: list[Example] = []
    with session_factory(make_engine(get_settings().database_url))() as session:
        q = select(LabelRow, TransactionRow).join(
            TransactionRow,
            (TransactionRow.tenant == LabelRow.tenant)
            & (TransactionRow.transaction_id == LabelRow.transaction_id),
        )
        for label, txn in session.execute(q):
            cfg = configs.get(txn.industry)
            if cfg is None or label.label not in ("success", "wrong") or not label.text_snapshot:
                continue
            f = cfg.classification.ml.features
            signals = dict(txn.signals)
            out.append(
                Example(
                    industry=txn.industry,
                    transaction_type=txn.transaction_type,
                    request=request_of_signal(signals, f.request) or "",
                    reply=label.text_snapshot,
                    behaviour={k: _level(signals.get(v)) for k, v in f.behaviour.items()},
                    label=label.label,
                    true_label=label.label,
                    request_template=f"review:{label.id}",
                    reply_template=f"review:{label.id}",
                    split="train",
                    value_success=0.0,
                    value_wrong=0.0,
                )
            )
    print(f"{len(out):,} review labels join the training split")
    return out


if __name__ == "__main__":
    main()
