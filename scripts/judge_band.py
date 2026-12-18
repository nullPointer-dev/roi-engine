"""List the seed's uncertain band for the judge, most money at stake first.

    uv run python scripts/judge_band.py            # seeds a scratch SQLite database
    uv run python scripts/judge_band.py --database-url sqlite:///data/demo.db

The band is every current result the classifier left undecided (status needs_review,
method ml): the replies the judge is asked about before a person. It is listed from a
real seed, run here exactly as `docker compose up` and the deploy image run it
(`SEED_SCALE` 0.25, the demo's end date), so the keys are the ones the API looks up.
No network: the judge is asked later, by `make judge-day`.

Each item is one distinct (policy, request, reply): replies that repeat across
transactions are asked once. Its **priority** is the money its current leaning puts at
risk, `(1 - p') x C_false` when it leans wrong and `p' x C_missed` when it leans
success (the classifier's own costs, from the config's values and penalties), summed
over the transactions that share it, in units of the industry's `review_cost`, so
industries in different currencies rank on one scale. Items are packed into batches
of one journey (`batch_size` each) and the batches ranked by their total priority;
`scripts/judge_day.py` asks them in that order after the evaluation sample.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from roi_api.services.judge import cache_key, policy_for
from roi_engine import load_dir, resolve
from roi_engine.classify import exchange_of
from roi_engine.compiled import CompiledConfig, compile_config
from roi_engine.ml.corpus import _values
from roi_engine.ml.model import costs_of

BAND = "judge_band.json"
SCALE = "0.25"
END = "2026-12-15"


def seed_scratch(folder: Path, configs: Path) -> str:
    """A scratch SQLite database, migrated and seeded as compose and the deploy do."""
    url = f"sqlite:///{folder / 'band.db'}"
    env = {**os.environ, "DATABASE_URL": url, "SEED_SCALE": SCALE, "DEMO_END_DATE": END}
    env.pop("OPENROUTER_API_KEY", None)  # seeding never needs it
    roi = [sys.executable, "-m", "roi_cli.main"]  # this interpreter's own CLI
    labelled = str(folder / "labelled.jsonl")
    for args in (["db", "upgrade"], ["seed", "--root", str(configs), "--labelled", labelled]):
        subprocess.run([*roi, *args], env=env, check=True)  # noqa: S603  (fixed arguments)
    return url


def band(url: str, configs: Path) -> dict[str, Any]:
    from sqlalchemy import select

    from roi_api.db.session import make_engine, session_factory
    from roi_api.db.tables import ResultRow, TransactionRow

    source = load_dir(configs)
    compiled: dict[tuple[str, int], CompiledConfig] = {}

    def cc_of(name: str, version: int) -> CompiledConfig:
        if (name, version) not in compiled:
            compiled[name, version] = compile_config(resolve(name, version, source))
        return compiled[name, version]

    items: dict[tuple[str, str, str], dict[str, Any]] = {}
    model = None
    with session_factory(make_engine(url))() as session:
        q = (
            select(ResultRow, TransactionRow)
            .join(
                TransactionRow,
                (TransactionRow.tenant == ResultRow.tenant)
                & (TransactionRow.transaction_id == ResultRow.transaction_id),
            )
            .where(
                ResultRow.is_current.is_(True),
                ResultRow.status == "needs_review",
                ResultRow.method == "ml",
                ResultRow.p_wrong.is_not(None),
            )
        )
        for r, txn in session.execute(q):
            cc = cc_of(r.config_name, r.config_version)
            cfg = cc.cfg
            jc = cfg.classification.ml.judge
            ex = exchange_of(txn.signals, cfg)
            if jc is None or ex.reply is None:
                continue
            model = model or f"{r.model_version} ({r.model_hash})"
            ok, bad = _values(cc, txn.transaction_type, txn.signals)
            cost = costs_of([ok], [bad], 0.0)
            p = float(r.p_wrong or 0.0)
            leans_wrong = r.outcome == "wrong"
            at_risk = (
                (1 - p) * float(cost.false_wrong[0])
                if leans_wrong
                else p * float(cost.missed_wrong[0])
            )
            journey = txn.journey or ""
            policy = policy_for(jc, journey)
            key = cache_key(policy, ex.request, ex.reply)
            item = items.setdefault(
                (r.industry, journey, key),
                {
                    "key": key,
                    "request": ex.request,
                    "reply": ex.reply,
                    "transactions": 0,
                    "p_wrong": p,
                    "leans": r.outcome,
                    "at_risk": 0.0,
                    "_policy": policy,
                    "_judge": jc,
                    "_review_cost": cfg.classification.ml.review_cost,
                    "_currency": cfg.currency,
                },
            )
            item["transactions"] += 1
            item["at_risk"] += at_risk
    return {"items": items, "model": model}


def pack(found: dict[str, Any]) -> dict[str, Any]:
    by_journey: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for (industry, journey, _), it in found["items"].items():
        it["priority"] = it["at_risk"] / it["_review_cost"] if it["_review_cost"] else 0.0
        by_journey[industry, journey].append(it)
    groups = []
    summary: dict[str, dict[str, Any]] = {}
    for (industry, journey), its in sorted(by_journey.items()):
        its.sort(key=lambda i: -i["priority"])
        jc = its[0]["_judge"]
        size = jc.batch_size
        for i in range(0, len(its), size):
            chunk = its[i : i + size]
            groups.append(
                {
                    "industry": industry,
                    "journey": journey,
                    "policy": chunk[0]["_policy"],
                    "models": list(jc.models),
                    "batch_size": size,
                    "priority": sum(c["priority"] for c in chunk),
                    "items": [{k: v for k, v in c.items() if not k.startswith("_")} for c in chunk],
                }
            )
        s = summary.setdefault(
            industry,
            {
                "transactions": 0,
                "items": 0,
                "batches": 0,
                "at_risk": 0.0,
                "currency": its[0]["_currency"],
                "review_cost": its[0]["_review_cost"],
                "journeys": {},
            },
        )
        n_txn = sum(c["transactions"] for c in its)
        s["transactions"] += n_txn
        s["items"] += len(its)
        s["batches"] += -(-len(its) // size)
        s["at_risk"] += sum(c["at_risk"] for c in its)
        s["journeys"][journey] = {"items": len(its), "transactions": n_txn}
    groups.sort(key=lambda g: -g["priority"])
    for rank, g in enumerate(groups, 1):
        g["rank"] = rank
    for industry, s in summary.items():
        ranks = [g["rank"] for g in groups if g["industry"] == industry]
        s["first_batch_rank"] = min(ranks)
        s["batches_in_first_45"] = sum(r <= 45 for r in ranks)
    return {
        "seed": {"scale": float(SCALE), "end": END, "model": found["model"]},
        "summary": summary,
        "groups": groups,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--database-url", help="an already seeded database (default: seed one)")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        url = args.database_url or seed_scratch(Path(tmp), args.configs)
        out = pack(band(url, args.configs))
    path = args.models / BAND
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {path}: {len(out['groups'])} batches, model {out['seed']['model']}")
    for name, s in sorted(out["summary"].items()):
        print(
            f"  {name}: {s['items']} items for {s['transactions']} transactions in "
            f"{s['batches']} batches; {s['at_risk']:,.0f} {s['currency']} at risk; "
            f"first batch ranked {s['first_batch_rank']}"
        )


if __name__ == "__main__":
    main()
