"""Throughput: `make bench`.

1. Engine: score 100k generated transactions in memory with `score_batch`.
2. Ingest: send generated events through the API's ingest path (store with
   idempotency, re-score each touched transaction, persist with history) into a
   fresh SQLite database, in batches like POST /transactions/batch.

Traffic comes from a config's simulation block (default: chatbot, the heaviest:
multi-turn conversations with text loop detection).
"""

from __future__ import annotations

import argparse
import tempfile
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from roi_engine import Event, load_dir, resolve
from roi_engine.pipeline import score_batch
from roi_engine.simulate import simulate

ROOT = Path(__file__).resolve().parent.parent


def generate(industry: str, n: int) -> tuple[list[dict[str, Any]], dict[str, list[Any]]]:
    source = load_dir(ROOT / "configs")
    versions = [resolve(industry, v, source) for v in source.versions(industry)]
    latest = max(versions, key=lambda v: v.version)
    sim = latest.config.simulation
    assert sim is not None, f"{industry} has no simulation block"
    scale = n / (sim.daily_volume * 90 * 0.95)
    events = simulate(industry, latest.config, end=datetime.now(UTC), days=90, scale=scale).events
    return events, {industry: versions}


def by_transaction(events: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in events:
        groups[e["transaction_id"]].append(e)
    return [e for txn in list(groups.values())[:limit] for e in txn]


def bench_ingest(events: list[dict[str, Any]], batch: int) -> tuple[int, float]:
    from roi_api.db.session import make_engine, session_factory
    from roi_api.db.tables import Base
    from roi_api.services.configs import seed_from_dir
    from roi_api.services.scoring import ingest

    with tempfile.TemporaryDirectory() as tmp:
        engine = make_engine(f"sqlite:///{tmp}/bench.db")
        Base.metadata.create_all(engine)
        factory = session_factory(engine)
        with factory() as session:
            seed_from_dir(session, ROOT / "configs")
        parsed = [Event.model_validate(e) for e in events]
        transactions = 0
        start = time.perf_counter()
        with factory() as session:
            for i in range(0, len(parsed), batch):
                transactions += ingest(session, parsed[i : i + batch]).transactions
        elapsed = time.perf_counter() - start
        engine.dispose()
    return transactions, elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--industry", default="chatbot")
    parser.add_argument("-n", type=int, default=100_000, help="Transactions for the engine run.")
    parser.add_argument(
        "--ingest", type=int, default=10_000, help="Transactions for the ingest run (0 to skip)."
    )
    parser.add_argument("--batch", type=int, default=2_000, help="Events per ingest batch.")
    args = parser.parse_args()

    events, versions = generate(args.industry, args.n)
    now = datetime.now(UTC)
    start = time.perf_counter()
    results = score_batch(events, versions, now=now).results
    elapsed = time.perf_counter() - start
    rate = len(results) / elapsed
    print(f"engine   {len(results):,} {args.industry} transactions ({len(events):,} events)")
    print(f"         in {elapsed:.1f}s: {rate:,.0f} transactions/s on one core")

    if args.ingest:
        sample = by_transaction(events, args.ingest)
        done, took = bench_ingest(sample, args.batch)
        print(
            f"ingest   {done:,} transactions ({len(sample):,} events) stored, scored and persisted"
        )
        speed = done / took
        print(f"         in {took:.1f}s: {speed:,.0f} transactions/s (SQLite)")


if __name__ == "__main__":
    main()
