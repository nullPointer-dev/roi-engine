"""Engine throughput: score 100k synthetic transactions under a shipped config.

Phase 1 measures the engine alone (`score()`, in memory). Phase 2 adds the
ingest-and-persist path through the API.
"""

from __future__ import annotations

import argparse
import random
import time
from datetime import UTC, datetime, timedelta

from roi_engine import Actual, load_dir, resolve, score_report
from roi_engine.config import select_version

QUESTIONS = [
    "where is my package",
    "can I change the delivery address",
    "the discount code does not work",
    "I was charged twice",
    "how do I return this item",
]


def events(n: int, rng: random.Random, start: datetime) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    types = ["add_to_cart", "checkout", "order_status"]
    for i in range(n):
        ttype = rng.choice(types)
        ts = start + timedelta(seconds=rng.randint(0, 25 * 86400))
        signals: dict[str, object] = {
            "tokens_in": rng.randint(200, 4000),
            "tokens_out": rng.randint(50, 800),
            "compute_ms": rng.randint(20, 400),
            "agent_minutes": rng.choice([0, 0, 0, 1.5, 3.2]),
            "ai_turns": rng.randint(0, 4),
            "status": "completed",
        }
        if ttype == "order_status":
            q = rng.choice(QUESTIONS)
            turns = [q] * (3 if rng.random() < 0.15 else 1) + [rng.choice(QUESTIONS)]
            signals |= {
                "turns": turns,
                "turn_tokens": [300] * len(turns),
                "response_text": "Here you go",
            }
        elif ttype == "add_to_cart":
            signals |= {"cart_updated": rng.random() > 0.1, "cart_value": rng.randint(10, 200)}
        else:
            signals |= {"order_value": rng.randint(20, 500), "cart_updated": True}
        out.append(
            {
                "event_id": f"e{i}",
                "transaction_id": f"t{i}",
                "industry": "ecommerce",
                "transaction_type": ttype,
                "channel": rng.choice(["web", "app", "chat"]),
                "timestamp": ts.isoformat(),
                "signals": signals,
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, default=100_000)
    args = parser.parse_args()
    source = load_dir("configs")
    start = datetime(2026, 11, 1, tzinfo=UTC)
    versions = [resolve("ecommerce", v, source) for v in source.versions("ecommerce")]
    rc = select_version(versions, start)
    assert rc is not None
    evs = events(args.n, random.Random(7), start)
    actuals = [
        Actual(period="2026-11", pool="platform_monthly", amount=3200),
        Actual(period="2026-11", pool="support_payroll", amount=405000),
    ]
    t0 = time.perf_counter()
    report = score_report(evs, rc, now=start + timedelta(days=30), actuals=actuals)
    elapsed = time.perf_counter() - t0
    print(f"config      {rc.name} v{rc.version} ({rc.short_hash})")
    print(f"scored      {len(report.results):,} transactions in {elapsed:.2f}s")
    rate = len(report.results) / elapsed
    print(f"throughput  {rate:,.0f} transactions/s (engine only, one core)")


if __name__ == "__main__":
    main()
