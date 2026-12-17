"""Generate demo events and bills as files, without a database.

    uv run python scripts/generate_data.py --out data/generated --scale 0.1

Writes <industry>.jsonl (events, ready for POST /transactions/upload) and
<industry>.actuals.json (bills for completed months, ready for POST /actuals) for
every config with a simulation block. `roi seed` does the same straight into the
database; both are driven only by the configs.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from roi_api.settings import get_settings
from roi_engine import load_dir, resolve
from roi_engine.pipeline import score_batch
from roi_engine.simulate import completed_periods, day_end, plan_actuals, simulate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--out", type=Path, default=Path("data/generated"))
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        default=get_settings().demo_end_date,
        help="last day of data (default: DEMO_END_DATE)",
    )
    args = parser.parse_args()
    source = load_dir(args.configs)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in source.industries():
        versions = [resolve(name, v, source) for v in source.versions(name)]
        latest = max(versions, key=lambda v: v.version)
        if latest.config.simulation is None:
            continue
        end = day_end(args.end, latest.config.timezone)
        g = simulate(name, latest.config, end=end, days=args.days, scale=args.scale, seed=args.seed)
        (args.out / f"{name}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in g.events))
        zone = ZoneInfo(latest.config.timezone)
        start = (end - timedelta(days=args.days - 1)).astimezone(zone).date()
        periods = completed_periods(start, end.astimezone(zone).date())
        results = score_batch(g.events, {name: versions}, now=end).results
        bills = plan_actuals(
            results, latest.config, periods=periods, scale=args.scale, seed=args.seed
        )
        (args.out / f"{name}.actuals.json").write_text(
            json.dumps(
                [
                    {
                        "industry": name,
                        "period": b.period,
                        "pool": b.pool,
                        "amount": round(b.amount, 2),
                        "currency": b.currency,
                        "capacity_units": b.capacity_units,
                    }
                    for b in bills
                ],
                indent=2,
            )
        )
        print(
            f"{name}: {g.transactions:,} transactions, {len(g.events):,} events, {len(bills)} bills"
        )


if __name__ == "__main__":
    main()
