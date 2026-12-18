"""Spend today's free-tier allowance on uncached judge verdicts (`make judge-day`).

Run once each morning, after the free tier resets (00:00 UTC, 05:30 IST). In order:
1. The evaluation sample (`models/judge_sample.json`): 120 items per text industry
   from the frozen test split.
2. The seed's uncertain band (`models/judge_band.json`, once it exists), most money at
   stake first.

Each request is one journey's batch of up to `batch_size` items, sent to the config's
free models as fallbacks. An item counts as judged only if a model its config still
lists gave the cached answer, so a model dropped from the list has its answers asked
again. Requests are 20 s apart, counted against the day's allowance as
OpenRouter counts it, and stop with a reserve left (see `BatchAsker`). Answers go to
`models/judge_cache.jsonl` after every batch, so an interrupted run keeps what it got.

    make judge-day                                   # spend today's allowance
    make judge-day ARGS="--dry-run"                  # what it would ask; no network
    make judge-day ARGS="--only-model M --max-batches 1"   # probe one model
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from judge_data import load_sample, test_splits
from roi_api.services.judge import Answer, BatchAsker, Item, read_cache, write_cache
from roi_api.services.llm import allowance, from_env, is_free


@dataclass(slots=True)
class Batch:
    source: str
    industry: str
    journey: str
    policy: str
    models: list[str]
    items: list[Item]


def judged(cache: dict[str, Answer], key: str, models: list[str]) -> bool:
    """Cached by a model the item's config still lists; anything else is asked again."""
    a = cache.get(key)
    return a is not None and a.model in models


def evaluation_batches(configs: Path, models_dir: Path, cache: dict[str, Answer]) -> list[Batch]:
    splits = test_splits(configs)
    sample = load_sample(models_dir, splits)
    out = []
    for name, s in sorted(sample.items()):
        split = splits[name]
        groups: dict[tuple[str, str], list[Item]] = {}
        for row in s["items"]:
            policy, item = split.item(split.examples[row["index"]])
            if not judged(cache, item.key, split.judge.models):
                groups.setdefault((row["journey"], policy), []).append(item)
        size = split.judge.batch_size
        for (journey, policy), items in sorted(groups.items()):
            for i in range(0, len(items), size):
                out.append(
                    Batch(
                        "evaluation",
                        name,
                        journey,
                        policy,
                        list(split.judge.models),
                        items[i : i + size],
                    )
                )
    return out


def band_batches(models_dir: Path, cache: dict[str, Answer]) -> list[Batch]:
    """The seed's band, written with each item's priority (expected loss) by the seed."""
    path = models_dir / "judge_band.json"
    if not path.exists():
        return []
    band = json.loads(path.read_text())
    out = []
    for g in band["groups"]:  # each group is one industry and journey, ranked by money
        items = [
            Item(r["key"], r["request"], r["reply"])
            for r in g["items"]
            if not judged(cache, r["key"], g["models"])
        ]
        for i in range(0, len(items), g["batch_size"]):
            out.append(
                Batch(
                    "band",
                    g["industry"],
                    g["journey"],
                    g["policy"],
                    g["models"],
                    items[i : i + g["batch_size"]],
                )
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--dry-run", action="store_true", help="list the work; no network")
    parser.add_argument("--only-model", help="send every batch to this one free model")
    parser.add_argument("--max-batches", type=int, default=None)
    args = parser.parse_args()

    cache_path = args.models / "judge_cache.jsonl"
    cache = read_cache(cache_path)
    work = evaluation_batches(args.configs, args.models, cache)
    band = band_batches(args.models, cache)
    print(
        f"to ask: {sum(len(b.items) for b in work)} evaluation items in {len(work)} batches, "
        f"{sum(len(b.items) for b in band)} band items in {len(band)} batches"
    )
    if not band:
        print("  (no band listed yet: models/judge_band.json comes with the re-seed)")
    work += band
    if args.max_batches is not None:
        work = work[: args.max_batches]
    if args.dry_run or not work:
        return
    if args.only_model and not is_free(args.only_model):
        sys.exit(f"{args.only_model} is not a free model")

    client = from_env()
    if not client.api_key:
        sys.exit("OPENROUTER_API_KEY is not set (run through make, which loads .env)")
    asker = BatchAsker(client, daily_requests=int(os.environ.get("JUDGE_DAILY_REQUESTS", "45")))
    before = allowance(client)
    print(f"allowance: {before.used} of {before.limit} used, {before.remaining} left")
    done: Counter[str] = Counter()
    by_model: Counter[str] = Counter()
    failed = 0
    for n, b in enumerate(work):
        models = [args.only_model] if args.only_model else b.models
        tried = len(asker.attempts)
        answers = asker.ask(models, b.policy, b.items, seed=n)
        for line in asker.attempts[tried:]:
            print(f"    request: {line}")
        if asker.stopped and not answers:
            break
        if not answers:
            failed += 1
            print(f"  {b.industry} {b.journey}: failed twice; its {len(b.items)} items wait")
            continue
        cache.update(answers)
        write_cache(cache_path, cache)
        done[b.source] += len(answers)
        model = next(iter(answers.values())).model
        by_model[model] += len(answers)
        wrong = sum(a.label == "wrong" for a in answers.values())
        print(f"  {b.industry} {b.journey}: {len(answers)} judged ({wrong} wrong) by {model}")

    after = asker.last or allowance(client)
    left = sum(len(b.items) for b in work) - sum(done.values())
    print(
        f"sent {asker.sent} requests; judged {done['evaluation']} evaluation and "
        f"{done['band']} band items; {failed} batches failed; {left} items still to ask"
    )
    for model, count in by_model.most_common():
        print(f"  {model}: {count} items")
    print(f"allowance now: {after.used} of {after.limit} used, {after.remaining} left")
    if asker.stopped:
        print(f"stopped: {asker.stopped}")
    print(f"cache: {len(cache)} answers in {cache_path}")


if __name__ == "__main__":
    main()
