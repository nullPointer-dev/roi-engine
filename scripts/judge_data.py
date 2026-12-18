"""What the judge is asked about, shared by scripts/judge_day.py and evaluate_judge.py.

The evaluation sample (`models/judge_sample.json`) is 120 items per text industry from
the frozen test split, stratified by journey and true label with a fixed seed. Each
journey gets a multiple of the batch size, so every batch (one journey, one policy)
is full. The record holds each item's index in the test split, with the split's
fingerprint, so a moved split is caught before any figure is computed.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roi_api.services.judge import Item, cache_key, policy_for
from roi_engine import load_dir, resolve
from roi_engine.compiled import CompiledConfig, compile_config
from roi_engine.config.schema import IndustryConfig, JudgeConfig
from roi_engine.derive import derive_dimensions
from roi_engine.ml.corpus import Example, fingerprint
from train import text_industries

SAMPLE = "judge_sample.json"
PER_INDUSTRY = 120


@dataclass(slots=True)
class TestSplit:
    name: str
    cfg: IndustryConfig
    cc: CompiledConfig
    judge: JudgeConfig
    examples: list[Example]

    def journey(self, e: Example) -> str:
        ctx: dict[str, Any] = {"transaction_type": e.transaction_type}
        derive_dimensions(ctx, self.cc.derive)
        return str(ctx.get("journey") or "")

    def item(self, e: Example) -> tuple[str, Item]:
        """(policy, the item to ask about)."""
        policy = policy_for(self.judge, self.journey(e))
        return policy, Item(cache_key(policy, e.request, e.reply), e.request, e.reply)


def test_splits(configs: Path) -> dict[str, TestSplit]:
    source = load_dir(configs)
    out = {}
    for name, (cfg, examples) in sorted(text_industries(configs).items()):
        jc = cfg.classification.ml.judge
        if jc is None:
            continue
        cc = compile_config(resolve(name, max(source.versions(name)), source))
        out[name] = TestSplit(name, cfg, cc, jc, [e for e in examples if e.split == "test"])
    return out


def _allocate(counts: dict[str, int], total: int, unit: int) -> dict[str, int]:
    """Split `total` across journeys in proportion to `counts`, in multiples of `unit`,
    each journey at least one unit (largest remainder)."""
    units = total // unit
    keys = sorted(counts)
    n = sum(counts.values())
    exact = {k: units * counts[k] / n for k in keys}
    got = {k: max(1, int(exact[k])) for k in keys}
    while sum(got.values()) > units:
        k = max((k for k in keys if got[k] > 1), key=lambda k: got[k] - exact[k])
        got[k] -= 1
    while sum(got.values()) < units:
        k = max(keys, key=lambda k: exact[k] - got[k])
        got[k] += 1
    return {k: v * unit for k, v in got.items()}


def build_sample(splits: dict[str, TestSplit], seed: int = 20261218) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, split in splits.items():
        rng = random.Random(f"{seed}:{name}")
        unit = split.judge.batch_size
        by_journey: dict[str, list[int]] = {}
        for i, e in enumerate(split.examples):
            by_journey.setdefault(split.journey(e), []).append(i)
        sizes = _allocate({j: len(ix) for j, ix in by_journey.items()}, PER_INDUSTRY, unit)
        chosen: list[int] = []
        for journey, want in sorted(sizes.items()):
            ix = by_journey[journey]
            wrong = [i for i in ix if split.examples[i].true_label == "wrong"]
            ok = [i for i in ix if split.examples[i].true_label == "success"]
            rng.shuffle(wrong)
            rng.shuffle(ok)
            half = min(want // 2, len(wrong))
            take = wrong[:half] + ok[: want - half]
            take += [i for i in wrong[half:] if len(take) < want]  # too few successes
            chosen += sorted(take[:want])
        out[name] = {
            "fingerprint": fingerprint(split.examples),
            "batch_size": unit,
            "items": [
                {
                    "index": i,
                    "journey": split.journey(split.examples[i]),
                    "true_label": split.examples[i].true_label,
                }
                for i in chosen
            ],
        }
    return out


def load_sample(models: Path, splits: dict[str, TestSplit]) -> dict[str, Any]:
    """The committed sample, written first if there is none. Fails if a split moved."""
    path = models / SAMPLE
    if not path.exists():
        path.write_text(json.dumps(build_sample(splits), indent=1, sort_keys=True) + "\n")
    sample: dict[str, Any] = json.loads(path.read_text())
    for name, s in sample.items():
        if name in splits and fingerprint(splits[name].examples) != s["fingerprint"]:
            raise SystemExit(f"{name}: the test split moved since the judge sample was drawn")
    return sample
