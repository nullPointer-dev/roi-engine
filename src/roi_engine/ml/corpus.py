"""A labelled training corpus, generated from a config's own templates.

Separate from the demo data: the demo is a realistic mix (few wrong replies), while
a classifier needs both classes in quantity. The corpus is class-balanced, a few
thousand examples per industry (`classification.ml.corpus.size`), built from:

- **success**: when the question and answer pools are index-aligned (the same
  length: answer i answers question i), a question with its own answer, with the same
  order number or product in both;
- **wrong**, each kind equally often where it exists: an off-topic reply from the
  type's labelled wrong recipe; a reply written for another transaction type; or,
  with aligned pools, this type's answer to a different question, the hardest case.

Requests get light retyping and replies paraphrase noise (synonyms, filler, word
order, typos), and `label_noise` of the labels are flipped, as real labels are.
Behaviour after the reply is drawn from the recipe's own distributions for the
signals `features.behaviour` names, so it correlates with the label without
deciding it.

**Splits by template.** Every template (a pool and its index) belongs to exactly one
of train, calibration and test: within each pool, templates are ordered by a stable
hash and the first 60% train, the next 20% calibrate and the last 20% test, so every
pool of five or more templates reaches every split. An example uses only templates of
its own split for both its request and its reply. So no template the classifier is
evaluated on was seen in training or calibration, and the score measures
generalisation to new wording, not memory.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from roi_engine.compiled import CompiledConfig
from roi_engine.config.schema import BEHAVIOURS, IndustryConfig
from roi_engine.config.simulation import Recipe
from roi_engine.derive import derive_dimensions
from roi_engine.models import Outcome
from roi_engine.simulate import _Texts, aligned_answers, light, paraphrase, sample
from roi_engine.value import price

SPLITS = ("train", "calibration", "test")
SHARES = (60, 20, 20)
"""Percent of templates in each split."""


def splits_of(industry: str, pool: str, size: int) -> list[str]:
    """The split of each template in a pool, stable across runs: ranked by a hash, then
    cut 60/20/20 (rounded), so a pool of five or more reaches every split."""
    order = sorted(
        range(size),
        key=lambda i: hashlib.sha256(f"{industry}:{pool}#{i}".encode()).hexdigest(),
    )
    train_end = round(size * SHARES[0] / 100)
    cal_end = round(size * (SHARES[0] + SHARES[1]) / 100)
    out = [""] * size
    for rank, i in enumerate(order):
        out[i] = SPLITS[0] if rank < train_end else SPLITS[1] if rank < cal_end else SPLITS[2]
    return out


@dataclass(slots=True)
class Example:
    industry: str
    transaction_type: str
    request: str
    reply: str
    behaviour: dict[str, float]
    """Behaviour kind -> 0..1, for the kinds the config names."""
    label: str
    """success or wrong, after label noise."""
    true_label: str
    request_template: str
    reply_template: str
    split: str
    value_success: float
    """What the transaction is worth as a success, and as wrong (signed), from the
    config's value rules: the money a mistake misattributes."""
    value_wrong: float
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class _Pair:
    ttype: str
    request_pool: str
    reply_pool: str
    label: str
    recipe: Recipe


def text_pool(recipe: Recipe, reply_field: str | None) -> str | None:
    spec = recipe.signals.get(reply_field) if reply_field else None
    if isinstance(spec, dict) and "text" in spec:
        return str(spec["text"])
    return None


def pairs(cfg: IndustryConfig) -> list[_Pair]:
    """(request pool, reply pool, label) combinations the config's recipes support."""
    sim = cfg.simulation
    if sim is None:
        return []
    reply_field = cfg.signals.ml_text
    found: list[_Pair] = []
    success_pools: dict[str, tuple[str, Recipe]] = {}
    for ttype, spec in sim.types.items():
        for recipe in spec.recipes.values():
            pool = text_pool(recipe, reply_field)
            if recipe.label is None or recipe.turns is None or pool is None:
                continue
            found.append(_Pair(ttype, recipe.turns.pool, pool, recipe.label, recipe))
            if recipe.label == "success":
                success_pools.setdefault(ttype, (pool, recipe))
    wrong_recipe = next((p.recipe for p in found if p.label == "wrong"), None)
    if wrong_recipe is None:
        return found
    aligned = aligned_answers(sim, reply_field)
    for p in [p for p in found if p.label == "success"]:
        # A reply written for another type answers a different question: wrong here.
        for other, (pool, _) in success_pools.items():
            if other != p.ttype and pool != p.reply_pool:
                found.append(_Pair(p.ttype, p.request_pool, pool, "wrong:other", wrong_recipe))
        # With aligned pools, this type's answer to a different question is wrong too:
        # the hardest case, on topic for the journey but not for the person.
        if aligned.get(p.request_pool) == p.reply_pool:
            found.append(
                _Pair(p.ttype, p.request_pool, p.reply_pool, "wrong:same_type", wrong_recipe)
            )
    return found


def generate(
    industry: str, cfg: IndustryConfig, cc: CompiledConfig, *, seed: int = 11
) -> list[Example]:
    """The class-balanced corpus for one industry (empty if it has no labelled recipes)."""
    sim = cfg.simulation
    spec = cfg.classification.ml.corpus
    options = pairs(cfg)
    if sim is None or not any(p.label == "success" for p in options):
        return []
    rng = random.Random(f"{seed}:{industry}")  # noqa: S311  (a reproducible corpus)
    aligned = aligned_answers(sim, cfg.signals.ml_text)
    by_split = {s: _templates_in(industry, sim.texts, s, aligned) for s in SPLITS}
    shares = {t: s.share for t, s in sim.types.items()}
    features = cfg.classification.ml.features

    out: list[Example] = []
    attempts = 0
    while len(out) < spec.size and attempts < spec.size * 50:
        attempts += 1
        split = rng.choices(SPLITS, weights=SHARES)[0]
        want_wrong = len(out) % 2 == 1
        candidates = [
            p
            for p in options
            if (p.label != "success") == want_wrong
            and by_split[split].get(p.request_pool)
            and by_split[split].get(p.reply_pool)
        ]
        if not candidates:
            continue
        if want_wrong:  # each kind of wrong reply equally often
            kinds = {p.label for p in candidates}
            kind = rng.choice(sorted(kinds))
            candidates = [p for p in candidates if p.label == kind]
        weights = [shares.get(p.ttype, 1.0) for p in candidates]
        pair = rng.choices(candidates, weights=weights)[0]
        qi = rng.choice(by_split[split][pair.request_pool])
        paired = aligned.get(pair.request_pool) == pair.reply_pool
        if pair.label == "success" and paired:
            ri = qi  # the answer to this question
        elif pair.label == "wrong:same_type":
            others = [i for i in by_split[split][pair.reply_pool] if i != qi]
            if not others:
                continue
            ri = rng.choice(others)
        else:
            ri = rng.choice(by_split[split][pair.reply_pool])
        texts = _Texts(sim.texts, sim.fills, rng)  # one order or product per example
        request = light(texts.fill(pair.request_pool, qi)[0], rng)
        reply = paraphrase(texts.fill(pair.reply_pool, ri)[0], rng)
        signals = {name: sample(d, rng, texts)[0] for name, d in pair.recipe.signals.items()}
        behaviour: dict[str, float] = {
            kind: _level(signals.get(name))
            for kind, name in features.behaviour.items()
            if kind in BEHAVIOURS
        }
        true = "wrong" if want_wrong else "success"
        flipped = rng.random() < spec.label_noise
        label = ("success" if true == "wrong" else "wrong") if flipped else true
        v_ok, v_bad = _values(cc, pair.ttype, signals)
        out.append(
            Example(
                industry=industry,
                transaction_type=pair.ttype,
                request=request,
                reply=reply,
                behaviour=behaviour,
                label=label,
                true_label=true,
                request_template=f"{pair.request_pool}#{qi}",
                reply_template=f"{pair.reply_pool}#{ri}",
                split=split,
                value_success=v_ok,
                value_wrong=v_bad,
            )
        )
    return out


def _templates_in(
    industry: str, pools: Mapping[str, list[str]], split: str, aligned: Mapping[str, str]
) -> dict[str, list[int]]:
    """Template indexes of each pool in `split`. An answer pool aligned to a question
    pool takes the question pool's split, so a question and its answer stay together."""
    answer_of = {a: q for q, a in aligned.items()}
    out: dict[str, list[int]] = {}
    for pool, items in pools.items():
        source = answer_of.get(pool, pool)
        where = splits_of(industry, source, len(items))
        out[pool] = [i for i in range(len(items)) if where[i] == split]
    return out


def _level(v: Any) -> float:
    """A behaviour signal as 0..1: a flag, or a score clipped to the range."""
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, int | float):
        return min(1.0, max(0.0, float(v)))
    return 0.0


def _values(cc: CompiledConfig, ttype: str, signals: Mapping[str, Any]) -> tuple[float, float]:
    ctx: dict[str, Any] = {"transaction_type": ttype, **signals}
    derive_dimensions(ctx, cc.derive)
    ok = price(ctx, Outcome.SUCCESS, None, cc).value
    bad = price(ctx, Outcome.WRONG, None, cc).value
    return ok, bad
