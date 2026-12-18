"""A labelled training corpus, generated from a config's own templates.

Separate from the demo data: the demo is a realistic mix (few wrong replies), while
a classifier needs both classes in quantity. The corpus is class-balanced, a few
thousand examples per industry (`classification.ml.corpus.size`), built from:

- **success**: when the question and answer pools are index-aligned (the same
  length: answer i answers question i), a question with its own answer, with the same
  order number or product in both;
- **wrong**, half and half where both exist: an off-topic reply from the type's
  labelled wrong recipe, or a reply written for another transaction type. (Not the
  same type's answer to another question: answers within a type are often
  interchangeable, so that label would often be wrong itself.)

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

**Folds within training.** Each training template also gets one of `FOLDS` folds, by
the same kind of stable hash (an answer takes its question's fold), and a training
example draws its request and its reply from one fold. Cross-validation uses these
folds, so no request or reply template is on both sides of a fold.

**Frozen splits.** Each split, and each training fold, has a fixed number of examples,
and every example has its own random stream, so a change to how training examples are
drawn never changes the calibration or test split, and a change to one template changes
only the examples that use it. `fingerprint(test examples)` hashes the test
split; the committed `models/test_split.json` records it, and a test fails if it moves,
because the judge's cached answers and every reported figure are tied to that split.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping, Sequence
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
"""Percent of templates, and of examples, in each split."""
FOLDS = 5
"""Cross-validation folds within the training split, by template."""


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


def folds_of(industry: str, pool: str, size: int) -> list[int | None]:
    """The fold of each training template in a pool (None outside training): the
    training templates ranked by a second stable hash, dealt round-robin into folds,
    so a pool with five or more training templates reaches every fold."""
    where = splits_of(industry, pool, size)
    train = sorted(
        (i for i in range(size) if where[i] == "train"),
        key=lambda i: hashlib.sha256(f"fold:{industry}:{pool}#{i}".encode()).hexdigest(),
    )
    out: list[int | None] = [None] * size
    for rank, i in enumerate(train):
        out[i] = rank % FOLDS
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
    fold: int | None = None
    """The cross-validation fold of a training example's templates; None elsewhere."""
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
    # A reply written for another type answers a different question: wrong here. (The
    # same type's answer to another question is not used: answers within a type are
    # often interchangeable, "order X arrives Friday" fits most status questions, so
    # calling it wrong would be a wrong label.)
    for p in [p for p in found if p.label == "success"]:
        for other, (pool, _) in success_pools.items():
            if other != p.ttype and pool != p.reply_pool:
                found.append(_Pair(p.ttype, p.request_pool, pool, "wrong:other", wrong_recipe))
    return found


def generate(
    industry: str,
    cfg: IndustryConfig,
    cc: CompiledConfig,
    *,
    seed: int = 11,
    train_seed: int | None = None,
    splits: Sequence[str] = SPLITS,
) -> list[Example]:
    """The class-balanced corpus for one industry (empty if it has no labelled recipes):
    a fixed number of examples per split, and per fold within training, each drawn
    from its own random stream. `train_seed` draws the training split again (for
    repeated cross-validation) and leaves calibration and test as they are; `splits`
    limits which splits are drawn."""
    sim = cfg.simulation
    spec = cfg.classification.ml.corpus
    options = pairs(cfg)
    if sim is None or not any(p.label == "success" for p in options):
        return []
    aligned = aligned_answers(sim, cfg.signals.ml_text)
    out: list[Example] = []
    for split, share in zip(SPLITS, SHARES, strict=True):
        if split not in splits:
            continue
        count = round(spec.size * share / 100)
        if split == "train":
            for fold in range(FOLDS):
                n = count // FOLDS + (1 if fold < count % FOLDS else 0)
                where = _templates_in(industry, sim.texts, split, aligned, fold)
                draw = seed if train_seed is None else train_seed
                stream = f"{draw}:{industry}:{split}:{fold}"
                out += _draw(industry, cfg, cc, options, aligned, where, split, fold, n, stream)
        else:
            where = _templates_in(industry, sim.texts, split, aligned)
            stream = f"{seed}:{industry}:{split}"
            out += _draw(industry, cfg, cc, options, aligned, where, split, None, count, stream)
    return out


def _draw(
    industry: str,
    cfg: IndustryConfig,
    cc: CompiledConfig,
    options: list[_Pair],
    aligned: Mapping[str, str],
    where: Mapping[str, list[int]],
    split: str,
    fold: int | None,
    count: int,
    stream: str,
) -> list[Example]:
    """`count` examples, alternating success and wrong, from the templates in `where`,
    each from its own random stream."""
    sim = cfg.simulation
    assert sim is not None
    spec = cfg.classification.ml.corpus
    features = cfg.classification.ml.features
    shares = {t: s.share for t, s in sim.types.items()}
    out: list[Example] = []
    for k in range(count):
        # Each example draws from its own stream, so editing one template changes only
        # the examples that use it, never the ones after it.
        rng = random.Random(f"{stream}:{k}")  # noqa: S311  (a reproducible corpus)
        want_wrong = k % 2 == 1
        candidates = [
            p
            for p in options
            if (p.label != "success") == want_wrong
            and where.get(p.request_pool)
            and where.get(p.reply_pool)
        ]
        if not candidates:
            continue
        if want_wrong:  # each kind of wrong reply equally often
            kinds = {p.label for p in candidates}
            kind = rng.choice(sorted(kinds))
            candidates = [p for p in candidates if p.label == kind]
        weights = [shares.get(p.ttype, 1.0) for p in candidates]
        pair = rng.choices(candidates, weights=weights)[0]
        qi = rng.choice(where[pair.request_pool])
        paired = aligned.get(pair.request_pool) == pair.reply_pool
        # A paired success answers its own question; anything else draws a reply.
        ri = qi if pair.label == "success" and paired else rng.choice(where[pair.reply_pool])
        texts = _Texts(sim.texts, sim.fills, rng)  # one order or product per example
        request = light(texts.fill(pair.request_pool, qi)[0], rng)
        # A reply written for another type gets its own values: "your cancelled order
        # #A3105 is refunded" would read as an answer to "when will #A3105 arrive".
        own = _Texts(sim.texts, sim.fills, rng) if pair.label == "wrong:other" else texts
        reply = paraphrase(own.fill(pair.reply_pool, ri)[0], rng)
        # The reply is drawn above, from this split's templates. A text signal sampled
        # here would draw from the whole pool, and its random draws would tie this
        # split to templates in the others.
        signals = {
            name: sample(d, rng, texts)[0]
            for name, d in pair.recipe.signals.items()
            if not (isinstance(d, dict) and "text" in d)
        }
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
                fold=fold,
            )
        )
    return out


def fingerprint(examples: Sequence[Example]) -> str:
    """A hash of a split's examples, in order: everything the classifier and the judge
    read, and both labels. Equal fingerprints mean an identical split."""
    h = hashlib.sha256()
    for e in examples:
        row = [
            e.industry,
            e.transaction_type,
            e.request,
            e.reply,
            sorted(e.behaviour.items()),
            e.label,
            e.true_label,
            e.request_template,
            e.reply_template,
            e.value_success,
            e.value_wrong,
        ]
        h.update(json.dumps(row).encode())
        h.update(b"\n")
    return h.hexdigest()[:16]


def template_splits(industry: str, cfg: IndustryConfig) -> dict[str, str]:
    """Each template id (`pool#index`) -> its split, exactly as the corpus assigns it (an
    answer takes its question's split). Anything that asks whether a reply in traffic
    is held out must use this, not `splits_of` on the reply's own pool."""
    sim = cfg.simulation
    if sim is None:
        return {}
    aligned = aligned_answers(sim, cfg.signals.ml_text)
    out: dict[str, str] = {}
    for split in SPLITS:
        for pool, idx in _templates_in(industry, sim.texts, split, aligned).items():
            out.update({f"{pool}#{i}": split for i in idx})
    return out


def _templates_in(
    industry: str,
    pools: Mapping[str, list[str]],
    split: str,
    aligned: Mapping[str, str],
    fold: int | None = None,
) -> dict[str, list[int]]:
    """Template indexes of each pool in `split` (and in `fold`, when given). An answer
    pool aligned to a question pool takes the question pool's split and fold, so a
    question and its answer stay together."""
    answer_of = {a: q for q, a in aligned.items()}
    out: dict[str, list[int]] = {}
    for pool, items in pools.items():
        source = answer_of.get(pool, pool)
        where = splits_of(industry, source, len(items))
        folds = folds_of(industry, source, len(items)) if fold is not None else None
        out[pool] = [
            i
            for i in range(len(items))
            if where[i] == split and (folds is None or folds[i] == fold)
        ]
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
