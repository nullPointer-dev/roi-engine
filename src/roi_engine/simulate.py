"""Demo data from a config's `simulation:` block. Nothing here knows an industry.

The block says how many transactions arrive per day, which transaction types and
channels they use, and for each type a weighted set of *recipes*. A recipe says
how one transaction unfolds: its user turns (text from template pools, with an
optional repeated question), or its process steps (with optional repeats), the
signals on every event and on the last one, and whether it reaches a terminal
event. The engine then classifies what was generated, like any real traffic:
the generator never writes an outcome.

Signal names come from the config: turns go into the field named by
`signals.loop_detection.source` (embedding) and their token counts into
`signals.turn_tokens`; steps go into the loop-detection source (sequence).

The same block drives the bills for completed months (see `plan_actuals`), so a
new industry added from YAML alone gets demo data and bills with no code change.
"""

from __future__ import annotations

import math
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from roi_engine.allocation import Actual
from roi_engine.config.simulation import Dist, Recipe, SimulationConfig, Spike
from roi_engine.models import Provenance, Result

# ---------------------------------------------------------------- text


_PLACEHOLDER = re.compile(r"\{(\w+)\}")
_FILLERS = ("hi, ", "hello, ", "um ", "ok so ", "quick question, ", "")
_ENDINGS = ("", "", "?", "??", " please", " thanks", "!")


def _typo(text: str, rng: random.Random) -> str:
    letters = [i for i, c in enumerate(text[:-1]) if c.isalpha() and text[i + 1].isalpha()]
    if not letters:
        return text
    i = rng.choice(letters)
    return text[:i] + text[i + 1] + text[i] + text[i + 2 :]


def paraphrase(text: str, rng: random.Random) -> str:
    """Surface noise (filler, case, punctuation, a typo) so no two texts are identical."""
    out = text.strip().rstrip("?.!")
    if rng.random() < 0.35:
        out = rng.choice(_FILLERS) + out[:1].lower() + out[1:]
    if rng.random() < 0.3:
        out = out.lower()
    if rng.random() < 0.2:
        out = _typo(out, rng)
    return out + rng.choice(_ENDINGS)


def light(text: str, rng: random.Random) -> str:
    """Case, punctuation and an occasional typo: how a person retypes the same question."""
    out = text.strip().rstrip("?.!")
    if rng.random() < 0.4:
        out = out.lower()
    if rng.random() < 0.15:
        out = _typo(out, rng)
    return out + rng.choice(("", "?", "??", "!"))


@dataclass(slots=True)
class _Texts:
    """Template filling for one transaction (or one corpus example): a placeholder keeps
    the value it first got, so the reply names the order the person asked about. A
    placeholder `new_X` (say `{new_day}`) always differs from `X`, so "move my Friday
    slot" is never answered with Friday."""

    pools: Mapping[str, Sequence[str]]
    fills: Mapping[str, Sequence[str]]
    rng: random.Random
    memo: dict[str, str] = field(default_factory=dict)

    def fill(self, pool: str, index: int | None = None) -> tuple[str, int]:
        """(text with placeholders filled, template index)."""
        templates = self.pools[pool]
        i = self.rng.randrange(len(templates)) if index is None else index

        def one(m: re.Match[str]) -> str:
            name = m.group(1)
            if name in self.memo:
                return self.memo[name]
            values = self.fills.get(name)
            if values:
                # `new_X` is never the value X already has (a move goes to another day),
                # and X is never the value new_X already has.
                pair = name[4:] if name.startswith("new_") else f"new_{name}"
                taken = self.memo.get(pair)
                value = self.rng.choice([v for v in values if v != taken] or list(values))
            elif name == "days":
                value = str(self.rng.randint(2, 9))
            elif name in ("n", "amount", "id"):
                value = str(self.rng.randint(100, 99999))
            else:
                return m.group(0)
            self.memo[name] = value
            return value

        return _PLACEHOLDER.sub(one, templates[i]), i

    def render(self, pool: str, index: int | None = None) -> tuple[str, str]:
        """(paraphrased text, template id), for replies and other free text."""
        text, i = self.fill(pool, index)
        return paraphrase(text, self.rng), f"{pool}#{i}"

    def distinct(self, pool: str, k: int, exclude: int) -> list[int]:
        """k template indexes other than `exclude`, without repeats while the pool lasts."""
        others = [i for i in range(len(self.pools[pool])) if i != exclude]
        self.rng.shuffle(others)
        return [others[i % len(others)] for i in range(k)] if others else [exclude] * k


def aligned_answers(sim: SimulationConfig, reply_field: str | None) -> dict[str, str]:
    """Question pool -> the answer pool its type's success recipe replies from, when the
    two are the same length: such pools are written index-aligned, so answer i answers
    question i. A reply drawn from that pool answers the first turn's template."""
    out: dict[str, str] = {}
    for spec in sim.types.values():
        for recipe in spec.recipes.values():
            reply = recipe.signals.get(reply_field) if reply_field else None
            if recipe.label != "success" or recipe.turns is None or not isinstance(reply, dict):
                continue
            answers = str(reply.get("text", ""))
            question = recipe.turns.pool
            if answers in sim.texts and len(sim.texts[answers]) == len(sim.texts[question]):
                out.setdefault(question, answers)
    return out


# ---------------------------------------------------------------- distributions


def sample(
    spec: Dist, rng: random.Random, texts: _Texts, answer: Mapping[str, int] | None = None
) -> tuple[Any, str | None]:
    """A value from a distribution spec, plus a template id when it is text. `answer`
    maps an answer pool to the template index that answers the question asked."""
    if not isinstance(spec, dict):
        return spec, None
    if "text" in spec:
        pool = str(spec["text"])
        return texts.render(pool, (answer or {}).get(pool))
    value: Any
    if "uniform" in spec:
        a, b = spec["uniform"]
        value = rng.uniform(a, b)
    elif "normal" in spec:
        mean, sd = spec["normal"]
        value = rng.gauss(mean, sd)
    elif "lognormal" in spec:
        mu, sigma = spec["lognormal"]
        value = rng.lognormvariate(mu, sigma)
    elif "choice" in spec:
        options = spec["choice"]
        return rng.choices(list(options), weights=list(options.values()))[0], None
    elif "chance" in spec:
        return rng.random() < float(spec["chance"]), None
    else:
        raise ValueError(f"unknown distribution {spec!r}")
    value = max(value, spec.get("min", 0.0))
    if "max" in spec:
        value = min(value, spec["max"])
    places = spec.get("round")
    if places is not None:
        value = round(value, int(places))
        if int(places) == 0:
            value = int(value)
    return value, None


def _pick(weights: Mapping[str, float], rng: random.Random) -> str:
    return rng.choices(list(weights), weights=list(weights.values()))[0]


# ---------------------------------------------------------------- generation


@dataclass(slots=True)
class Generated:
    events: list[dict[str, Any]] = field(default_factory=list)
    labelled: list[dict[str, Any]] = field(default_factory=list)
    """Reply texts with the outcome they were written to show, for the classifier."""
    truth: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Per transaction: the outcome its recipe was written to produce, and its reply's
    template (if any), for evaluating the whole classification chain."""
    transactions: int = 0


@dataclass(slots=True, frozen=True)
class Fields:
    """Signal names the generator writes, read from the config."""

    turns: str | None
    turn_tokens: str | None
    step: str | None
    text: str | None


def fields_of(cfg: Any) -> Fields:
    ld = cfg.signals.loop_detection
    return Fields(
        turns=ld.source if ld and ld.method == "embedding" else None,
        turn_tokens=cfg.signals.turn_tokens,
        step=ld.source if ld and ld.method == "sequence" else None,
        text=cfg.signals.ml_text,
    )


def _spike_factor(
    spikes: Iterable[Spike], day: date, anchor: date, ttype: str, recipe: str
) -> float:
    factor = 1.0
    for s in spikes:
        if s.transaction_types and ttype not in s.transaction_types:
            continue
        if s.dates is not None:
            inside = s.dates[0] <= day <= s.dates[1]
        else:
            assert s.days_ago is not None
            far, near = max(s.days_ago), min(s.days_ago)
            inside = anchor - timedelta(days=far) <= day <= anchor - timedelta(days=near)
        if inside:
            factor *= s.weights.get(recipe, 1.0)
    return factor


def simulate(
    industry: str,
    cfg: Any,
    *,
    end: datetime,
    days: int = 90,
    scale: float = 1.0,
    seed: int = 7,
    open_minutes: int = 20,
) -> Generated:
    """Generate `days` of traffic ending at `end` for one industry's config.

    Transactions that start in the last `open_minutes` get no terminal event, so they
    are still open when scored. `cfg` is an IndustryConfig with a simulation block."""
    sim: SimulationConfig = cfg.simulation
    if sim is None:
        raise ValueError(f"{industry} has no simulation block")
    rng = random.Random(f"{seed}:{industry}")  # noqa: S311  (reproducible demo data)
    names = fields_of(cfg)
    answers = aligned_answers(sim, names.text)
    zone = ZoneInfo(cfg.timezone)
    end = end.astimezone(UTC)
    anchor = end.astimezone(zone).date()
    out = Generated()
    shares = {name: t.share for name, t in sim.types.items()}
    counter = 0
    for offset in range(days - 1, -1, -1):
        day = anchor - timedelta(days=offset)
        volume = sim.daily_volume * scale * (sim.weekend_factor if day.weekday() >= 5 else 1.0)
        count = max(0, round(rng.gauss(volume, math.sqrt(volume) if volume > 0 else 0)))
        for _ in range(count):
            hour = rng.uniform(sim.hours[0], sim.hours[1])
            start = datetime.combine(day, time(), zone) + timedelta(hours=hour)
            start = start.astimezone(UTC)
            if start > end:
                continue
            ttype = _pick(shares, rng)
            spec = sim.types[ttype]
            weights = {
                name: r.weight * _spike_factor(sim.spikes, day, anchor, ttype, name)
                for name, r in spec.recipes.items()
            }
            name = _pick(weights, rng)
            recipe = spec.recipes[name]
            channel = _pick(recipe.channels or spec.channels or sim.channels, rng)
            counter += 1
            txn_id = f"{industry[:3]}-{seed}-{counter:07d}"
            still_open = (end - start) < timedelta(minutes=open_minutes)
            # Each transaction draws from its own stream, so adding a signal to one
            # recipe changes that recipe's transactions, not every one after it.
            own = random.Random(f"{seed}:{txn_id}")  # noqa: S311  (reproducible demo data)
            events, label = _transaction(
                txn_id,
                industry,
                ttype,
                channel,
                start,
                recipe,
                sim,
                names,
                _Texts(sim.texts, sim.fills, own),
                own,
                still_open,
                answers,
            )
            if any(datetime.fromisoformat(e["timestamp"]) > end for e in events):
                events = [e for e in events if datetime.fromisoformat(e["timestamp"]) <= end]
                if not events:
                    continue
                for e in events:
                    for k in sim.terminal_signals:
                        e["signals"].pop(k, None)
            out.events.extend(events)
            out.transactions += 1
            if label is not None:
                out.labelled.append(label)
            truth = recipe.outcome or recipe.label
            if truth is not None:
                out.truth[txn_id] = {
                    "outcome": truth,
                    "template": label["template"] if label else None,
                    "recipe": name,
                }
    return out


def live_transaction(
    industry: str, cfg: Any, *, now: datetime, txn_id: str, rng: random.Random
) -> list[dict[str, Any]]:
    """One complete transaction for live mode, drawn as `simulate` draws them (type by
    share, recipe by weight, then channel) without the dated spikes, and ending now:
    its events keep their spacing and the last one is stamped `now`. `cfg` is an
    IndustryConfig with a simulation block."""
    sim: SimulationConfig = cfg.simulation
    if sim is None:
        raise ValueError(f"{industry} has no simulation block")
    names = fields_of(cfg)
    ttype = _pick({name: t.share for name, t in sim.types.items()}, rng)
    spec = sim.types[ttype]
    recipe = spec.recipes[_pick({n: r.weight for n, r in spec.recipes.items()}, rng)]
    channel = _pick(recipe.channels or spec.channels or sim.channels, rng)
    events, _ = _transaction(
        txn_id,
        industry,
        ttype,
        channel,
        now,
        recipe,
        sim,
        names,
        _Texts(sim.texts, sim.fills, rng),
        rng,
        False,
        aligned_answers(sim, names.text),
    )
    shift = now - datetime.fromisoformat(events[-1]["timestamp"])
    for e in events:
        e["timestamp"] = (datetime.fromisoformat(e["timestamp"]) + shift).isoformat()
    return events


def _transaction(
    txn_id: str,
    industry: str,
    ttype: str,
    channel: str,
    start: datetime,
    recipe: Recipe,
    sim: SimulationConfig,
    names: Fields,
    texts: _Texts,
    rng: random.Random,
    still_open: bool,
    answers: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    steps: list[dict[str, Any]] = []
    answer: dict[str, int] = {}
    if recipe.turns is not None and names.turns:
        t = recipe.turns
        n = rng.randint(*t.count)
        repeats = rng.randint(*t.repeat)
        base, index = texts.fill(t.pool)
        if answers and t.pool in answers:  # the reply answers this first question
            answer[answers[t.pool]] = index
        turns = [light(base, rng) for _ in range(1 + repeats)]
        turns += [
            light(texts.fill(t.pool, i)[0], rng)
            for i in texts.distinct(t.pool, max(0, n - 1), index)
        ]
        if repeats:  # the repeat can come back after the person tried another question
            rest = turns[1:]
            rng.shuffle(rest)
            turns = [turns[0], *rest]
        for text in turns:
            signals: dict[str, Any] = {names.turns: [text]}
            if names.turn_tokens:
                tokens, _ = sample(t.tokens, rng, texts)
                signals[names.turn_tokens] = [tokens]
            steps.append(signals)
    elif recipe.steps and names.step:
        steps = [{names.step: s} for s in recipe.steps]
    if not steps:
        steps = [{}]

    events = []
    ts = start
    label = None
    for i, step_signals in enumerate(steps):
        signals = dict(step_signals)
        for name, spec in {**recipe.each_event, **sim.channel_signals.get(channel, {})}.items():
            signals[name], _ = sample(spec, rng, texts)
        if i == len(steps) - 1:
            for name, spec in recipe.signals.items():
                # A reply written for another type (intent confusion) is about another
                # order or amount: it gets its own fill values, as in the corpus.
                source = (
                    _Texts(sim.texts, sim.fills, rng)
                    if _other_type(spec, recipe, answers)
                    else texts
                )
                value, template = sample(spec, rng, source, answer)
                signals[name] = value
                if recipe.label and name == names.text and template:
                    label = {
                        "industry": industry,
                        "transaction_id": txn_id,
                        "text": value,
                        "label": recipe.label,
                        "template": template,
                    }
            if recipe.terminal and not still_open:
                for key, value in sim.terminal_signals.items():
                    signals.setdefault(key, value)
        events.append(
            {
                "event_id": f"{txn_id}-{i + 1}",
                "transaction_id": txn_id,
                "tenant": sim.tenant,
                "industry": industry,
                "modality": sim.modality,
                "transaction_type": ttype,
                "channel": channel,
                "timestamp": ts.isoformat(),
                "signals": signals,
            }
        )
        ts += timedelta(minutes=rng.uniform(*sim.gap_minutes))
    return events, label


def _other_type(spec: Dist, recipe: Recipe, answers: Mapping[str, str] | None) -> bool:
    """Whether a text signal replies from another question pool's aligned answers."""
    if not isinstance(spec, dict) or "text" not in spec or not answers:
        return False
    own = answers.get(recipe.turns.pool) if recipe.turns is not None else None
    return str(spec["text"]) in answers.values() and str(spec["text"]) != own


# ---------------------------------------------------------------- bills


def plan_actuals(
    results: Iterable[Result],
    cfg: Any,
    *,
    periods: Mapping[str, float],
    scale: float,
    seed: int = 7,
) -> list[Actual]:
    """Bills for completed months, shaped by the simulation block.

    `periods` maps YYYY-MM to the share of that month inside the generated window
    (a partial first month gets a prorated bill). Capacity pools are billed their
    estimate and paid for enough capacity that the configured utilisation is used;
    other allocated pools are billed their estimate; measured pools are billed what
    was measured plus a small invoice gap. Estimates are per month at SEED_SCALE=1,
    so bills scale with the data and per-transaction costs do not.
    """
    sim: SimulationConfig = cfg.simulation
    rng = random.Random(f"{seed}:bills")  # noqa: S311
    units: dict[tuple[str, str], float] = defaultdict(float)
    measured: dict[tuple[str, str], float] = defaultdict(float)
    zone = ZoneInfo(cfg.timezone)
    for r in results:
        period = r.ts.astimezone(zone).strftime("%Y-%m")
        if period not in periods:
            continue
        for line in r.cost_lines:
            if line.pool is None:
                continue
            if line.provenance is Provenance.MEASURED:
                measured[(line.pool, period)] += line.original_amount or line.amount
            else:
                units[(line.pool, period)] += line.units or 0.0
    bills = []
    for period, share in sorted(periods.items()):
        for pool in cfg.cost_pools:
            noise = 1 + rng.uniform(-sim.actuals.noise, sim.actuals.noise)
            if pool.method == "measured":
                spent = measured.get((pool.name, period), 0.0)
                if spent:
                    bills.append(
                        Actual(
                            period,
                            pool.name,
                            spent * (1 + sim.actuals.invoice_gap) * noise,
                            pool.currency,
                        )
                    )
                continue
            amount = (pool.estimate_monthly or 0.0) * scale * share * noise
            capacity = None
            if pool.method == "capacity":
                used = units.get((pool.name, period), 0.0)
                util = sim.actuals.utilisation.get(pool.name, sim.actuals.default_utilisation)
                capacity = used / util if used else None
            bills.append(Actual(period, pool.name, amount, pool.currency, capacity))
    return bills


def day_end(last_day: date, timezone: str) -> datetime:
    """The last instant of `last_day` in `timezone`, as UTC: where a demo window ends.

    The demo is pinned to a date rather than to the clock, so it tells the same
    story whenever it is seeded."""
    after = datetime.combine(last_day + timedelta(days=1), time(), ZoneInfo(timezone))
    return (after - timedelta(microseconds=1)).astimezone(UTC)


def completed_periods(start: date, end: date) -> dict[str, float]:
    """Completed months from `start` up to (not including) the month of `end`,
    each with the share of its days that fall on or after `start`."""
    out: dict[str, float] = {}
    month = date(start.year, start.month, 1)
    current = date(end.year, end.month, 1)
    while month < current:
        nxt = date(month.year + (month.month == 12), month.month % 12 + 1, 1)
        days = (nxt - month).days
        covered = (nxt - max(month, start)).days
        out[month.strftime("%Y-%m")] = covered / days
        month = nxt
    return out


__all__ = [
    "Generated",
    "SimulationConfig",
    "completed_periods",
    "day_end",
    "paraphrase",
    "plan_actuals",
    "sample",
    "simulate",
]
