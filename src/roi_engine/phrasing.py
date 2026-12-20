"""Conditions in plain language, from the config's own labels.

One renderer for every place a person reads a condition: the fixes on Overview, a
receipt's "why it ended", and a result's reason. `describe()` in the DSL stays the
exact, technical form (`step_repeats >= 2`); this module says the same thing in words
("repeat a step twice or more"), with no domain knowledge of its own:

- Values (journeys, channels, teams…) read through the config's `labels`.
- Signals read through `signal_labels`: a noun ("similarity between turns"), and
  optionally a verb for counts and yes/no facts ("repeat a step") and a unit.
  The engine labels its own derived signals; a config may relabel them.
- Dimensions the engine defines (journey, channel, team…) have fixed phrasings,
  because they are engine concepts, not industry words.

Four forms:
- `predicate`: what a group of transactions does, plural, for sentences such as
  "a quarter of them repeat a step twice or more".
- `criterion`: the same without a subject, for one result's reason: "similarity
  between turns of at least 0.85".
- `modifier`: the same, placed after a noun: "transactions in the Billing journey".
- `evidence`: one leaf with the value a transaction actually had, for a receipt.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from roi_engine.config.schema import IndustryConfig, SignalLabel
from roi_engine.dsl import Condition, Evidence

DERIVED: dict[str, SignalLabel] = {
    "loop_score": SignalLabel(noun="similarity between turns"),
    "step_repeats": SignalLabel(noun="repeated steps", verb="repeat a step"),
    "idle_closed": SignalLabel(noun="closed after going quiet", verb="close after going quiet"),
    "event_count": SignalLabel(noun="events"),
    "duration_s": SignalLabel(noun="duration", unit="s"),
    "loop_start": SignalLabel(noun="turn where the loop starts"),
}
"""Labels for the signals the engine derives for every industry."""

_DIMENSIONS: dict[str, tuple[str, str]] = {
    # dimension: (positive, negative) with {v} for the value label(s)
    "journey": ("are in the {v} journey", "are not in the {v} journey"),
    "channel": ("come in on {v}", "do not come in on {v}"),
    "team": ("are handled by {v}", "are not handled by {v}"),
    "primary_team": ("are handled by {v}", "are not handled by {v}"),
    "transaction_type": ("are {v} requests", "are not {v} requests"),
    "modality": ("are {v} transactions", "are not {v} transactions"),
    "handling_mode": ("are handled {v}", "are not handled {v}"),
    "outcome": ("ended {v}", "did not end {v}"),
}

_AT_LEAST = {"gte": "at least", "gt": "more than", "lte": "at most", "lt": "less than"}


def humanise(name: str) -> str:
    """`order_status` → `order status` (lower case: it sits inside a sentence)."""
    return name.replace("_", " ").strip()


def _number(v: float | int) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if float(v).is_integer():
        return f"{int(v):,}"
    return f"{v:,.2f}".rstrip("0").rstrip(".")


def _times(n: int) -> str:
    return {1: "once", 2: "twice"}.get(n, f"{n:,} times")


def _either(items: Sequence[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} or {items[-1]}"


def _both(items: Sequence[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def _negate(verb: str) -> str:
    head, _, rest = verb.partition(" ")
    if head in ("are", "is", "were", "was", "have", "has", "can"):
        return f"{head} not {rest}".strip()
    return f"do not {verb}"


@dataclass(frozen=True, slots=True)
class Phrasebook:
    labels: Mapping[str, str]
    signals: Mapping[str, SignalLabel]

    @classmethod
    def of(cls, cfg: IndustryConfig) -> Phrasebook:
        """From an IndustryConfig: its value labels and its signal labels over the
        engine's defaults."""
        return cls(dict(cfg.labels), {**DERIVED, **cfg.signal_labels})

    # ------------------------------------------------------------------ words

    def value(self, v: Any) -> str:
        if isinstance(v, int | float):  # bool is an int too
            return _number(v)
        if isinstance(v, str):
            return self.labels.get(v, humanise(v))
        return str(v)

    def signal(self, field: str) -> SignalLabel:
        return self.signals.get(field) or SignalLabel(noun=humanise(field))

    def _amount(self, field: str, v: Any) -> str:
        unit = self.signal(field).unit
        return f"{self.value(v)} {unit}" if unit else self.value(v)

    # ------------------------------------------------------------------ forms

    def predicate(self, cond: Condition) -> str:
        """Plural, present tense: what the transactions do or have."""
        if cond.all_ is not None:
            return _both([self.predicate(c) for c in cond.all_])
        if cond.any_ is not None:
            return _either([self.predicate(c) for c in cond.any_])
        if cond.not_ is not None:
            return f"do not satisfy this: {self.predicate(cond.not_)}"
        assert cond.field is not None
        assert cond.op is not None
        return self._leaf(cond.field, cond.op, cond.value)

    def criterion(self, cond: Condition) -> str:
        """Without a subject, for one transaction's reason: "similarity between turns of
        at least 0.85", "escalated and resolved"."""
        if cond.all_ is not None:
            return _both([self.criterion(c) for c in cond.all_])
        if cond.any_ is not None:
            return _either([self.criterion(c) for c in cond.any_])
        if cond.not_ is not None:
            return f"not this: {self.criterion(cond.not_)}"
        text = self.predicate(cond)
        for head, keep in (("have no ", "no "), ("have ", ""), ("are not ", "not "), ("are ", "")):
            if text.startswith(head):
                return keep + text[len(head) :]
        return text

    def modifier(self, cond: Condition) -> str:
        """After a noun: "in the Billing journey", "that come in on Voice"."""
        text = self.predicate(cond)
        if text.startswith("are ") and " and " not in text and " or " not in text:
            return text[4:]
        return f"that {text}"

    def evidence(self, e: Evidence) -> str:
        """`similarity between turns: 0.91 (at least 0.85 needed)`. The value it had is
        shown to the threshold's decimals, so 1 against 0.85 reads 1.00."""
        label = self.signal(e.field)
        if e.field in _DIMENSIONS:
            return f"{humanise(e.field)} {self.value(e.actual)}"
        if e.op == "exists":
            return f"{label.noun} {'present' if e.held else 'missing'}"
        if isinstance(e.value, bool):
            actual = "missing" if e.actual is None else self._amount(e.field, e.actual)
            return f"{label.noun} {actual}"
        actual = "missing" if e.actual is None else self._like(e.field, e.actual, e.value)
        need = self._requirement(e.field, e.op, e.value)
        return f"{label.noun}: {actual} ({need} needed)"

    def _like(self, field: str, actual: Any, threshold: Any) -> str:
        """`actual` with as many decimals as a fractional threshold has."""
        number = (int, float)
        if (
            isinstance(threshold, float)
            and not threshold.is_integer()
            and isinstance(actual, number)
            and not isinstance(actual, bool)
        ):
            places = len(repr(threshold).split(".")[1])
            unit = self.signal(field).unit
            text = f"{float(actual):.{places}f}"
            return f"{text} {unit}" if unit else text
        return self._amount(field, actual)

    # ------------------------------------------------------------------ leaves

    def _requirement(self, field: str, op: str, v: Any) -> str:
        if op in _AT_LEAST:
            return f"{_AT_LEAST[op]} {self._amount(field, v)}"
        if op == "in":
            return _either([self.value(x) for x in v])
        if op == "neq":
            return f"anything but {self._amount(field, v)}"
        return self._amount(field, v)

    def _leaf(self, field: str, op: str, v: Any) -> str:
        if field in _DIMENSIONS and op in ("eq", "neq", "in"):
            yes, no = _DIMENSIONS[field]
            values = v if isinstance(v, list) else [v]
            return (no if op == "neq" else yes).format(v=_either([self.value(x) for x in values]))
        label = self.signal(field)
        if op == "exists":
            return f"have {label.noun}" if v in (None, True) else f"have no {label.noun}"
        if isinstance(v, bool) and op in ("eq", "neq"):
            positive = (v is True) == (op == "eq")
            if label.verb:
                return label.verb if positive else _negate(label.verb)
            if " " not in label.noun and label.noun.endswith("ed"):  # escalated, resolved
                return f"are {label.noun}" if positive else f"are not {label.noun}"
            return f"have {label.noun}" if positive else f"have no {label.noun}"
        if label.verb and isinstance(v, int) and op in ("eq", "neq", "gt", "gte", "lt", "lte"):
            return self._counted(label.verb, op, v)
        if op == "in":
            return f"have {label.noun} {self._requirement(field, op, v)}"
        if op == "eq":
            return f"have {label.noun} {self._amount(field, v)}"
        if op in _AT_LEAST:
            return f"have {label.noun} of {self._requirement(field, op, v)}"
        return f"have {label.noun} {self._requirement(field, op, v)}"

    @staticmethod
    def _counted(verb: str, op: str, n: int) -> str:
        """`repeat a step twice or more`, `never repeat a step`."""
        if op == "gt":
            op, n = "gte", n + 1
        if op == "lt":
            op, n = "lte", n - 1
        if op == "gte":
            return verb if n <= 1 else f"{verb} {_times(n)} or more"
        if op == "lte":
            return f"never {verb}" if n <= 0 else f"{verb} at most {_times(n)}"
        if op == "eq":
            return f"never {verb}" if n == 0 else f"{verb} exactly {_times(n)}"
        return f"{_negate(verb)} exactly {_times(n)}"  # neq
