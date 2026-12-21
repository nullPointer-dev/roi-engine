"""What each config version says about itself and what it re-priced.

The summary is the version's own header paragraph (`# v3: ...`), so the history reads
in the words its author wrote; the price changes compare the resolved value rules,
cost pool estimates, cost driver rates and the shared pricing pin with the version
before. Both are pure functions of the YAML and the resolved config.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

FIRST = "The first version."
_RULE_KEYS = ("type", "outcome", "channel", "journey", "modality")
_PRICING = "_shared/llm_pricing"


def summary(yaml: str, version: int, change_note: str | None) -> str | None:
    """The first sentence of the `# v{n}: ...` header paragraph, capitalised."""
    lines = yaml.splitlines()
    head = re.compile(rf"^#\s*v{version}:\s*(.*)$")
    for i, line in enumerate(lines):
        m = head.match(line)
        if not m:
            continue
        parts = [m.group(1).strip()]
        for cont in lines[i + 1 :]:
            more = re.match(r"^#\s{2,}(\S.*)$", cont)
            if not more:
                break
            parts.append(more.group(1).strip())
        text = " ".join(p for p in parts if p)
        first = re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text, maxsplit=1)[0].strip()
        if first:
            return first[0].upper() + first[1:]
    if version == 1:
        return FIRST
    if change_note and not change_note.lower().startswith("loaded from"):
        return change_note
    return None


@dataclass(frozen=True)
class PriceChange:
    kind: str
    """value_rule, pool, driver or pricing (the shared LLM pricing pin)."""
    what: str
    """The rule id, the pool or driver name, or the shared file's name."""
    old: Any
    new: Any
    label: str | None = None
    rule: dict[str, Any] | None = None
    """For a value rule: what it matches (type, outcome, channel, journey, modality)."""


def _by(items: list[dict[str, Any]] | None, key: str) -> dict[str, dict[str, Any]]:
    return {str(i[key]): i for i in items or [] if i.get(key) is not None}


def _pin(lineage: list[str] | tuple[str, ...]) -> str | None:
    for ref in lineage:
        if ref.startswith(f"{_PRICING}@"):
            return ref.split("@", 1)[1]
    return None


def price_changes(
    before: dict[str, Any] | None,
    after: dict[str, Any],
    before_lineage: list[str] | tuple[str, ...] = (),
    after_lineage: list[str] | tuple[str, ...] = (),
) -> list[PriceChange]:
    """Every price that differs from the version before (all of them for a first version)."""
    old = before or {}
    out: list[PriceChange] = []

    a, b = _by(old.get("value_rules"), "id"), _by(after.get("value_rules"), "id")
    for rid in [*b, *(r for r in a if r not in b)]:
        x, y = a.get(rid), b.get(rid)
        ov = x.get("value") if x else None
        nv = y.get("value") if y else None
        if x is None or y is None or ov != nv:
            src = y or x or {}
            out.append(
                PriceChange(
                    "value_rule",
                    rid,
                    ov,
                    nv,
                    rule={k: src.get(k) for k in _RULE_KEYS},
                )
            )

    a, b = _by(old.get("cost_pools"), "name"), _by(after.get("cost_pools"), "name")
    for name in [*b, *(n for n in a if n not in b)]:
        ov = (a.get(name) or {}).get("estimate_monthly")
        nv = (b.get(name) or {}).get("estimate_monthly")
        if ov != nv:
            label = (b.get(name) or a.get(name) or {}).get("label")
            out.append(PriceChange("pool", name, ov, nv, label=label))

    a, b = _by(old.get("cost_drivers"), "name"), _by(after.get("cost_drivers"), "name")
    for name in [*b, *(n for n in a if n not in b)]:
        ov = (a.get(name) or {}).get("rate")
        nv = (b.get(name) or {}).get("rate")
        if ov != nv:
            label = (b.get(name) or a.get(name) or {}).get("label")
            out.append(PriceChange("driver", name, ov, nv, label=label))

    op, np_ = _pin(before_lineage), _pin(after_lineage)
    if op != np_ and before is not None:
        out.append(PriceChange("pricing", _PRICING, op, np_))
    return out


def inherited_drivers(own: dict[str, Any], resolved: dict[str, Any]) -> list[str]:
    """Drivers whose definition comes from an extends file: the version names them
    only to adjust them (or not at all), without a `type` of its own."""
    mine = {str(d.get("name")): d for d in own.get("cost_drivers") or [] if isinstance(d, dict)}
    return [
        str(d["name"])
        for d in resolved.get("cost_drivers") or []
        if "type" not in mine.get(str(d.get("name")), {})
    ]
