"""The money strip: the period's transactions in bands of net return, so the page can
show where money was made (above the line) and lost (below it).

`bands()` is pure: it takes each closed transaction's net return, outcome and cost to
serve. The band width is the smallest nice step (1, 2, 2.5 or 5 x 10^k) that keeps the
range from min(0, p0.5) to max(0, p99.5) within `max_bands`; band edges are multiples of
the width, so 0 is always an edge. Values beyond the range fold into the end bands,
flagged open. p1 and p99 come back too: the ledger's row bars share that scale.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, NamedTuple

STEPS = (1.0, 2.0, 2.5, 5.0)


class Item(NamedTuple):
    net: float
    outcome: str
    cost: float


def percentile(sorted_values: Sequence[float], p: float) -> float:
    """Linear interpolation between closest ranks (p in 0..100)."""
    if not sorted_values:
        return 0.0
    k = (len(sorted_values) - 1) * p / 100
    lo = math.floor(k)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


def nice_width(span: float, max_bands: int) -> float:
    """The smallest 1, 2, 2.5 or 5 x 10^k with span / width <= max_bands."""
    if span <= 0:
        return 1.0
    k = math.floor(math.log10(span / max_bands)) - 1
    while True:
        for step in STEPS:
            w = step * 10**k
            if span / w <= max_bands + 1e-9:
                return float(w)
        k += 1


def bands(items: Sequence[Item], max_bands: int = 44) -> dict[str, Any]:
    if not items:
        return {
            "bands": [],
            "width": None,
            "made": _side([]),
            "lost": _side([]),
            "leak": None,
            "net": 0.0,
            "cost": 0.0,
            "roi": None,
            "p1": None,
            "p99": None,
        }
    nets = sorted(i.net for i in items)
    lo = min(0.0, percentile(nets, 0.5))
    hi = max(0.0, percentile(nets, 99.5))
    w = nice_width(hi - lo, max_bands)
    first = math.floor(lo / w + 1e-9)
    last = math.ceil(hi / w - 1e-9)
    if last <= first:
        last = first + 1
    n = last - first
    rows: list[dict[str, Any]] = [
        {
            "lo": round((first + k) * w, 6),
            "hi": round((first + k + 1) * w, 6),
            "count": 0,
            "net": 0.0,
            "by_outcome": defaultdict(lambda: {"count": 0, "net": 0.0}),
            "open_low": False,
            "open_high": False,
        }
        for k in range(n)
    ]
    for i in items:
        k = math.floor(i.net / w + 1e-9) - first
        if k < 0:
            k = 0
            rows[0]["open_low"] = True
        elif k >= n:
            k = n - 1
            rows[-1]["open_high"] = True
        b = rows[k]
        b["count"] += 1
        b["net"] += i.net
        o = b["by_outcome"][i.outcome]
        o["count"] += 1
        o["net"] += i.net
    for b in rows:
        b["net"] = round(b["net"], 6)
        b["by_outcome"] = {
            k: {"count": v["count"], "net": round(v["net"], 6)} for k, v in b["by_outcome"].items()
        }
    made = [i for i in items if i.net >= 0]
    lost = [i for i in items if i.net < 0]
    by_outcome: dict[str, float] = defaultdict(float)
    for i in lost:
        by_outcome[i.outcome] += i.net
    leak = None
    if by_outcome:
        worst = min(by_outcome, key=lambda o: by_outcome[o])
        lost_net = sum(i.net for i in lost)
        leak = {
            "outcome": worst,
            "net": round(by_outcome[worst], 6),
            "share": by_outcome[worst] / lost_net if lost_net else None,
        }
    net = sum(i.net for i in items)
    cost = sum(i.cost for i in items)
    return {
        "bands": rows,
        "width": w,
        "made": _side(made),
        "lost": _side(lost),
        "leak": leak,
        "net": round(net, 6),
        "cost": round(cost, 6),
        "roi": net / cost if cost else None,
        "p1": percentile(nets, 1),
        "p99": percentile(nets, 99),
    }


def _side(items: Sequence[Item]) -> dict[str, Any]:
    return {
        "count": len(items),
        "net": round(sum(i.net for i in items), 6),
        "successes": sum(1 for i in items if i.outcome == "success"),
    }
