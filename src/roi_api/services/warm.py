"""Warm the first page loads: after start-up, ask the API for what Overview and Compare
show, so the first take of a demo (just after `make demo-reset`) does not wait.

A cold Overview is slow because like-for-like comparison re-prices the previous month
at the current month's prices: the stored re-pricing is read and unpickled on first use,
or scored again when the window's results changed (applying known judge verdicts at
start-up re-scores some, which is why this runs after that). Once read, it stays in
memory. The warm-up makes the same requests the pages make, through the API itself, for
each industry's default period (the latest month with its bills, else the latest month
with data, as the top bar picks it) and the month before.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

log = logging.getLogger("roi_api.warm")

Fetch = Callable[[str], Any]
"""GET a path of the API (with its query string); the JSON answer."""


@dataclass(slots=True)
class WarmStatus:
    state: str = "off"
    """off (WARM_START=0), pending, warming, done or failed."""
    requests: int = 0
    seconds: float = 0.0
    slowest: str | None = None
    slowest_s: float = 0.0
    timings: list[tuple[str, float]] = field(default_factory=list)

    def out(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "requests": self.requests,
            "seconds": round(self.seconds, 1),
            "slowest": self.slowest,
            "slowest_s": round(self.slowest_s, 2),
        }


status = WarmStatus()


def _month_range(month: str, first_day: str | None, last_day: str | None) -> tuple[str, str]:
    """The API's dates for a month, clipped to the data, as the top bar sends them."""
    start = date.fromisoformat(f"{month}-01")
    end = (start.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
    a, b = start.isoformat(), end.isoformat()
    if first_day and a < first_day <= b:
        a = first_day
    if last_day and a <= last_day < b:
        b = last_day
    return a, b


def default_periods(dims: dict[str, Any], recon: dict[str, Any]) -> list[str]:
    """The top bar's default month (the latest with its bills, else the latest with data)
    and the month before it, oldest first."""
    months: list[str] = list(dims.get("months") or [])
    if not months:
        return []
    billed = [
        p["period"]
        for p in recon.get("periods") or []
        if (p.get("actual") or 0) > 0 and p.get("period") in months
    ]
    chosen = billed[-1] if billed else months[-1]
    i = months.index(chosen)
    return months[max(0, i - 1) : i + 1]


def page_requests(industry: str, start: str, end: str) -> list[str]:
    """What Overview and Compare ask for one industry and period."""
    base = {"industry": industry, "from": start, "to": end}

    def q(path: str, **extra: str) -> str:
        return f"{path}?{urllib.parse.urlencode({**base, **extra})}"

    return [
        # Overview
        q("/roi/summary"),
        q("/roi/timeseries", period="day"),
        q("/roi/outcomes"),
        q("/insights"),
        q("/data-quality"),
        q("/roi/drivers"),
        # Compare: the default pivot, outcome economics and handling modes
        q("/roi/summary", group_by="journey,channel", period="day"),
        q("/roi/handling-modes"),
    ]


def warm(fetch: Fetch, clock: Callable[[], float] = time.monotonic) -> WarmStatus:
    """Make the pages' requests for every published industry; record the timings."""
    status.state = "warming"
    status.timings = []
    began = clock()
    try:
        industries = [c["industry"] for c in fetch("/configs") if c.get("published")]
        for industry in industries:
            enc = urllib.parse.quote(industry)
            dims = fetch(f"/dimensions?industry={enc}")
            recon = fetch(f"/reconciliation?industry={enc}")
            for month in default_periods(dims, recon):
                start, end = _month_range(month, dims.get("first_day"), dims.get("last_day"))
                for path in page_requests(industry, start, end):
                    t0 = clock()
                    fetch(path)
                    status.timings.append((path, clock() - t0))
    except Exception:  # the API serves either way; a page just loads cold
        status.state = "failed"
        log.exception("warming the page caches failed")
        return status
    status.seconds = clock() - began
    status.requests = len(status.timings)
    if status.timings:
        status.slowest, status.slowest_s = max(status.timings, key=lambda t: t[1])
    status.state = "done"
    log.info(
        "warmed %d page requests in %.1f s; the slowest took %.1f s (%s)",
        status.requests,
        status.seconds,
        status.slowest_s,
        status.slowest,
    )
    return status


def http_fetch(base_url: str, timeout: float = 300.0) -> Fetch:
    """GET from the API itself (a local URL)."""

    def fetch(path: str) -> Any:
        url = base_url.rstrip("/") + path
        if not url.startswith(("http://", "https://")):
            raise ValueError("WARM_URL must be an http(s) URL")
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (scheme checked)
            return json.loads(resp.read())

    return fetch


def wait_until_up(fetch: Fetch, *, tries: int = 120, every: float = 1.0) -> bool:
    for _ in range(tries):
        try:
            fetch("/health")
            return True
        except OSError:
            time.sleep(every)
    return False
