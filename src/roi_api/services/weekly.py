"""The weekly summary: one paragraph per industry for its latest complete week, written
only from figures the API computes.

`scripts/summarise_week.py` gathers each industry's figures from the running API (the
week's summary against the week before, the top fix from insights, any anomaly days),
formats them as the dashboard does, and asks a free model for one paragraph using those
figures and no others. Every number in the model's paragraph must be one of the given
figures after formatting; otherwise the deterministic paragraph, built from the same
figures by a template, is kept instead, with the reason. Both are cached in
`models/weekly_summary.json` (committed), keyed by the industry, the week and its
figures, so a rerun asks only about what changed. The API serves the latest entry per
industry to Overview (`GET /insights/weekly`), with the model's name.

Only the script calls the network, through the client it passes in (the key never
reaches this module). Tests use a fake client and a fake API.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from roi_api.services.llm import (
    Allowance,
    LLMError,
    Transport,
    allowance,
    content_json,
    structured_chat_body,
)

PROMPT_VERSION = "weekly-1"
CACHE_NAME = "weekly_summary.json"
SYMBOLS = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£"}
MINUS = "\u2212"

SYSTEM = (
    "You write one short paragraph for an operations dashboard: what happened in one "
    "industry's week, for a manager. Use only the figures you are given, written exactly "
    "as given (same rounding, symbols and separators); never compute, round or invent a "
    "number, a date or a percentage. 'ROI' is always a percentage; 'net return' is "
    "always a currency amount. Plain sentences, at most 90 words, no lists, no headings, "
    "no dashes."
)
SCHEMA = {
    "type": "object",
    "properties": {"paragraph": {"type": "string"}},
    "required": ["paragraph"],
    "additionalProperties": False,
}

Fetch = Callable[[str], Any]

CHECK_FAILED = (
    "the model wrote a number it was not given (or a change in the wrong direction), so "
    "the figures' own paragraph is shown"
)


# ---------------------------------------------------------------------- formatting


def _group(n: int, locale: str) -> str:
    s = str(abs(n))
    if locale.endswith("-IN") and len(s) > 3:  # lakh grouping: 12,34,567
        head, tail = s[:-3], s[-3:]
        parts: list[str] = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        return ",".join([*parts, tail])
    return f"{abs(n):,}"


def money(value: float, currency: str, locale: str) -> str:
    """Whole units, grouped as the locale does: ₹1,62,345 or $4,512; a minus sign (U+2212)
    for a loss, as the dashboard writes it."""
    sym = SYMBOLS.get(currency, f"{currency} ")
    n = round(value)
    return f"{MINUS if n < 0 else ''}{sym}{_group(n, locale)}"


def count(value: float, locale: str) -> str:
    return _group(round(value), locale)


def pct(ratio: float) -> str:
    """One decimal: 92.4%; a minus sign (U+2212) for a negative ratio."""
    v = round(ratio * 100, 1)
    return f"{MINUS if v < 0 else ''}{abs(v):.1f}%"


def week_label(start: date, end: date) -> str:
    if start.month == end.month:
        return f"{start.day} to {end.day} {end.strftime('%B')}"
    return f"{start.day} {start.strftime('%B')} to {end.day} {end.strftime('%B')}"


def latest_week(last_day: date) -> tuple[date, date]:
    """The latest complete week, Monday to Sunday, ending on or before `last_day`."""
    end = last_day - timedelta(days=(last_day.weekday() + 1) % 7)
    return end - timedelta(days=6), end


# ---------------------------------------------------------------------- figures


@dataclass(slots=True)
class Facts:
    industry: str
    label: str
    week_from: str
    week_to: str
    figures: dict[str, str]
    """Named figures, formatted as the paragraph must write them."""
    words: dict[str, str] = field(default_factory=dict)
    """Named phrases with no numbers of their own (a direction, a fix's title)."""

    def key(self) -> str:
        raw = json.dumps(
            [self.industry, self.week_from, self.week_to, self.figures, self.words, PROMPT_VERSION],
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode()).hexdigest()[:16]


def gather(fetch: Fetch, industry: str, label: str, currency: str, locale: str) -> Facts | None:
    """The week's figures for one industry, from the API; None without a complete week."""
    q = urllib.parse.quote
    dims = fetch(f"/dimensions?industry={q(industry)}")
    if not dims.get("last_day"):
        return None
    start, end = latest_week(date.fromisoformat(dims["last_day"]))
    if dims.get("first_day") and date.fromisoformat(dims["first_day"]) > start:
        return None
    window = f"industry={q(industry)}&from={start.isoformat()}&to={end.isoformat()}"
    s = fetch(f"/roi/summary?{window}")
    t, prev = s["total"], s.get("previous")
    figures = {
        "week": week_label(start, end),
        "transactions": count(t["count"], locale),
        "net_return": money(t["net"], currency, locale),
        "cost_to_serve": money(t["cost"], currency, locale),
        "penalties": money(-t["penalties"], currency, locale),
    }
    words: dict[str, str] = {}
    if t.get("roi") is not None:
        figures["roi"] = pct(t["roi"])
    if prev and prev.get("net"):
        change = (t["net"] - prev["net"]) / abs(prev["net"])
        figures["net_change"] = pct(abs(change))
        words["net_direction"] = "up" if change >= 0 else "down"
    insights = fetch(f"/insights?{window}")
    fixes = [f for f in insights.get("scenarios") or [] if (f.get("saving") or 0) > 0]
    if fixes:
        top = max(fixes, key=lambda f: f["saving"])
        figures["fix_saving"] = money(top["saving"], currency, locale)
        words["fix"] = str(top["title"])
    days = [
        a
        for a in insights.get("anomalies") or []
        if start.isoformat() <= str(a.get("day")) <= end.isoformat()
    ]
    if days:
        worst = min(days, key=lambda a: a.get("z") or 0)
        d = date.fromisoformat(worst["day"])
        figures["anomaly_day"] = f"{d.day} {d.strftime('%B')}"
        words["anomaly_metric"] = {"net": "net return", "cost": "cost per transaction"}.get(
            worst.get("metric", ""), str(worst.get("metric", "")).replace("_", " ")
        )
        if worst.get("cause") and worst.get("cause_share") is not None:
            words["anomaly_cause"] = str(worst["cause"]).replace("_", " ")
            figures["anomaly_cause_share"] = pct(worst["cause_share"])
    return Facts(industry, label, start.isoformat(), end.isoformat(), figures, words)


def deterministic(f: Facts) -> str:
    """The paragraph from a template: used when the model is not asked, fails, or writes a
    number it was not given."""
    g, w = f.figures, f.words
    roi = f" at {g['roi']} ROI" if "roi" in g else ""
    out = [
        f"In the week of {g['week']}, {f.label} scored {g['transactions']} transactions for "
        f"a net return of {g['net_return']}{roi} on {g['cost_to_serve']} of cost to serve"
    ]
    if "net_change" in g:
        out[0] += f", {w['net_direction']} {g['net_change']} on the week before"
    out[0] += "."
    out.append(f"Penalties came to {g['penalties']}.")
    if "fix" in w:
        out.append(
            f"The biggest fix: {w['fix'][0].lower()}{w['fix'][1:]}, worth about "
            f"{g['fix_saving']} on the week's transactions."
        )
    if "anomaly_day" in g:
        cause = (
            f", with {w['anomaly_cause']} at {g['anomaly_cause_share']} of transactions"
            if "anomaly_cause" in w
            else ""
        )
        out.append(f"On {g['anomaly_day']}, {w['anomaly_metric']} broke its pattern{cause}.")
    return " ".join(out)


_TOKEN = re.compile(
    r"(?P<sign>[\u2212\-+])?(?P<sym>[₹$€£])?(?P<num>\d[\d,]*(?:\.\d+)?)(?P<unit>%|L\b|K\b)?"
)
UP = frozenset(
    {
        "up",
        "rose",
        "rise",
        "rises",
        "risen",
        "rising",
        "higher",
        "increase",
        "increased",
        "increasing",
        "gain",
        "gains",
        "gained",
        "grew",
        "growth",
        "climbed",
    }
)
DOWN = frozenset(
    {
        "down",
        "fell",
        "fallen",
        "falling",
        "lower",
        "decrease",
        "decreased",
        "decreasing",
        "drop",
        "drops",
        "dropped",
        "decline",
        "declines",
        "declined",
        "slipped",
    }
)


def _tokens(text: str) -> list[tuple[str, str, str, str]]:
    """Each number with what it says: its sign (a minus is a loss), its currency symbol,
    its digits and its unit (%, L or K). A loss and the same amount as a gain are
    different figures, and so are "6.1" and "6.1%"."""
    out = []
    for m in _TOKEN.finditer(text):
        sign = m.group("sign") or ""
        sign = "-" if sign in ("\u2212", "-") else sign
        num = m.group("num").replace(",", "").rstrip(".")
        out.append((sign, m.group("sym") or "", num, m.group("unit") or ""))
    return out


def _show(t: tuple[str, str, str, str]) -> str:
    sign, sym, num, unit = t
    return f"{MINUS if sign == '-' else sign}{sym}{num}{unit}"


def unknown_numbers(text: str, f: Facts) -> list[str]:
    """Numbers in the paragraph that are not among the given figures as written: the
    same sign, currency symbol, digits and unit."""
    allowed: set[tuple[str, str, str, str]] = set()
    for v in [*f.figures.values(), *f.words.values(), f.label]:
        allowed |= set(_tokens(v))
    return sorted({_show(t) for t in _tokens(text) if t not in allowed})


def wrong_direction(text: str, f: Facts) -> bool:
    """When the net change is written, its sentence must say the given direction (up,
    rose, higher, increase; or down, fell, lower, decrease) and not the other."""
    change = f.figures.get("net_change")
    direction = f.words.get("net_direction")
    if not change or not direction:
        return False
    want, other = (UP, DOWN) if direction == "up" else (DOWN, UP)
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if change not in sentence:
            continue
        words = set(re.findall(r"[a-z]+", sentence.lower()))
        if not words & want or words & other:
            return True
    return False


# ---------------------------------------------------------------------- the cache


@dataclass(slots=True)
class Entry:
    industry: str
    week_from: str
    week_to: str
    text: str
    written_by: str
    """model (checked against the figures) or figures (the template)."""
    model: str | None
    note: str | None
    at: str
    prompt_version: str = PROMPT_VERSION


def read(path: Path) -> dict[str, Entry]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    return {k: Entry(**v) for k, v in raw.get("entries", {}).items()}


def write(path: Path, entries: Mapping[str, Entry]) -> None:
    body = {"entries": {k: asdict(v) for k, v in sorted(entries.items())}}
    path.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n")


def latest(path: Path, industry: str) -> Entry | None:
    """The industry's latest week in the cache."""
    mine = [e for e in read(path).values() if e.industry == industry]
    return max(mine, key=lambda e: (e.week_to, e.at)) if mine else None


# ---------------------------------------------------------------------- asking


@dataclass(slots=True)
class Run:
    entries: dict[str, Entry]
    asked: int = 0
    stopped: str | None = None
    lines: list[str] = field(default_factory=list)


def _ask(client: Transport, models: Sequence[str], f: Facts) -> tuple[str | None, str | None, str]:
    """(the paragraph, the model, a note): one request."""
    listing = json.dumps(
        {"industry": f.label, **f.figures, **f.words}, ensure_ascii=False, indent=1
    )
    body = structured_chat_body(
        list(models),
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"The week's figures:\n{listing}"},
        ],
        SCHEMA,
        max_tokens=4096,
        reasoning_effort="low",
    )
    try:
        resp = client.post("/chat/completions", body)
    except LLMError as err:
        return None, None, f"the model did not answer (HTTP {err.status})"
    answer, finish = content_json(resp.body)
    text = (answer or {}).get("paragraph") if isinstance(answer, dict) else None
    if not text:
        return None, None, f"the model's answer was malformed (finish {finish})"
    return str(text).strip(), str(resp.body.get("model") or models[0]), ""


def summarise(
    facts: Sequence[Facts],
    client: Transport | None,
    models: Sequence[str],
    cache: Mapping[str, Entry],
    *,
    max_requests: int = 7,
    reserve: int = 3,
    min_interval: float = 20.0,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> Run:
    """One paragraph per industry: cached ones kept, the rest asked (at most
    `max_requests`, 20 s apart, stopping with `reserve` free requests left), checked, and
    replaced by the template when they use a number they were not given."""
    run = Run(dict(cache))
    for f in facts:
        key = f.key()
        kept = run.entries.get(key)
        if kept is not None and (kept.written_by == "model" or kept.note == CHECK_FAILED):
            # written by the model, or written and rejected: asking again would spend a
            # request for the same figures
            run.lines.append(f"{f.industry}: cached ({kept.written_by})")
            continue
        text, model, note = None, None, "no model asked"
        if client is not None and run.stopped is None:
            if run.asked >= max_requests:
                run.stopped = f"{max_requests} requests sent (the cap)"
            else:
                a: Allowance = allowance(client)
                if a.remaining is not None and a.remaining <= reserve:
                    run.stopped = f"only {a.remaining} free requests left today (reserve {reserve})"
            if run.stopped is None:
                if run.asked:
                    sleep(min_interval)
                run.asked += 1
                text, model, note = _ask(client, models, f)
        if text is not None:
            bad = unknown_numbers(text, f)
            backwards = wrong_direction(text, f)
            if bad or backwards:
                note = CHECK_FAILED
                why = (
                    f"numbers not among the figures: {', '.join(bad)}"
                    if bad
                    else "the net change written in the wrong direction"
                )
                run.lines.append(f"{f.industry}: {why}")
                text, model = None, None
        if run.stopped and note == "no model asked":
            note = run.stopped
        written_by = "model" if text is not None else "figures"
        entry = Entry(
            industry=f.industry,
            week_from=f.week_from,
            week_to=f.week_to,
            text=text if text is not None else deterministic(f),
            written_by=written_by,
            model=model,
            note=None if written_by == "model" else note,
            at=now().isoformat(timespec="seconds"),
        )
        run.entries[key] = entry
        run.lines.append(
            f"{f.industry}: {written_by}{f' by {model}' if model else ''}"
            f"{f' ({entry.note})' if entry.note else ''}"
        )
    return run
