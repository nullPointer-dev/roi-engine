"""Parsing uploaded event files: JSON lines, or CSV with one column per field.

In CSV, the event fields (event_id, transaction_id, tenant, industry, modality,
transaction_type, journey, channel, team, timestamp) are columns; every other
column becomes a signal. Cell values are typed: true/false, numbers, JSON lists or
objects, otherwise text. Empty cells are left out. A `signals` column holding a
JSON object is merged in as well.
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from pydantic import ValidationError

from roi_api.services.scoring import Rejected
from roi_engine.models import Event

EVENT_FIELDS = set(Event.model_fields) - {"signals"}


def _cell(value: str) -> Any:
    v = value.strip()
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    if v[:1] in "[{":
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return v
    return v


def _event(raw: dict[str, Any], line: int, rejected: list[Rejected]) -> Event | None:
    try:
        return Event.model_validate(raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"]) or "event"
        rejected.append(Rejected(raw.get("event_id"), f"{where}: {first['msg']}", line))
        return None


def parse_jsonl(text: str) -> tuple[list[Event], list[Rejected]]:
    events: list[Event] = []
    rejected: list[Rejected] = []
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            rejected.append(Rejected(None, f"not valid JSON: {exc.msg}", n))
            continue
        if not isinstance(raw, dict):
            rejected.append(Rejected(None, "each line must be a JSON object", n))
            continue
        if (event := _event(raw, n, rejected)) is not None:
            events.append(event)
    return events, rejected


def parse_csv(text: str) -> tuple[list[Event], list[Rejected]]:
    events: list[Event] = []
    rejected: list[Rejected] = []
    for n, row in enumerate(csv.DictReader(io.StringIO(text)), start=2):
        raw: dict[str, Any] = {}
        signals: dict[str, Any] = {}
        for key, value in row.items():
            if key is None or value is None or value.strip() == "":
                continue
            if key in EVENT_FIELDS:
                raw[key] = value.strip()
            elif key == "signals":
                parsed = _cell(value)
                if isinstance(parsed, dict):
                    signals.update(parsed)
            else:
                signals[key] = _cell(value)
        raw["signals"] = signals
        if (event := _event(raw, n, rejected)) is not None:
            events.append(event)
    return events, rejected
