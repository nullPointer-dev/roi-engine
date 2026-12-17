"""Which config version prices a transaction, and what a rollback publishes.

Selection: the highest published version whose `effective_from` (midnight in the
config's own timezone) is at or before the transaction time, unless a version is
pinned. A higher version number wins a tie on date, so a rollback published with
the same date replaces the version it rolls back.

Rollback never edits history: it publishes the earlier version's text again as a
new version number.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, date, datetime, time
from zoneinfo import ZoneInfo

from roi_engine.config.resolve import ResolvedConfig
from roi_engine.models import as_utc


def effective_at(cfg: ResolvedConfig) -> datetime:
    """The UTC instant a version takes effect."""
    local = datetime.combine(
        cfg.config.effective_from, time.min, tzinfo=ZoneInfo(cfg.config.timezone)
    )
    return local.astimezone(UTC)


def select_version(
    versions: Sequence[ResolvedConfig], at: datetime, *, pinned: int | None = None
) -> ResolvedConfig | None:
    """Pick the version that applies at `at`. None if no version is in effect yet."""
    if pinned is not None:
        return next((v for v in versions if v.version == pinned), None)
    at = as_utc(at)
    live = [v for v in versions if effective_at(v) <= at]
    if not live:
        return None
    return max(live, key=lambda v: (v.config.effective_from, v.version))


_VERSION_LINE = re.compile(r"^version:.*$", re.MULTILINE)
_EFFECTIVE_LINE = re.compile(r"^effective_from:.*$", re.MULTILINE)


def rollback_text(
    versions: Sequence[ResolvedConfig], to: int, *, effective_from: date | None = None
) -> tuple[int, str]:
    """The (new version number, YAML text) that rolling back to `to` publishes.

    By default the new version takes the effective date of the version currently
    live, so it replaces that version wholesale (on re-score, too). The text keeps
    its comments: only the `version` and `effective_from` lines are rewritten.
    """
    if not versions:
        raise ValueError("there is nothing to roll back")
    target = next((v for v in versions if v.version == to), None)
    if target is None:
        raise ValueError(f"version v{to} does not exist")
    latest = max(versions, key=lambda v: v.version)
    if target.version == latest.version:
        raise ValueError(f"v{to} is already the latest version")
    new_version = latest.version + 1
    when = effective_from or latest.config.effective_from
    text = target.text
    text = _VERSION_LINE.sub(f"version: {new_version}", text, count=1)
    if _EFFECTIVE_LINE.search(text):
        text = _EFFECTIVE_LINE.sub(f"effective_from: {when.isoformat()}", text, count=1)
    else:
        text = f"effective_from: {when.isoformat()}\n{text}"
    return new_version, text
