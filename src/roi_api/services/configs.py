"""The config store: the database is the source of truth, with version history.

Config rows are append-only. A version is a draft until published; publishing
only flips its status, and rollback publishes an earlier text as a new version.
Industries are whatever rows exist: nothing here knows a name in advance.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from roi_api.db.tables import ConfigRow
from roi_engine.config import (
    ConfigDocument,
    ConfigError,
    load_dir,
    parse_document,
    resolve_document,
    rollback_text,
    select_version,
    validate_all,
)
from roi_engine.config.loader import is_library
from roi_engine.config.resolve import ResolvedConfig, parse_pin

NAME = re.compile(r"^[a-z][a-z0-9_]{1,62}$")
DRAFT, PUBLISHED = "draft", "published"


class NotFoundError(LookupError):
    pass


class ConflictError(ValueError):
    pass


class DbSource:
    """A ConfigSource over every config row, loaded once (they are few and small)."""

    def __init__(self, session: Session, *, include_drafts: bool = False) -> None:
        self.rows: dict[tuple[str, int], ConfigRow] = {
            (r.name, r.version): r for r in session.scalars(select(ConfigRow))
        }
        self.include_drafts = include_drafts

    def _visible(self, row: ConfigRow) -> bool:
        return self.include_drafts or row.status == PUBLISHED

    def get(self, name: str, version: int) -> ConfigDocument:
        row = self.rows.get((name, version))
        if row is None:
            raise ConfigError(name, [f"version v{version} of {name!r} does not exist"])
        return parse_document(name, row.yaml, version=version, path=f"{name}@v{version}")

    def versions(self, name: str) -> list[int]:
        return sorted(v for (n, v), row in self.rows.items() if n == name and self._visible(row))

    def names(self) -> list[str]:
        return sorted({n for (n, _), row in self.rows.items() if self._visible(row)})

    def industries(self) -> list[str]:
        return [n for n in self.names() if not is_library(n)]

    def row(self, name: str, version: int) -> ConfigRow:
        row = self.rows.get((name, version))
        if row is None:
            raise NotFoundError(f"{name} v{version} does not exist")
        return row

    def all_versions(self, name: str) -> list[ConfigRow]:
        return sorted((r for (n, _), r in self.rows.items() if n == name), key=lambda r: r.version)

    # ------------------------------------------------------------ resolution

    def _key(self, name: str, version: int, seen: tuple[str, ...] = ()) -> str:
        """A cache key covering this text and every parent's text."""
        row = self.rows.get((name, version))
        if row is None or f"{name}@v{version}" in seen:
            return f"{name}@v{version}:missing"
        parts = [hashlib.sha256(row.yaml.encode()).hexdigest()]
        doc = parse_document(name, row.yaml)
        for ref in doc.data.get("extends") or []:
            try:
                pname, pver = parse_pin(str(ref))
            except ValueError:
                continue
            parts.append(self._key(pname, pver, (*seen, f"{name}@v{version}")))
        return hashlib.sha256("|".join(parts).encode()).hexdigest()

    def resolve(self, name: str, version: int) -> ResolvedConfig:
        key = (name, version, self._key(name, version))
        cached = _RESOLVED.get(key)
        if cached is None:
            cached = resolve_document(self.get(name, version), self)
            if len(_RESOLVED) > 512:
                _RESOLVED.clear()
            _RESOLVED[key] = cached
        return cached

    def published(self, name: str) -> list[ResolvedConfig]:
        return [
            self.resolve(name, r.version) for r in self.all_versions(name) if r.status == PUBLISHED
        ]

    def all_published(self) -> dict[str, list[ResolvedConfig]]:
        return {name: self.published(name) for name in self.industries()}


_RESOLVED: dict[tuple[str, int, str], ResolvedConfig] = {}


def live_version(
    versions: Sequence[ResolvedConfig], at: datetime | None = None
) -> ResolvedConfig | None:
    """The version in effect now (or the earliest, if none is effective yet)."""
    if not versions:
        return None
    chosen = select_version(versions, at or datetime.now(UTC))
    return chosen or min(versions, key=lambda v: (v.config.effective_from, v.version))


def _row(doc: ConfigDocument, rc: ResolvedConfig | None, **meta: object) -> ConfigRow:
    eff = doc.data.get("effective_from")
    return ConfigRow(
        name=doc.name,
        version=doc.version,
        yaml=doc.text,
        resolved=json.loads(json.dumps(rc.resolved, default=str)) if rc else None,
        resolved_hash=rc.hash if rc else None,
        effective_from=rc.config.effective_from if rc else (eff if isinstance(eff, date) else None),
        **meta,
    )


def seed_from_dir(session: Session, root: Path) -> list[str]:
    """Insert every config file version not yet in the store, as published.

    Validates the whole folder first: a bad file stops the seed with every problem listed.
    A published version never changes: a file whose version is already stored with
    different text fails the seed loudly. Any edit must be a new version."""
    files = load_dir(root)
    _, errors = validate_all(files)
    if errors:
        raise ConfigError(str(root), [p for e in errors for p in [e.where, *e.problems]])
    stored = {
        (n, v): text
        for n, v, text in session.execute(select(ConfigRow.name, ConfigRow.version, ConfigRow.yaml))
    }
    changed = [
        f"{name}@v{version}: {files.get(name, version).path} differs from the stored version; "
        "publish the change as a new version instead"
        for name in files.names()
        for version in files.versions(name)
        if (name, version) in stored and stored[(name, version)] != files.get(name, version).text
    ]
    if changed:
        raise ConfigError(str(root), ["published versions never change", *changed])
    existing = set(stored)
    added = []
    for name in files.names():  # libraries sort first ("_"), so parents exist before children
        for version in files.versions(name):
            if (name, version) in existing:
                continue
            doc = files.get(name, version)
            rc = None if doc.is_library else resolve_document(doc, files)
            session.add(
                _row(
                    doc, rc, status=PUBLISHED, author="seed", change_note=f"loaded from {doc.path}"
                )
            )
            added.append(f"{name}@v{version}")
    session.commit()
    return added


def create_draft(
    session: Session, name: str, text: str, *, author: str | None, change_note: str | None
) -> ConfigRow:
    """Validate YAML against the store and save it as a draft version.

    A new name creates a new industry. The version in the file must be higher
    than every existing version of that name."""
    if not NAME.match(name):
        raise ConfigError(
            name, ["an industry name is lower case letters, digits and _, starting with a letter"]
        )
    doc = parse_document(name, text)
    source = DbSource(session, include_drafts=True)
    existing = [r.version for r in source.all_versions(name)]
    if existing and doc.version <= max(existing):
        raise ConfigError(
            name, [f"version must be above v{max(existing)}; the file says v{doc.version}"]
        )
    source_published = DbSource(session)
    rc = resolve_document(doc, source_published)  # parents must be published
    row = _row(doc, rc, status=DRAFT, author=author, change_note=change_note)
    session.add(row)
    session.commit()
    return row


def publish(
    session: Session, name: str, version: int, *, author: str | None, change_note: str | None
) -> ConfigRow:
    row = session.scalar(
        select(ConfigRow).where(ConfigRow.name == name, ConfigRow.version == version)
    )
    if row is None:
        raise NotFoundError(f"{name} v{version} does not exist")
    if row.status != DRAFT:
        raise ConflictError(f"{name} v{version} is already {row.status}")
    row.status = PUBLISHED
    if author:
        row.author = author
    if change_note:
        row.change_note = change_note
    session.commit()
    return row


def rollback(
    session: Session, name: str, to: int, *, author: str | None, change_note: str | None
) -> ConfigRow:
    """Publish version `to` again as a new version. History is never edited."""
    source = DbSource(session, include_drafts=True)
    published = source.published(name)
    if not published:
        raise NotFoundError(f"{name} has no published version")
    drafts = [r.version for r in source.all_versions(name) if r.status == DRAFT]
    try:
        new_version, text = rollback_text(published, to)
    except ValueError as exc:
        raise ConflictError(str(exc)) from None
    new_version = max([new_version, *(v + 1 for v in drafts)])
    text = re.sub(r"^version:.*$", f"version: {new_version}", text, count=1, flags=re.MULTILINE)
    doc = parse_document(name, text)
    rc = resolve_document(doc, DbSource(session))
    row = _row(
        doc,
        rc,
        status=PUBLISHED,
        author=author,
        change_note=change_note or f"rolled back to v{to}",
        rolled_back_from=to,
    )
    session.add(row)
    session.commit()
    return row
