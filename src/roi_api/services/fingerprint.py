"""What the demo data was built from, so a stale seed can be found and rebuilt.

A Postgres volume outlives the image: without this, a new config version or a
retrained model ships while the database keeps scoring from the old one. The
fingerprint hashes every input that changes the seeded results (the config files,
the trained model, the committed judge answers, the volume, the end date and the
seed code itself) and is stored in the `meta` table when a seed finishes.
`roi seed --if-stale` compares it with the files on disk and rebuilds on any change.
"""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy import delete
from sqlalchemy.orm import Session

from roi_api.db.tables import Base, MetaRow

SEED_CODE_VERSION = 2
"""Bump when the seed or the generator changes what it writes, so deployed databases rebuild."""

KEY = "seed_fingerprint"
COMPARED = ("configs", "model", "judge_cache", "seed_scale", "demo_end_date", "days", "seed_code")
"""The inputs a seed depends on. Anything else stored with them (the model's version
name, when it ran) is for display and never triggers a rebuild."""


def _file_hash(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else None


def _tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.yaml")):
        h.update(path.relative_to(root).as_posix().encode())
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


def current(
    config_dir: Path, models_dir: Path, scale: float, end_date: date, days: int = 90
) -> dict[str, Any]:
    """The fingerprint the files on disk would give a fresh seed."""
    return {
        "configs": _tree_hash(config_dir),
        "model": _file_hash(models_dir / "wrong_model.joblib"),
        "judge_cache": _file_hash(models_dir / "judge_cache.jsonl"),
        "seed_scale": scale,
        "demo_end_date": end_date.isoformat(),
        "days": days,
        "seed_code": SEED_CODE_VERSION,
    }


def stored(session: Session) -> dict[str, Any] | None:
    row = session.get(MetaRow, KEY)
    return dict(row.value) if row is not None else None


def save(session: Session, fingerprint: dict[str, Any]) -> None:
    row = session.get(MetaRow, KEY)
    if row is None:
        session.add(MetaRow(key=KEY, value=fingerprint))
    else:
        row.value = fingerprint
    session.commit()


def is_stale(found: dict[str, Any] | None, wanted: dict[str, Any]) -> bool:
    if found is None:
        return True
    return any(found.get(k) != wanted.get(k) for k in COMPARED)


KEPT = frozenset({"judge_verdicts"})
"""Kept through a reseed: verdicts the API bought at run time cost free-tier requests,
and stay valid for any data (they are keyed by policy, request and reply)."""


def wipe(session: Session) -> None:
    """Delete every row of demo data, configs included, children first. The schema, the
    migration history and the bought judge verdicts stay."""
    for t in reversed(Base.metadata.sorted_tables):
        if t.name not in KEPT:
            session.execute(delete(t))
    session.commit()
