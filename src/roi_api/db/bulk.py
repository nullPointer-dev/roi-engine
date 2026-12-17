"""Bulk writes. Postgres gets COPY (an order of magnitude faster than multi-row
INSERT for seeding and large batches); other databases get batched inserts.

Python-side column defaults (timestamps) are filled in here, because COPY bypasses
SQLAlchemy. Ids for rows that others reference (results) are drawn from the
table's sequence first, so the children can be written without RETURNING.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import JSON, Table, insert, text
from sqlalchemy.orm import Session


def is_postgres(session: Session) -> bool:
    return session.get_bind().dialect.name == "postgresql"


def _with_defaults(table: Table, rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    missing = {
        c.name: getattr(c.default, "arg", None)
        for c in table.columns
        if c.default is not None and c.name not in rows[0] and not c.primary_key
    }
    if not missing:
        return list(rows)
    values = {
        name: (arg(None) if callable(arg) else arg)  # SQLAlchemy wraps callables to take a context
        for name, arg in missing.items()
    }
    return [{**values, **r} for r in rows]


def bulk_insert(session: Session, table: Table, rows: Sequence[dict[str, Any]]) -> None:
    """Insert rows that all have the same keys."""
    if not rows:
        return
    if not is_postgres(session):
        session.execute(insert(table), list(rows))
        return
    from psycopg.types.json import Jsonb

    full = _with_defaults(table, rows)
    columns = list(full[0])
    json_columns = {
        c
        for c in columns
        if isinstance(table.c[c].type, JSON) or "JSON" in type(table.c[c].type).__name__
    }
    raw = session.connection().connection.driver_connection
    assert raw is not None
    with (
        raw.cursor() as cur,
        cur.copy(f"COPY {table.name} ({', '.join(columns)}) FROM STDIN") as copy,
    ):
        for row in full:
            copy.write_row(
                [
                    Jsonb(row[c]) if c in json_columns and row[c] is not None else row[c]
                    for c in columns
                ]
            )


def next_ids(session: Session, table: Table, n: int) -> list[int]:
    """Reserve n ids from a Postgres serial column's sequence."""
    rows = session.execute(
        text("SELECT nextval(pg_get_serial_sequence(:t, 'id')) FROM generate_series(1, :n)"),
        {"t": table.name, "n": n},
    )
    return [int(r[0]) for r in rows]
