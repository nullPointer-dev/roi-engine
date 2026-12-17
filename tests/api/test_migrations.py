"""The first migration builds exactly the tables the code declares."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import inspect

from roi_api.db.session import make_engine
from roi_api.db.tables import Base
from tests.conftest import ROOT


def _config(url: str) -> Config:
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.attributes["url"] = url
    cfg.attributes["configure_logger"] = False
    return cfg


def test_migrations_match_the_tables_and_downgrade(tmp_path: Path):
    url = f"sqlite:///{tmp_path / 'm.db'}"
    command.upgrade(_config(url), "head")
    engine = make_engine(url)
    with engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert diff == []
    assert {"results", "cost_lines", "events", "configs"} <= set(inspect(engine).get_table_names())
    command.downgrade(_config(url), "base")
    assert set(inspect(engine).get_table_names()) == {"alembic_version"}
