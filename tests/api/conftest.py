from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from roi_api.db.session import make_engine, session_factory
from roi_api.db.tables import Base
from roi_api.main import create_app
from roi_api.services.configs import seed_from_dir
from tests.conftest import ROOT


@pytest.fixture
def db(tmp_path: Path) -> Iterator[Session]:
    """A fresh database per test: SQLite, or Postgres when TEST_DATABASE_URL is set."""
    url = os.environ.get("TEST_DATABASE_URL")
    engine = make_engine(url or f"sqlite:///{tmp_path / 'api.db'}")
    if url:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    factory = session_factory(engine)
    with factory() as session:
        seed_from_dir(session, ROOT / "configs")
    with factory() as session:
        session.info["factory"] = factory
        yield session
    engine.dispose()


@pytest.fixture
def client(db: Session) -> Iterator[TestClient]:
    app = create_app(db.info["factory"], sweep_seconds=0)
    with TestClient(app) as c:
        yield c
