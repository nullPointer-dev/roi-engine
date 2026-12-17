from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from roi_api.db.session import get_session, make_engine, session_factory
from roi_api.db.tables import Base
from roi_api.main import create_app
from roi_api.services.configs import seed_from_dir
from tests.conftest import ROOT


@pytest.fixture
def db(tmp_path: Path) -> Iterator[Session]:
    engine = make_engine(f"sqlite:///{tmp_path / 'api.db'}")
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
    app = create_app()
    factory = db.info["factory"]

    def _session() -> Iterator[Session]:
        with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as c:
        yield c
