"""The CLI against a database: migrate, load configs, publish, roll back, re-score."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from roi_api.settings import get_settings
from roi_cli.main import app
from tests.conftest import ROOT, latest_version

ECO = latest_version("ecommerce")
"""The live ecommerce version, from the registry: a new version needs no test edit."""

runner = CliRunner()


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'cli.db'}")
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def run(*args: str) -> str:
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, result.output
    return result.output


def test_cli_publish_rollback_and_rescore(database: Path):
    assert "up to date" in run("db", "upgrade")
    files = len(list((ROOT / "configs").rglob("v*.yaml")))
    assert f"loaded {files} config versions" in run("config", "load", str(ROOT / "configs"))
    assert "loaded 0 config versions" in run("config", "load", str(ROOT / "configs"))
    nxt = database / f"v{ECO + 1}.yaml"
    nxt.write_text(
        (ROOT / "configs" / "ecommerce" / f"v{ECO}.yaml")
        .read_text()
        .replace(f"version: {ECO}", f"version: {ECO + 1}")
    )
    assert f"published ecommerce v{ECO + 1}" in run(
        "config", "publish", "ecommerce", "--file", str(nxt), "--note", "same as the live one"
    )
    assert "re-scored 0 ecommerce" in run(
        "config", "rollback", "ecommerce", "--to", "1", "--rescore"
    )
    assert "re-scored 0 ecommerce" in run(
        "rescore", "ecommerce", "--from", "2026-11-01", "--to", "2026-11-30"
    )
    assert "re-scored 0 ecommerce" in run("rescore", "ecommerce", "--only-fallback")


def test_cli_errors(database: Path):
    run("db", "upgrade")
    run("config", "load", str(ROOT / "configs"))
    assert runner.invoke(app, ["config", "publish", "ecommerce"]).exit_code == 1
    assert (
        runner.invoke(app, ["config", "publish", "ecommerce", "2"]).exit_code == 1
    )  # already published
    assert (
        runner.invoke(app, ["config", "rollback", "ecommerce", "--to", str(ECO)]).exit_code == 1
    )  # the live version
    bad = database / "bad.yaml"
    bad.write_text("version: 9\n")
    out = runner.invoke(app, ["config", "publish", "ecommerce", "--file", str(bad)])
    assert out.exit_code == 1 and "Field required" in out.output
    broken = database / "configs" / "x"
    broken.mkdir(parents=True)
    (broken / "v1.yaml").write_text("version: 1\n")
    assert runner.invoke(app, ["config", "load", str(database / "configs")]).exit_code == 1


def test_cli_seed(database: Path):
    run("db", "upgrade")
    out = run(
        "seed",
        "--scale",
        "0.02",
        "--days",
        "10",
        "--industry",
        "voice_agent",
        "--labelled",
        str(database / "l.jsonl"),
    )
    assert "seeded" in out and "voice_agent" in out
    assert "already exist" in run("seed", "--if-empty", "--labelled", str(database / "l.jsonl"))


def test_cli_precompute_stores_each_months_repricing(database: Path):
    from sqlalchemy import create_engine, func, select

    from roi_api.db.tables import RepricedRow

    run("db", "upgrade")
    run("seed", "--scale", "0.02", "--days", "40", "--industry", "ecommerce", "--end", "2026-11-20")
    out = run("precompute")
    assert "ecommerce 2026-11: previous window at v" in out
    engine = create_engine(f"sqlite:///{database / 'cli.db'}")
    with engine.connect() as conn:
        assert conn.scalar(select(func.count()).select_from(RepricedRow)) >= 1
    assert run("precompute") == out  # stored: the second run reads, and stores nothing new
