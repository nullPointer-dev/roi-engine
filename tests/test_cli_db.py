"""The CLI against a database: migrate, load configs, publish, roll back, re-score."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from roi_api.settings import get_settings
from roi_cli.main import app
from tests.conftest import ROOT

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
    v6 = database / "v6.yaml"
    v6.write_text(
        (ROOT / "configs" / "ecommerce" / "v5.yaml").read_text().replace("version: 5", "version: 6")
    )
    assert "published ecommerce v6" in run(
        "config", "publish", "ecommerce", "--file", str(v6), "--note", "same as v5"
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
        runner.invoke(app, ["config", "rollback", "ecommerce", "--to", "5"]).exit_code == 1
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
