"""`roi fingerprint`: what a fresh seed would be built from, and whether a saved one (the
demo snapshot's) still matches the files, so a stale snapshot is never restored."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from roi_api.settings import get_settings
from roi_cli.main import app
from tests.conftest import ROOT

runner = CliRunner()


@pytest.fixture
def models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "models"
    d.mkdir()
    (d / "judge_cache.jsonl").write_text('{"key": "a"}\n')
    monkeypatch.setenv("MODELS_DIR", str(d))
    get_settings.cache_clear()
    yield d
    get_settings.cache_clear()


def test_a_saved_fingerprint_is_current_until_an_input_changes(models: Path, tmp_path: Path):
    configs = tmp_path / "configs"
    shutil.copytree(ROOT / "configs", configs)
    out = runner.invoke(app, ["fingerprint", "--root", str(configs)])
    assert out.exit_code == 0
    saved = json.loads(out.output)
    assert {"configs", "model", "judge_cache", "seed_scale", "demo_end_date"} <= set(saved)
    snap = tmp_path / "snap.json"
    snap.write_text(out.output)

    same = runner.invoke(app, ["fingerprint", "--root", str(configs), "--compare", str(snap)])
    assert same.exit_code == 0 and "current" in same.output

    # a judge-day run adds answers: the snapshot is stale, and says why
    with (models / "judge_cache.jsonl").open("a") as f:
        f.write('{"key": "b"}\n')
    stale = runner.invoke(
        app, ["fingerprint", "--root", str(configs), "--compare", "-"], input=snap.read_text()
    )
    assert stale.exit_code == 1 and "judge_cache" in stale.output

    # no saved fingerprint, or a broken one, is stale too
    broken = runner.invoke(
        app, ["fingerprint", "--root", str(configs), "--compare", "-"], input="not json"
    )
    assert broken.exit_code == 1
