"""scripts/train.py and scripts/evaluate.py, end to end on a small sample."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import pytest

from tests.conftest import ROOT


def run(script: str, *args: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", [script, *args])
    runpy.run_path(str(ROOT / "scripts" / script), run_name="__main__")


def test_train_then_evaluate_write_models_and_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    args = ("--scale", "0.03")
    run("train.py", "--out", str(tmp_path), *args, monkeypatch=monkeypatch)
    assert (tmp_path / "chatbot.joblib").exists()
    run("evaluate.py", "--models", str(tmp_path), *args, monkeypatch=monkeypatch)
    metrics = json.loads((tmp_path / "metrics.json").read_text())["chatbot"]
    assert set(metrics["per_class"]) == {"success", "wrong", "looped", "errored", "no_answer"}
    assert 0 < metrics["accuracy"] <= 1 and metrics["transactions"] > 0
    assert metrics["confusion"]["looped"]["looped"] > 0
