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
    # TF-IDF and rules only (no model download), on a small corpus
    run(
        "train.py",
        "--out",
        str(tmp_path),
        "--no-embeddings",
        "--draws",
        "1",
        "--size",
        "300",
        "--bootstrap",
        "20",
        monkeypatch=monkeypatch,
    )
    assert (tmp_path / "wrong_model.joblib").exists()
    report = json.loads((tmp_path / "classifier_metrics.json").read_text())
    assert report["chosen"] == "rules_only"  # the only candidate without embeddings
    assert set(report["test"]) == {"chatbot", "ecommerce", "hospital_admin", "voice_agent"}
    assert report["corpus"]["chatbot"]["test"] > 0 and len(report["hash"]) == 16
    run("evaluate.py", "--models", str(tmp_path), "--scale", "0.03", monkeypatch=monkeypatch)
    metrics = json.loads((tmp_path / "metrics.json").read_text())["chatbot"]
    assert set(metrics["per_class"]) == {"success", "wrong", "looped", "errored", "no_answer"}
    assert 0 < metrics["accuracy"] <= 1 and metrics["transactions"] > 0
    assert metrics["confusion"]["looped"]["looped"] > 0
    # the traffic precision check applies only where automatic wrong calls are on
    every = json.loads((tmp_path / "metrics.json").read_text())
    for name, cal in report["calibration"].items():
        k = every[name]["checks"]
        assert k["automatic_wrong_on"] == cal["automatic_wrong"]
        assert (k["inside"] is None) == (not cal["automatic_wrong"])


def test_the_frozen_test_split_has_not_moved(monkeypatch: pytest.MonkeyPatch):
    # The judge's cached answers and every reported figure are tied to this split.
    run("freeze_test_split.py", "--check", monkeypatch=monkeypatch)
    frozen = json.loads((ROOT / "models" / "test_split.json").read_text())
    assert set(frozen) == {"chatbot", "ecommerce", "hospital_admin", "voice_agent"}
    assert all(r["reply_templates"] >= 20 for r in frozen.values())
