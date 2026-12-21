"""scripts/judge_day.py and scripts/evaluate_judge.py, with no network and no key."""

from __future__ import annotations

import json
import runpy
import shutil
import sys
from pathlib import Path

import pytest

from roi_api.services.judge import Answer, write_cache
from tests.conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture
def models(tmp_path: Path) -> Path:
    """The committed sample, without the committed answers."""
    out = tmp_path / "models"
    out.mkdir()
    shutil.copy(ROOT / "models" / "judge_sample.json", out / "judge_sample.json")
    return out


def run(script: str, *args: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", [script, *args])
    runpy.run_path(str(ROOT / "scripts" / script), run_name="__main__")


def test_the_sample_is_full_batches_of_one_journey_from_the_frozen_split():
    from judge_data import test_splits

    sample = json.loads((ROOT / "models" / "judge_sample.json").read_text())
    frozen = json.loads((ROOT / "models" / "test_split.json").read_text())
    splits = test_splits(ROOT / "configs")
    for name, s in sample.items():
        assert len(s["items"]) == 120 and s["fingerprint"] == frozen[name]["fingerprint"]
        per_journey: dict[str, int] = {}
        for row in s["items"]:
            per_journey[row["journey"]] = per_journey.get(row["journey"], 0) + 1
        assert all(n % s["batch_size"] == 0 for n in per_journey.values())
        # each journey is split as evenly as its count allows between wrong and success
        # (a journey whose types have no wrong recipe has no wrong replies to sample)
        split = splits[name]
        for journey, n in per_journey.items():
            wrong = sum(r["true_label"] == "wrong" for r in s["items"] if r["journey"] == journey)
            have = sum(
                e.true_label == "wrong" for e in split.examples if split.journey(e) == journey
            )
            assert wrong == min(n // 2, have) or (have > n // 2 and wrong == (n + 1) // 2)


def test_cached_items_are_never_asked_again(models: Path):
    from judge_day import evaluation_batches

    before = evaluation_batches(ROOT / "configs", models, {})
    size = json.loads((models / "judge_sample.json").read_text())["chatbot"]["batch_size"]
    assert sum(len(b.items) for b in before) == 480 and all(len(b.items) == size for b in before)
    assert all(len({b.policy}) == 1 for b in before)
    listed = before[0].models[0]

    def by(model: str) -> Answer:
        return Answer("wrong", 0.9, "r", model, 1, 1, 0, 10, "2026-12-18")

    done = {it.key: by(listed) for it in before[0].items} | {before[5].items[0].key: by(listed)}
    unlisted = {before[7].items[0].key: by("some/router-pick:free")}  # asked again
    after = evaluation_batches(ROOT / "configs", models, done | unlisted)
    # every item whose text is cached is skipped, duplicates of a cached text included
    cached = sum(1 for b in before for it in b.items if it.key in done)
    assert sum(len(b.items) for b in after) == 480 - cached and cached >= len(done)
    keys = {it.key for b in after for it in b.items}
    assert not keys & set(done) and set(unlisted) <= keys


def test_a_dry_run_needs_no_key_and_calls_nothing(
    models: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    import roi_api.services.llm as llm

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(llm.LLMClient, "_request", lambda *a, **k: pytest.fail("network"))
    run("judge_day.py", "--models", str(models), "--dry-run", monkeypatch=monkeypatch)
    size = json.loads((models / "judge_sample.json").read_text())["chatbot"]["batch_size"]
    assert f"480 evaluation items in {480 // size} batches" in capsys.readouterr().out


def test_the_evaluation_runs_from_the_cache_alone(models: Path, monkeypatch: pytest.MonkeyPatch):
    from judge_data import load_sample, test_splits

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    splits = test_splits(ROOT / "configs")
    sample = load_sample(models, splits)
    split = splits["ecommerce"]
    answers = {}
    for n, row in enumerate(sample["ecommerce"]["items"][:20]):
        key = split.item(split.examples[row["index"]])[1].key
        label = (
            row["true_label"]
            if n % 10
            else ("success" if row["true_label"] == "wrong" else "wrong")
        )
        model = split.judge.models[0]
        answers[key] = Answer(label, 0.9, "r", model, 100, 30, 10, 10, "2026-12-18")
    write_cache(models / "judge_cache.jsonl", answers)
    run("evaluate_judge.py", "--models", str(models), "--no-classifier", monkeypatch=monkeypatch)
    report = json.loads((models / "judge_metrics.json").read_text())["industries"]
    eco = report["ecommerce"]
    assert (eco["answered"], eco["judge"]["accuracy"]) == (20, 0.9)  # two of 20 flipped
    assert eco["by_model"] == {split.judge.models[0]: {"items": 20, "accuracy": 0.9}}
    assert eco["tokens_per_item"] == {"in": 100.0, "out": 30.0, "reasoning": 10.0}
    assert report["chatbot"]["answered"] == 0 and "judge" not in report["chatbot"]


def test_the_band_is_packed_into_one_journey_batches_ranked_by_money(tmp_path: Path):
    from types import SimpleNamespace

    from judge_band import pack
    from judge_day import band_batches

    judge = SimpleNamespace(batch_size=2, models=["m:free"])

    def item(n: int, at_risk: float, review_cost: float) -> dict:
        return {
            "key": f"k{n}",
            "request": f"q{n}",
            "reply": f"r{n}",
            "transactions": 1,
            "p_wrong": 0.3,
            "leans": "success",
            "at_risk": at_risk,
            "_policy": "p",
            "_judge": judge,
            "_review_cost": review_cost,
            "_currency": "INR",
        }

    found = {
        "model": "lrA-x (h)",
        "items": {
            ("alpha", "j1", "k1"): item(1, 10.0, 10.0),  # 1 review's worth
            ("alpha", "j1", "k2"): item(2, 50.0, 10.0),  # 5
            ("alpha", "j1", "k3"): item(3, 30.0, 10.0),  # 3
            ("beta", "j2", "k4"): item(4, 2.0, 0.5),  # 4: another currency, the same scale
        },
    }
    out = pack(found)
    groups = out["groups"]
    # batches of one journey, the costliest items first within it, ranked by total
    assert [(g["industry"], [i["key"] for i in g["items"]]) for g in groups] == [
        ("alpha", ["k2", "k3"]),
        ("beta", ["k4"]),
        ("alpha", ["k1"]),
    ]
    assert [g["rank"] for g in groups] == [1, 2, 3]
    assert out["summary"]["alpha"]["batches"] == 2 and out["summary"]["alpha"]["items"] == 3
    assert all(not k.startswith("_") for g in groups for i in g["items"] for k in i)
    # judge-day reads it in that order, one request per batch
    (tmp_path / "judge_band.json").write_text(json.dumps(out))
    batches = band_batches(tmp_path, {})
    assert [[i.key for i in b.items] for b in batches] == [["k2", "k3"], ["k4"], ["k1"]]


def test_the_judge_intervals_are_exact_on_items_and_stay_honest_at_n_of_n():
    import numpy as np

    from evaluate_judge import exact, judge_alone

    assert exact(120, 120) == [0.9697, 1.0]  # never "1.000 (1.000 to 1.000)"
    assert exact(118, 120) == [0.9411, 0.998]
    assert exact(0, 5)[0] == 0.0 and exact(0, 0) is None
    y = np.array([1] * 10 + [0] * 10)
    jy = np.array([1] * 9 + [0] + [0] * 9 + [1])
    out = judge_alone(y, jy, [f"t{i % 4}" for i in range(20)])
    assert out["templates"] == 4 and out["accuracy_counts"] == [18, 20]
    assert out["accuracy_interval"] == exact(18, 20)
    w = out["wrong"]
    assert w["counts"] == {"right": 9, "called": 10, "actual": 10}
    assert w["intervals"]["precision"] == exact(9, 10) == w["intervals"]["recall"]
    lo, hi = w["intervals"]["f1"]
    assert lo == exact(9, 10)[0] and hi == exact(9, 10)[1]  # equal P and R bounds
