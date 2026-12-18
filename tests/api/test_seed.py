from __future__ import annotations

import json
import runpy
import sys
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from roi_api.db.tables import ActualRow, AllocationRow, EventRow, ResultRow, TransactionRow
from roi_api.services.seed import seed
from roi_api.settings import DEFAULT_DEMO_END_DATE, get_settings
from roi_engine.simulate import day_end
from tests.conftest import ROOT

LAST_DAY = date(2026, 12, 17)


def count(db: Session, col) -> int:
    return int(db.scalar(select(func.count(col))) or 0)


def test_seed_generates_scores_and_bills(db: Session, tmp_path: Path):
    labelled = tmp_path / "labelled.jsonl"
    summary = seed(
        db,
        config_dir=ROOT / "configs",
        scale=0.05,
        days=45,
        end_date=LAST_DAY,
        industries=["ecommerce", "insurance_claims"],
        labelled_path=labelled,
    )
    assert set(summary.industries) == {"ecommerce", "insurance_claims"}
    transactions = sum(summary.industries.values())
    assert count(db, EventRow.event_id) == summary.events
    current = db.scalar(select(func.count(ResultRow.id)).where(ResultRow.is_current))
    assert current == transactions  # every transaction has exactly one current result
    assert {t for (t,) in db.execute(select(ResultRow.trigger).distinct())} == {"seed"}
    # November is complete inside the window: billed and allocated. December is still estimated.
    periods = {p for (p,) in db.execute(select(ActualRow.period).distinct())}
    assert periods == {"2026-11"}
    statuses = dict(
        db.execute(
            select(ResultRow.month, func.count())
            .where(ResultRow.status == "final")
            .group_by(ResultRow.month)
        ).all()
    )
    assert statuses.get("2026-11", 0) > 0 and "2026-12" not in statuses
    assert count(db, AllocationRow.id) == summary.bills
    rows = [json.loads(line) for line in labelled.read_text().splitlines()]
    assert rows and {r["label"] for r in rows} <= {"success", "wrong"}
    again = seed(db, config_dir=ROOT / "configs", scale=0.05, if_empty=True)
    assert again.skipped


def test_demo_window_is_pinned_to_a_date_not_today(db: Session):
    # Reviewers who seed in January must see the same stories as the recording.
    assert get_settings().demo_end_date == date.fromisoformat(DEFAULT_DEMO_END_DATE)
    assert DEFAULT_DEMO_END_DATE == "2026-12-15"
    seed(db, config_dir=ROOT / "configs", scale=0.05, days=3, industries=["ecommerce"])
    last = db.scalar(select(func.max(TransactionRow.first_ts)))
    assert last is not None
    assert last.astimezone(ZoneInfo("Asia/Kolkata")).date() == date(2026, 12, 15)


def test_day_end_is_the_last_instant_of_the_day_in_its_timezone():
    end = day_end(date(2026, 12, 31), "Asia/Kolkata")
    assert end.isoformat() == "2026-12-31T18:29:59.999999+00:00"
    assert day_end(date(2026, 12, 31), "UTC").isoformat() == "2026-12-31T23:59:59.999999+00:00"


def test_generate_data_script_writes_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out = tmp_path / "gen"
    monkeypatch.setattr(
        sys, "argv", ["generate_data.py", "--out", str(out), "--scale", "0.02", "--days", "20"]
    )
    runpy.run_path(str(ROOT / "scripts" / "generate_data.py"), run_name="__main__")
    assert (out / "chatbot.jsonl").exists() and (out / "supply_chain.actuals.json").exists()
    first = json.loads((out / "ecommerce.jsonl").read_text().splitlines()[0])
    assert first["industry"] == "ecommerce" and "signals" in first


def _small_config_dir(db: Session, tmp_path: Path) -> Path:
    """The shared libraries and one process industry, copied so a test can edit them,
    on an empty database (the fixture loads every config)."""
    import shutil

    from roi_api.services import fingerprint

    fingerprint.wipe(db)
    root = tmp_path / "configs"
    shutil.copytree(ROOT / "configs" / "_shared", root / "_shared")
    shutil.copytree(ROOT / "configs" / "insurance_claims", root / "insurance_claims")
    return root


def test_if_stale_reseeds_when_a_config_file_changes(db: Session, tmp_path: Path):
    from roi_api.services import fingerprint

    configs = _small_config_dir(db, tmp_path)

    def run():
        return seed(db, config_dir=configs, scale=0.05, days=3, end_date=LAST_DAY, if_stale=True)

    first = run()
    assert not first.skipped and first.industries
    stored = fingerprint.stored(db)
    assert stored is not None and stored["seed_code"] == fingerprint.SEED_CODE_VERSION
    assert stored["demo_end_date"] == LAST_DAY.isoformat() and stored["days"] == 3
    events = count(db, EventRow.event_id)

    assert run().skipped  # same files, same settings: nothing to do
    assert count(db, EventRow.event_id) == events

    path = configs / "insurance_claims" / "v1.yaml"
    path.write_text(path.read_text() + "\n# an edit to a published file\n")
    again = run()
    assert again.rebuilt and not again.skipped
    assert count(db, EventRow.event_id) == events  # wiped first: nothing counted twice
    current = db.scalar(select(func.count(ResultRow.id)).where(ResultRow.is_current))
    assert current == count(db, TransactionRow.transaction_id)
    assert fingerprint.stored(db)["configs"] != stored["configs"]


def test_if_stale_reseeds_when_the_scale_changes(db: Session, tmp_path: Path):
    configs = _small_config_dir(db, tmp_path)
    seed(db, config_dir=configs, scale=0.05, days=3, end_date=LAST_DAY, if_stale=True)
    bigger = seed(db, config_dir=configs, scale=0.1, days=3, end_date=LAST_DAY, if_stale=True)
    assert bigger.rebuilt and not bigger.skipped


def test_a_partial_seed_leaves_no_fingerprint(db: Session):
    from roi_api.services import fingerprint

    seed(db, config_dir=ROOT / "configs", scale=0.05, days=3, industries=["ecommerce"])
    assert fingerprint.stored(db) is None
