"""professional_services was added with one YAML file and no code change."""

from __future__ import annotations

import re
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from roi_api.db.tables import ActualRow, ResultRow
from roi_api.services.seed import seed
from roi_engine import load_dir, resolve
from tests.conftest import ROOT

CODE = [ROOT / "src", ROOT / "frontend" / "src", ROOT / "sdk", ROOT / "scripts"]


def test_professional_services_is_one_yaml_file_and_no_code():
    folder = ROOT / "configs" / "professional_services"
    assert sorted(p.name for p in folder.iterdir()) == ["v1.yaml"]
    pattern = re.compile(r"professional[_ ]services", re.IGNORECASE)
    named = [
        str(p.relative_to(ROOT))
        for base in CODE
        for p in base.rglob("*")
        if p.is_file() and p.suffix in {".py", ".ts", ".tsx"} and pattern.search(p.read_text())
    ]
    assert named == []  # nothing in the code knows it exists
    rc = resolve("professional_services", 1, load_dir(ROOT / "configs"))
    assert rc.config.simulation is not None and rc.config.currency == "INR"


def test_professional_services_seeds_and_scores_like_any_industry(db: Session, tmp_path: Path):
    summary = seed(
        db,
        config_dir=ROOT / "configs",
        scale=0.1,
        days=60,
        industries=["professional_services"],
        labelled_path=tmp_path / "labelled.jsonl",
    )
    assert summary.industries["professional_services"] > 0
    outcomes = {
        o
        for (o,) in db.execute(
            select(ResultRow.outcome)
            .where(ResultRow.industry == "professional_services")
            .distinct()
        )
    }
    assert {"success", "wrong", "looped", "no_answer"} <= outcomes
    labels = {c for (c,) in db.execute(select(ResultRow.custom_label).distinct()) if c is not None}
    assert {"rework", "revision_loop"} <= labels  # its own outcome categories
    bills = db.scalar(
        select(func.count(ActualRow.id)).where(ActualRow.industry == "professional_services")
    )
    assert bills and bills > 0
