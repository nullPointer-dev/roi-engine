"""Like-for-like period comparison: the previous window re-priced at the current
window's version, with the as-booked figures alongside."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from roi_api.db.tables import ResultRow
from roi_api.services import like_for_like
from roi_api.services.configs import DbSource
from roi_api.services.filters import Filters
from roi_api.services.scoring import load_events
from roi_engine import total
from roi_engine.pipeline import score_batch
from tests.api.test_roi_api import EVENTS


def shifted(days: int, tag: str) -> list[dict]:
    out = []
    for e in EVENTS:
        ts = datetime.fromisoformat(e["timestamp"]) + timedelta(days=days)
        out.append(
            {
                **e,
                "event_id": f"{tag}{e['event_id']}",
                "transaction_id": f"{tag}{e['transaction_id']}",
                "timestamp": ts.isoformat(),
            }
        )
    return out


NOVEMBER = {"industry": "chatbot", "from": "2026-11-01", "to": "2026-11-30"}


@pytest.fixture
def two_months(client: TestClient) -> None:
    for batch in (shifted(-28, "oct"), shifted(0, "nov")):  # 5 to 18 Oct, 2 to 15 Nov
        assert client.post("/transactions/batch", json=batch).status_code == 202


def test_the_previous_month_is_repriced_at_the_current_version(
    client: TestClient, db: Session, two_months
):
    s = client.get("/roi/summary", params=NOVEMBER).json()
    versions = {
        month: sorted(
            set(
                db.scalars(
                    select(ResultRow.config_version).where(
                        ResultRow.is_current, ResultRow.month == month
                    )
                )
            )
        )
        for month in ("2026-10", "2026-11")
    }
    (now,) = versions["2026-11"]
    assert versions["2026-10"] != [now]  # the two months were booked under different versions
    assert s["previous_basis"] == {
        "version": now,
        "repriced": True,
        "versions_as_booked": versions["2026-10"],
    }

    # Like for like: October's own events, scored by the engine at November's version.
    october = Filters(
        industry="chatbot",
        date_from=datetime(2026, 10, 1).date(),
        date_to=datetime(2026, 10, 31).date(),
    )
    keys = list(db.execute(october.apply(select(ResultRow.tenant, ResultRow.transaction_id))))
    ref = total(
        score_batch(
            load_events(db, [tuple(k) for k in keys]),
            {"chatbot": [DbSource(db).resolve("chatbot", now)]},
        ).results
    )
    assert s["previous"]["count"] == ref.count == len(EVENTS)
    assert s["previous"]["net"] == pytest.approx(ref.net)
    assert s["previous"]["penalties"] == pytest.approx(ref.penalties)

    # As booked: the stored results, untouched.
    booked = sum(db.scalars(october.apply(select(ResultRow.net_value))).all())
    assert s["previous_as_booked"]["net"] == pytest.approx(booked)
    assert s["previous_as_booked"]["net"] != pytest.approx(s["previous"]["net"])


@pytest.mark.parametrize("group_by", ["journey", "outcome,channel", "team", "team,journey"])
def test_grouped_rows_are_repriced_too_and_add_up(client: TestClient, two_months, group_by):
    s = client.get("/roi/summary", params={**NOVEMBER, "group_by": group_by}).json()
    prev = [r["previous"] for r in s["rows"] if r["previous"]]
    booked = [r["previous_as_booked"] for r in s["rows"] if r["previous_as_booked"]]
    assert sum(p["net"] for p in prev) == pytest.approx(s["previous"]["net"], abs=0.01)
    assert sum(p["cost"] for p in prev) == pytest.approx(s["previous"]["cost"], abs=0.01)
    assert sum(b["net"] for b in booked) == pytest.approx(s["previous_as_booked"]["net"], abs=0.01)


def test_a_window_booked_at_the_same_version_is_not_repriced(client: TestClient, two_months):
    week = {"industry": "chatbot", "from": "2026-11-09", "to": "2026-11-15"}
    s = client.get("/roi/summary", params=week).json()
    assert s["previous_basis"]["repriced"] is False
    assert s["previous"] == s["previous_as_booked"]


def test_repriced_results_are_cached_until_the_window_changes(
    client: TestClient, db: Session, two_months, monkeypatch: pytest.MonkeyPatch
):
    like_for_like._CACHE.clear()
    calls = []
    real = like_for_like._score
    monkeypatch.setattr(like_for_like, "_score", lambda *a: calls.append(1) or real(*a))
    client.get("/roi/summary", params=NOVEMBER)
    client.get("/roi/summary", params={**NOVEMBER, "group_by": "journey"})
    assert len(calls) == 1
    # a late event in October re-scores a result there: the cache no longer applies
    late = shifted(-27, "late")[:1]
    client.post("/transactions/batch", json=late)
    client.get("/roi/summary", params=NOVEMBER)
    assert len(calls) == 2


def test_no_window_means_no_comparison(client: TestClient, two_months):
    s = client.get("/roi/summary", params={"industry": "chatbot"}).json()
    assert s["previous"] is None and s["previous_basis"] is None


def test_one_stored_repricing_serves_every_filter_and_outlives_the_memory_cache(
    client: TestClient, db: Session, two_months, monkeypatch: pytest.MonkeyPatch
):
    from roi_api.db.tables import RepricedRow

    scored: list[int] = []
    real = like_for_like._score

    def counting(*args, **kwargs):
        out = real(*args, **kwargs)
        scored.append(len(out))
        return out

    monkeypatch.setattr(like_for_like, "_score", counting)
    like_for_like._CACHE.clear()
    whole = client.get("/roi/summary", params=NOVEMBER).json()["previous"]
    assert scored == [len(EVENTS)]  # the whole October window, once
    (row,) = db.scalars(select(RepricedRow)).all()
    assert row.industry == "chatbot" and "|2026-10-01|2026-10-31|" in row.key

    like_for_like._CACHE.clear()  # a restart: memory is gone, the stored row is not
    journeys = client.get("/dimensions", params={"industry": "chatbot"}).json()["journeys"]
    parts = [
        client.get("/roi/summary", params={**NOVEMBER, "journey": j}).json()["previous"]
        for j in journeys
    ]
    assert scored == [len(EVENTS)]  # no second scoring, for any filter
    assert sum(p["count"] for p in parts) == whole["count"]
    assert sum(p["net"] for p in parts) == pytest.approx(whole["net"])
