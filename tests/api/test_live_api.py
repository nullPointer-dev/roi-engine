"""Live mode: GET /stream sends each industry's simulated transactions as they are scored
through the normal ingest path, for any published industry with a simulation block."""

from __future__ import annotations

import json
import time

from fastapi.testclient import TestClient

from tests.api.test_made_up_industry_api import YAML as BEES

SIMULATED = (
    BEES
    + """
simulation:
  daily_volume: 10
  channels: {field: 1}
  terminal_signals: {hive_state: harvested}
  types:
    hive_inspection:
      share: 1
      recipes:
        harvest: {weight: 3, signals: {minutes: 30, honey_kg: 5}}
        swarm: {weight: 1, terminal: false, signals: {minutes: 20, hive_state: lost}}
"""
)


def events(client: TestClient, industry: str, n: int) -> list[tuple[str, dict]]:
    out = []
    with client.stream("GET", "/stream", params={"industry": industry, "limit": n}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        assert r.headers["x-accel-buffering"] == "no"
        name = None
        for line in r.iter_lines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: ") and name:
                out.append((name, json.loads(line[6:])))
    return out


def test_an_industry_published_from_yaml_a_minute_ago_streams_and_is_scored(client: TestClient):
    client.app.state.live.rate = 50  # fast, for the test
    assert (
        client.post("/configs", json={"name": "beekeeping", "yaml": SIMULATED}).status_code == 201
    )
    assert client.post("/configs/beekeeping/publish", json={"version": 1}).status_code == 200

    got = events(client, "beekeeping", 4)
    assert got[0] == ("hello", {"industry": "beekeeping", "rate": 50, "demo_day": None})
    txns = [d for name, d in got if name == "transaction"]
    assert len(txns) == 4
    started = time.time()
    for t in txns:
        assert t["industry"] == "beekeeping" and t["currency"] == "EUR"
        assert t["outcome"] in {"success", "no_answer"} and t["method"] == "rule"
        assert set(t) >= {"transaction_id", "ts", "status", "cost_to_serve", "net_value", "roi"}
        # scored through the normal path: stored, with its receipt and history
        receipt = client.get(f"/transactions/{t['transaction_id']}").json()
        assert receipt["net_value"] == t["net_value"]
        assert abs(started - _epoch(t["ts"])) < 120  # dated now
    listed = client.get("/transactions", params={"industry": "beekeeping", "limit": 50}).json()
    assert listed["total"] >= 4


def _epoch(iso: str) -> float:
    from datetime import datetime

    return datetime.fromisoformat(iso).timestamp()


def test_the_band_goes_to_review_and_the_judge_reads_its_cache(client: TestClient, monkeypatch):
    from roi_api.services import scoring
    from roi_engine import Outcome, Prediction

    class Unsure:  # every reply lands in the band
        def predict(self, text, ctx):
            return Prediction(Outcome.WRONG, 0.5, "band", decided=False, p_wrong=0.5)

    from roi_api.services.judge import CachedJudge

    judges: list[object] = []
    real = scoring.judge

    def spy():  # the judge live scoring gets is the cache-only one, as for any ingest
        j = real()
        judges.append(j)
        return j

    monkeypatch.setattr(scoring, "classifier", lambda: Unsure())
    monkeypatch.setattr(scoring, "judge", spy)
    client.app.state.live.rate = 50
    got = [d for name, d in events(client, "chatbot", 12) if name == "transaction"]
    waiting = [t for t in got if t["status"] == "needs_review"]
    assert waiting, "replies the classifier is unsure about wait for review"
    queue = client.get("/review", params={"industry": "chatbot", "limit": 200}).json()
    ids = {i["transaction_id"] for i in queue["items"]}
    assert {t["transaction_id"] for t in waiting} <= ids
    assert judges and all(isinstance(j, CachedJudge) for j in judges)


def test_an_industry_without_a_simulation_block_cannot_stream(client: TestClient):
    assert client.post("/configs", json={"name": "beekeeping", "yaml": BEES}).status_code == 201
    assert client.post("/configs/beekeeping/publish", json={"version": 1}).status_code == 200
    r = client.get("/stream", params={"industry": "beekeeping"})
    assert r.status_code == 404 and "simulation" in r.json()["detail"]
    assert client.get("/stream", params={"industry": "nobody"}).status_code == 404


def test_the_demo_clock_stamps_live_transactions_on_the_seeded_last_day(client: TestClient):
    from datetime import UTC, date, datetime

    from roi_api.services.live import demo_now

    at = datetime(2026, 12, 20, 8, 32, tzinfo=UTC)  # 14:02 in Kolkata
    assert demo_now(date(2026, 12, 15), "Asia/Kolkata", at) == datetime(
        2026, 12, 15, 8, 32, tzinfo=UTC
    )
    client.app.state.live.rate = 50
    client.app.state.live.demo_day = date(2026, 12, 15)
    got = events(client, "chatbot", 2)
    assert got[0][1]["demo_day"] == "2026-12-15"
    for name, t in got[1:]:
        assert name == "transaction"
        assert datetime.fromisoformat(t["ts"]).astimezone(UTC).date() in (
            date(2026, 12, 14),
            date(2026, 12, 15),
        )  # the last day, in the industry's own timezone


def test_the_demo_example_industry_publishes_from_yaml_and_streams_without_a_judge(
    client: TestClient,
):
    """examples/new_industry.yaml is the example to paste on Config: it must publish as is,
    have no judge (so Live mode for it spends no judge requests), and stream."""
    from tests.conftest import ROOT

    text = (ROOT / "examples" / "new_industry.yaml").read_text()
    assert "judge" not in text.split("simulation:")[0].replace("no judge", "")
    client.app.state.live.rate = 50
    created = client.post("/configs", json={"name": "field_service", "yaml": text})
    assert created.status_code == 201, created.text
    assert client.post("/configs/field_service/publish", json={"version": 1}).status_code == 200
    got = [d for name, d in events(client, "field_service", 6) if name == "transaction"]
    assert len(got) == 6
    for t in got:
        assert t["method"] in {"rule", "fallback"} and t["currency"] == "INR"
        receipt = client.get(f"/transactions/{t['transaction_id']}").json()
        assert receipt["judge_available"] is False
