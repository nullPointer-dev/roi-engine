"""Live judging with a fake judge: band items are judged and re-scored, "Ask the judge
now" works for one item, the reserve and the hourly cap stop calls, a timeout leaves the
item waiting, and the key never appears in logs or responses."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from fastapi.testclient import TestClient

from roi_api.services import judge_live, scoring
from roi_api.services.judge import CachedJudge
from roi_api.services.judge_live import LiveJudge
from roi_api.services.llm import LLMClient, LLMError
from roi_engine import Outcome, Prediction
from tests.api.test_judge import FakeClient

SECRET = "sk-or-v1-0123456789abcdef-SECRET"


class Unsure:
    """Every reply lands in the band, leaning wrong: it waits for the judge."""

    def predict(self, text: str, ctx: Any) -> Prediction:
        return Prediction(Outcome.WRONG, 0.55, "in the band", decided=False, p_wrong=0.5)


def events(n: int, start: int = 0) -> list[dict[str, Any]]:
    return [
        {
            "event_id": f"j{i}",
            "transaction_id": f"j{i}",
            "industry": "chatbot",
            "transaction_type": "order_tracking",
            "channel": "web_chat",
            "timestamp": "2026-11-03T10:00:00+00:00",
            "signals": {
                "status": "completed",
                "ai_turns": 1,
                "turns": [f"where is order {i}"],
                "response_text": f"Your password was reset for account {i}.",
            },
        }
        for i in range(start, start + n)
    ]


@pytest.fixture
def setup(client: TestClient, db, monkeypatch):
    monkeypatch.setattr(scoring, "classifier", lambda: Unsure())
    monkeypatch.setenv("OPENROUTER_API_KEY", SECRET)
    updates: list[tuple[str, list[Any]]] = []

    def make(fake: FakeClient, **kw: Any) -> LiveJudge:
        worker = LiveJudge(
            db.info["factory"],
            fake,
            cached=lambda: CachedJudge([]),  # no batch answers: every item is asked
            on_update=lambda industry, rs: updates.append((industry, rs)),
            **kw,
        )
        monkeypatch.setattr(judge_live, "current", worker)
        client.app.state.judge = worker
        return worker

    return make, updates


def receipt(client: TestClient, txn: str) -> dict[str, Any]:
    return client.get(f"/transactions/{txn}").json()


def test_a_band_item_is_judged_live_and_re_scored(client: TestClient, setup):
    make, updates = setup
    fake = FakeClient(["echo"])
    worker = make(fake)
    assert client.post("/transactions/batch", json=events(3)).status_code == 202
    assert receipt(client, "j0")["status"] == "needs_review"  # waiting for the judge

    worker.flush()
    assert len(fake.bodies) == 1  # one request for the three items
    body = fake.bodies[0]
    assert all(m.endswith(":free") for m in body["models"])  # free models only
    for txn in ("j0", "j1", "j2"):
        r = receipt(client, txn)
        assert r["method"] == "judge" and r["status"] != "needs_review"
        assert r["judge"]["live"] is True and r["judge"]["model"].endswith(":free")
        assert r["judge"]["at"] and r["judge"]["latency_s"] is not None
    # Live mode's viewers hear about the new outcome
    assert updates and {r.transaction_id for _, rs in updates for r in rs} == {"j0", "j1", "j2"}
    # bought once: the same item is never asked again
    worker.notice([])
    assert client.post("/transactions/batch", json=events(1, start=0)).status_code == 202
    worker.flush()
    assert len(fake.bodies) == 1


def test_ask_the_judge_now_for_one_item(client: TestClient, setup):
    make, _ = setup
    fake = FakeClient(["echo"])
    make(fake)
    client.post("/transactions/batch", json=events(2))
    out = client.post("/transactions/j1/judge").json()
    assert out["status"] == "judged"
    assert out["receipt"]["judge"]["live"] is True and out["receipt"]["method"] == "judge"
    assert len(fake.bodies) == 1
    assert len(fake.bodies[0]["messages"][1]["content"].split('"id"')) == 2  # one item
    assert receipt(client, "j0")["status"] == "needs_review"  # the other still waits


def test_the_status_says_live_judging_is_paused_at_the_reserve_before_it_asks(
    client: TestClient, setup
):
    make, _ = setup
    make(FakeClient(["echo"], used=47))  # a fresh worker, nothing asked yet: 3 left
    status = client.get("/judge/status").json()
    assert status["live"] is True and "reserve" in (status["stopped"] or "")


def test_the_reserve_and_the_hourly_cap_stop_calls(client: TestClient, setup):
    make, _ = setup
    near_limit = FakeClient(["echo"], used=47)  # 3 left: the reserve
    worker = make(near_limit, reserve=3)
    client.post("/transactions/batch", json=events(2))
    worker.flush()
    assert near_limit.bodies == []
    assert "reserve" in (worker.stopped or "")
    assert receipt(client, "j0")["status"] == "needs_review"
    status = client.get("/judge/status").json()
    assert status["live"] is True and status["remaining"] == 3 and "reserve" in status["stopped"]
    assert "reserve" in status["ask_blocked"]  # the Ask button is disabled, with the reason

    capped = FakeClient(["echo", "echo"])
    worker = make(capped, batch=1, max_per_hour=1)
    client.post("/transactions/batch", json=events(2, start=10))
    worker.flush()
    assert len(capped.bodies) == 1  # one request, then the hourly cap
    assert "last hour" in (worker.stopped or "")


def test_a_timeout_leaves_the_item_waiting(client: TestClient, setup):
    make, _ = setup
    fake = FakeClient([LLMError(0, "no answer from the judge: The read operation timed out")])
    worker = make(fake)
    client.post("/transactions/batch", json=events(1))
    worker.flush()
    r = receipt(client, "j0")
    assert r["status"] == "needs_review" and r["judge"] is None
    out = client.post("/transactions/j0/judge").json()  # a second try, by hand, works
    assert out["status"] == "judged"


def test_the_key_never_appears_in_logs_or_responses(client: TestClient, setup, caplog):
    make, _ = setup
    caplog.set_level(logging.DEBUG)
    fake = FakeClient([LLMError(401, "invalid key"), "echo"])
    worker = make(fake)
    client.post("/transactions/batch", json=events(2))
    worker.flush()
    seen = [
        client.get("/judge/status").text,
        client.post("/transactions/j1/judge").text,
        client.get("/transactions/j0").text,
        client.get("/openapi.json").text,
        caplog.text,
        repr(LLMClient(api_key=SECRET)),
    ]
    assert all(SECRET not in s and "SECRET" not in s for s in seen)
    status = client.get("/judge/status").json()
    assert status["key_set"] is True  # a flag that a key is set, never the key


def test_live_judging_is_off_without_a_worker(client: TestClient, monkeypatch):
    monkeypatch.setattr(scoring, "classifier", lambda: Unsure())
    client.post("/transactions/batch", json=events(1))
    out = client.post("/transactions/j0/judge").json()
    assert out["status"] == "waiting" and "off" in out["detail"]
    assert client.get("/judge/status").json()["live"] is False


def test_a_reseed_keeps_the_verdicts_the_api_bought(client: TestClient, setup, db):
    from sqlalchemy import func, select

    from roi_api.db.tables import JudgeVerdictRow, ResultRow
    from roi_api.services import fingerprint

    make, _ = setup
    worker = make(FakeClient(["echo"]))
    client.post("/transactions/batch", json=events(1))
    worker.flush()
    fingerprint.wipe(db)
    assert db.scalar(select(func.count(ResultRow.id))) == 0  # the demo data is gone
    assert db.scalar(select(func.count()).select_from(JudgeVerdictRow)) == 1  # bought: kept


def restore_before_verdict(db, txns: list[str]) -> None:
    """What restoring a snapshot taken before the verdict does to these transactions:
    the judge's result goes, the earlier one (waiting) is current again. The verdict
    stays, as judge_verdicts survives a reset."""
    from sqlalchemy import delete, select, update

    from roi_api.db.tables import ResultRow

    for txn in txns:
        rows = db.scalars(
            select(ResultRow).where(ResultRow.transaction_id == txn).order_by(ResultRow.id)
        ).all()
        judged = [r.id for r in rows if r.method == "judge"]
        before = max(r.id for r in rows if r.method != "judge")
        db.execute(delete(ResultRow).where(ResultRow.id.in_(judged)))
        db.execute(update(ResultRow).where(ResultRow.id == before).values(is_current=True))
    db.commit()


def test_a_known_verdict_is_applied_at_start_up_and_never_asked_again(
    client: TestClient, setup, db, monkeypatch
):
    import time

    from roi_api.main import create_app
    from roi_api.settings import get_settings

    make, _ = setup
    fake = FakeClient(["echo"])
    worker = make(fake)
    client.post("/transactions/batch", json=events(2))
    worker.flush()
    assert len(fake.bodies) == 1
    bought = receipt(client, "j0")["judge"]["at"]
    restore_before_verdict(db, ["j0", "j1"])
    assert receipt(client, "j0")["status"] == "needs_review"  # the snapshot's state

    # the API starts again on the restored data: known verdicts are applied, no request
    monkeypatch.setenv("WARM_START", "1")
    get_settings.cache_clear()
    monkeypatch.setattr("roi_api.main.ml_models.judge", lambda: CachedJudge([]))
    try:
        with TestClient(create_app(db.info["factory"], sweep_seconds=0)) as fresh:
            fresh.app.state.judge = worker
            deadline = time.monotonic() + 10
            while receipt(fresh, "j0")["method"] != "judge" and time.monotonic() < deadline:
                time.sleep(0.05)
            for txn in ("j0", "j1"):
                r = receipt(fresh, txn)
                assert r["method"] == "judge" and r["status"] != "needs_review"
                assert r["judge"]["live"] is True and r["judge"]["at"] == bought  # when bought
    finally:
        get_settings.cache_clear()
    assert len(fake.bodies) == 1  # nothing was asked again


def test_ask_now_on_a_known_verdict_applies_it_without_a_request(client: TestClient, setup, db):
    make, _ = setup
    fake = FakeClient(["echo"])
    worker = make(fake)
    client.post("/transactions/batch", json=events(1))
    worker.flush()
    restore_before_verdict(db, ["j0"])
    out = client.post("/transactions/j0/judge").json()
    assert out["status"] == "judged"  # never "already known": applied
    assert out["receipt"]["method"] == "judge" and out["receipt"]["judge"]["live"] is True
    assert len(fake.bodies) == 1


def test_the_worker_re_scores_a_known_verdict_instead_of_skipping_it(client: TestClient, setup, db):
    make, updates = setup
    fake = FakeClient(["echo"])
    worker = make(fake)
    client.post("/transactions/batch", json=events(1))
    worker.flush()
    restore_before_verdict(db, ["j0"])
    updates.clear()
    worker.notice(
        [
            type(
                "R",
                (),
                {
                    "tenant": "default",
                    "transaction_id": "j0",
                    "status": type("S", (), {"value": "needs_review"})(),
                    "method": type("M", (), {"value": "ml"})(),
                },
            )()
        ]
    )
    worker.flush()
    assert receipt(client, "j0")["method"] == "judge"
    assert len(fake.bodies) == 1  # no second request
    assert [r.transaction_id for _, rs in updates for r in rs] == ["j0"]  # viewers hear


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.day = __import__("datetime").date(2026, 12, 21)

    def __call__(self) -> float:
        return self.now


def timeout() -> LLMError:
    return LLMError(0, "no answer from the judge: The read operation timed out")


def test_a_failing_model_cannot_burn_the_budget(client: TestClient, setup, caplog):
    """Each failure counts against the day: back off (60 s, doubling) and give up on an
    item after two attempts, instead of retrying at every 15 s flush."""
    make, _ = setup
    clock = Clock()
    fake = FakeClient([timeout() for _ in range(10)])
    worker = make(fake, clock=clock, today=lambda: clock.day)
    client.post("/transactions/batch", json=events(2))
    worker.flush()
    assert len(fake.bodies) == 1
    for _ in range(3):  # flushes every 15 s during the 60 s backoff: nothing is sent
        clock.now += 15
        worker.flush()
    assert len(fake.bodies) == 1
    backing = client.get("/judge/status").json()
    assert "backing off" in backing["stopped"]
    assert backing["ask_blocked"] is None  # a person may still click Ask now
    clock.now += 16  # 61 s after the failure: the second attempt
    worker.flush()
    assert len(fake.bodies) == 2
    clock.now += 119
    worker.flush()
    assert len(fake.bodies) == 2  # the backoff doubled to 120 s
    clock.now += 3600
    with caplog.at_level(logging.WARNING):
        worker.flush()
    assert len(fake.bodies) == 2  # two attempts each: the items wait for a person
    assert receipt(client, "j0")["status"] == "needs_review"
    status = client.get("/judge/status").json()
    assert status["pending"] == 0 and status["stopped"] is None
    clock.now -= 3600  # within the hour of the two failures
    assert client.get("/judge/status").json()["failed_last_hour"] == 2


def test_a_malformed_answer_is_a_failure_too(client: TestClient, setup):
    make, _ = setup
    clock = Clock()
    bad = {"model": "m:free", "choices": [{"message": {"content": "not json"}}]}
    fake = FakeClient([bad, bad])
    worker = make(fake, clock=clock, today=lambda: clock.day)
    client.post("/transactions/batch", json=events(1))
    worker.flush()
    clock.now += 30
    worker.flush()
    assert len(fake.bodies) == 1  # backing off
    assert client.get("/judge/status").json()["failed_last_hour"] == 1


def test_a_402_or_the_daily_limit_stops_asking_for_the_day(client: TestClient, setup):
    make, _ = setup
    clock = Clock()
    fake = FakeClient([LLMError(402, "Insufficient credits")])
    worker = make(fake, clock=clock, today=lambda: clock.day)
    client.post("/transactions/batch", json=events(1))
    worker.flush()
    clock.now += 4000  # long past any backoff
    worker.flush()
    out = client.post("/transactions/j0/judge").json()  # not even by hand
    assert len(fake.bodies) == 1
    assert out["status"] == "waiting" and "402" in out["detail"]
    clock.day = clock.day.replace(day=22)  # a new UTC day: asking resumes
    assert client.post("/transactions/j0/judge").json()["status"] == "judged"

    # a 429 with nothing left is the daily limit; a 429 with requests left only backs off
    limited = FakeClient([LLMError(429, "Rate limit exceeded")], used=49)
    worker = make(limited, clock=clock, today=lambda: clock.day, reserve=0)
    client.post("/transactions/batch", json=events(1, start=5))
    worker.flush()
    assert "daily" in (worker.status().stopped or "")
    busy = FakeClient([LLMError(429, "Rate limit exceeded")])
    worker = make(busy, clock=clock, today=lambda: clock.day)
    client.post("/transactions/batch", json=events(1, start=8))
    worker.flush()
    assert "backing off" in (worker.status().stopped or "")


def test_ask_now_is_a_persons_click_and_skips_the_backoff(client: TestClient, setup):
    make, _ = setup
    clock = Clock()
    fake = FakeClient([timeout(), timeout(), "echo"])
    worker = make(fake, clock=clock, today=lambda: clock.day)
    client.post("/transactions/batch", json=events(1))
    worker.flush()
    clock.now += 61
    worker.flush()  # the second automatic attempt: given up
    assert len(fake.bodies) == 2
    out = client.post("/transactions/j0/judge").json()  # during the backoff, by hand
    assert out["status"] == "judged" and len(fake.bodies) == 3


def test_the_receipt_says_whether_a_judge_can_be_asked(client: TestClient, setup):
    """A transaction scored by a config version without a judge (October's) waits for a
    person; the receipt says so, and the UI shows no Ask button for it."""
    make, _ = setup
    make(FakeClient(["echo"]))
    october = events(1, start=40)
    october[0]["timestamp"] = "2026-10-12T10:00:00+00:00"
    client.post("/transactions/batch", json=events(1) + october)
    assert receipt(client, "j0")["judge_available"] is True
    assert receipt(client, "j0")["p_wrong"] == 0.5  # the leaning, for the receipt's words
    r = receipt(client, "j40")
    assert r["status"] == "needs_review" and r["judge_available"] is False


def test_the_review_queue_counts_what_only_a_person_can_settle(client: TestClient, setup):
    make, _ = setup
    make(FakeClient(["echo"]))
    october = events(2, start=40)
    for e in october:
        e["timestamp"] = "2026-10-12T10:00:00+00:00"
    client.post("/transactions/batch", json=events(1) + october)
    q = client.get("/review?industry=chatbot&from=2026-10-01&to=2026-11-30").json()
    assert q["total"] == 3 and q["without_judge"] == 2  # October's version has no judge
    reasons = {i["transaction_id"]: i["reason"] for i in q["items"]}
    assert reasons["j40"].endswith("has no judge, so it waits for a person")
    assert reasons["j0"].endswith("the judge has not answered it yet")


def test_a_transaction_closed_by_the_idle_timeout_joins_live_judging(client: TestClient, setup, db):
    from datetime import UTC, datetime, timedelta

    from roi_api.services.scoring import sweep_idle
    from tests.conftest import ROOT, latest_version

    make, _ = setup
    # a version whose rules leave an idle close to the classifier (the shipped ones call it
    # no answer first; a config added from YAML need not)
    live = latest_version("chatbot")
    text = (ROOT / "configs" / "chatbot" / f"v{live}.yaml").read_text()
    text = text.replace(f"version: {live}", f"version: {live + 1}", 1).replace(
        ", {field: idle_closed, op: eq, value: true}", ""
    )
    assert "idle_closed" not in text
    assert client.post("/configs", json={"name": "chatbot", "yaml": text}).status_code == 201
    published = client.post("/configs/chatbot/publish", json={"version": live + 1})
    assert published.status_code == 200, published.text
    fake = FakeClient(["echo"])
    worker = make(fake)
    quiet = events(1)
    del quiet[0]["signals"]["status"]  # never completed: it closes when it goes quiet
    quiet[0]["timestamp"] = (datetime.now(UTC) - timedelta(minutes=1)).isoformat()
    client.post("/transactions/batch", json=quiet)
    assert receipt(client, "j0")["status"] == "open"
    worker.flush()
    assert fake.bodies == []  # open: nothing to judge yet
    assert sweep_idle(db, now=datetime.fromisoformat(quiet[0]["timestamp"]) + timedelta(days=1))
    assert receipt(client, "j0")["status"] == "needs_review"
    worker.flush()
    assert len(fake.bodies) == 1
    assert receipt(client, "j0")["method"] == "judge"


def test_the_receipt_traces_the_decision_rule_classifier_judge_person(
    client: TestClient, setup, monkeypatch
):
    from roi_api.services import ml

    make, _ = setup
    monkeypatch.setattr(
        ml,
        "classifier_eval",
        lambda industry: {
            "version": None,  # Unsure stamps no model
            "lo": 0.07,
            "hi": 0.72,
            "expected_wrong_share": 0.045,
            "automatic_wrong": False,
        },
    )
    worker = make(FakeClient(["echo"]))
    client.post("/transactions/batch", json=events(1))
    r = receipt(client, "j0")
    t = r["trail"]
    assert (t["rule_decided"], t["hands_over"]) == (False, True)  # bot_answered verifies
    c = t["classifier"]
    assert (c["p_wrong"], c["lo"], c["hi"], c["share"]) == (0.5, 0.07, 0.72, 0.045)
    assert (c["decided"], c["leans"], c["automatic_wrong"], c["thresholds_known"]) == (
        False,
        "wrong",
        False,
        True,
    )
    assert t["judge"] is None and t["waiting_for"] == "judge_or_person"
    # what was asked and what came back, by the config's field names
    ex = r["exchange"]
    assert (ex["request_field"], ex["reply_field"]) == ("turns", "response_text")
    assert ex["request"] == "where is order 0"
    assert ex["reply"] == "Your password was reset for account 0."

    worker.flush()
    t = receipt(client, "j0")["trail"]
    j = t["judge"]
    assert (j["label"], j["agreed"], j["live"], j["reason"]) == ("wrong", True, True, "fine")
    assert j["model"].endswith(":free") and j["at"] and t["waiting_for"] is None
    assert t["classifier"]["leans"] == "wrong"
    # the judge's own cost is a line on the receipt, free models at zero
    (line,) = [ln for ln in receipt(client, "j0")["cost_lines"] if ln["driver"] == "judge"]
    assert line["amount"] == 0 and line["units"] > 0

    assert (
        client.post(
            "/review/j0", json={"outcome": "success", "author": "asha", "reason": "it helped"}
        ).status_code
        == 200
    )
    t = receipt(client, "j0")["trail"]
    assert t["person"]["label"] == "success" and t["person"]["author"] == "asha"
    assert t["judge"]["agreed"] is True  # the judge's own result agreed; a person overrode


def test_a_rule_that_decides_alone_is_the_whole_trail(client: TestClient):
    e = events(1)[0]
    e["signals"] = {"status": "completed", "http_status": 503, "turns": ["hello"]}
    client.post("/transactions/batch", json=[e])
    r = receipt(client, "j0")
    assert r["method"] == "rule"
    t = r["trail"]
    assert (t["rule_decided"], t["hands_over"], t["classifier"], t["judge"]) == (
        True,
        False,
        None,
        None,
    )


class NoNetwork(FakeClient):
    """OpenRouter cannot be reached: /key fails like a DNS error."""

    def __init__(self) -> None:
        super().__init__(["echo"])
        self.reads = 0

    def get(self, path: str):
        self.reads += 1
        raise LLMError(0, "no answer from the judge: Temporary failure in name resolution")


def test_an_unreadable_allowance_is_cached_said_and_blocks_asking(
    client: TestClient, setup, caplog
):
    make, _ = setup
    clock = Clock()
    offline = NoNetwork()
    worker = make(offline, clock=clock, today=lambda: clock.day)
    client.post("/transactions/batch", json=events(1))
    with caplog.at_level(logging.WARNING):
        first = client.get("/judge/status").json()
        second = client.get("/judge/status").json()
    assert offline.reads == 1  # one slow read per minute, not one per page
    for s in (first, second):
        assert s["remaining"] is None
        assert (
            s["stopped"] == s["ask_blocked"] == "can't reach OpenRouter to read today's allowance"
        )
    assert caplog.text.count("can't reach OpenRouter") == 1  # logged once per minute
    out = client.post("/transactions/j0/judge").json()  # Ask now: blocked, nothing sent
    assert out["status"] == "waiting" and "can't reach OpenRouter" in out["detail"]
    worker.flush()
    assert offline.bodies == [] and offline.reads == 1
    clock.now += 61  # after the minute it is read again
    client.get("/judge/status")
    assert offline.reads == 2


def test_the_queue_expires_after_half_an_hour_and_never_crosses_into_a_new_day(
    client: TestClient, setup
):
    """Sunday's leftovers went out at 08:02 on Monday, as soon as the allowance came
    back: now items expire, and a new UTC day empties the queue."""
    make, _ = setup
    clock = Clock()
    near = FakeClient(["echo", "echo"], used=47)  # at the reserve: items stay queued
    worker = make(near, clock=clock, today=lambda: clock.day)
    client.post("/transactions/batch", json=events(2))
    worker.flush()
    status = client.get("/judge/status").json()
    assert status["pending"] == 2 and status["oldest_pending_s"] == 0
    clock.now += 600
    assert client.get("/judge/status").json()["oldest_pending_s"] == 600

    near.used = 0  # the allowance is back, but the day changed: nothing is sent
    clock.day = clock.day.replace(day=22)
    worker.flush()
    assert near.bodies == [] and client.get("/judge/status").json()["pending"] == 0

    worker = make(FakeClient(["echo"], used=47), clock=clock, today=lambda: clock.day)
    client.post("/transactions/batch", json=events(1, start=20))
    worker.flush()
    assert client.get("/judge/status").json()["pending"] == 1
    clock.now += 1801  # waited over 30 minutes: left for the batch run or a person
    worker.client.used = 0
    worker.flush()
    assert worker.client.bodies == []
    assert client.get("/judge/status").json()["pending"] == 0
    assert receipt(client, "j20")["status"] == "needs_review"


def test_the_review_queue_splits_what_it_holds_and_shows_both_opinions(client: TestClient, setup):
    make, _ = setup
    worker = make(FakeClient([lambda items: "success"]))  # the judge disagrees
    october = events(2, start=40)
    for e in october:
        e["timestamp"] = "2026-10-12T10:00:00+00:00"
    client.post("/transactions/batch", json=events(1) + october)
    worker.flush()  # j0: the judge reads success where the classifier leaned wrong
    client.post("/transactions/batch", json=events(1, start=5))  # not read yet
    q = client.get("/review?industry=chatbot&from=2026-10-01&to=2026-11-30").json()
    assert (q["total"], q["judge_disagreed"], q["not_read"], q["without_judge"]) == (4, 1, 1, 2)
    row = next(i for i in q["items"] if i["transaction_id"] == "j0")
    assert (row["method"], row["outcome"], row["classifier_leaned"], row["p_wrong"]) == (
        "judge",
        "success",
        "wrong",
        0.5,
    )


class Guarded:
    """The guard blocked the call: below the success line only because of behaviour."""

    def predict(self, text: str, ctx: Any) -> Prediction:
        from roi_engine.models import Guard

        return Prediction(
            Outcome.SUCCESS,
            0.77,
            "the classifier puts the chance the reply is wrong at 0.07, but behaviour "
            "pulled it across; the text alone reads it as a success (0.77), so it leans that way",
            decided=False,
            p_wrong=0.07,
            guard=Guard("success", 0.0723, 0.55, 0.23, "success", 0.77),
        )


def test_the_receipt_carries_the_guard_when_it_blocked_a_call(client: TestClient, monkeypatch):
    monkeypatch.setattr(scoring, "classifier", lambda: Guarded())
    client.post("/transactions/batch", json=events(1))
    c = receipt(client, "j0")["trail"]["classifier"]
    assert c["guard"] == {
        "crossed": "success",
        "line": 0.0723,
        "text_p": 0.55,
        "text_prime": 0.23,
        "leans": "success",
        "text_side": 0.77,
    }
    assert c["decided"] is False and c["leans"] == "success"


def test_the_key_count_lag_is_taken_off_so_the_reserve_holds(client: TestClient, setup):
    """OpenRouter's /key ran about 6 requests behind: with the lag taken off, the worker
    stops at the real reserve, not 6 requests past it."""
    make, _ = setup
    fake = FakeClient(["echo", "echo"], used=41)  # /key says 9 left; really about 3
    worker = make(fake, key_lag=6)
    client.post("/transactions/batch", json=events(1))
    worker.flush()
    assert fake.bodies == []  # the real reserve
    status = client.get("/judge/status").json()
    assert (status["remaining"], status["key_remaining"], status["key_lag"]) == (3, 9, 6)
    assert "reserve" in status["stopped"]


def test_the_receipt_reads_behaviour_through_the_configs_signal_names(client: TestClient):
    e = events(1)[0]
    e["signals"]["rephrased"] = True
    client.post("/transactions/batch", json=[e])
    b = receipt(client, "j0")["behaviour"]
    assert b.get("rephrased") is True  # chatbot maps rephrased to its `rephrased` signal
