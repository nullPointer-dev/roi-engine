from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient


def ev(txn: str, day: datetime, **signals) -> dict:
    return {
        "event_id": f"{txn}-1",
        "transaction_id": txn,
        "industry": "chatbot",
        "transaction_type": signals.pop("ttype", "refund_status"),
        "channel": signals.pop("channel", "web_chat"),
        "timestamp": day.isoformat(),
        "signals": {"status": "completed", "ai_turns": 1, "compute_ms": 400, **signals},
    }


def test_insights_price_the_configs_fixes_and_flag_a_bad_day(client: TestClient):
    start = datetime(2026, 11, 1, 6, tzinfo=UTC)
    events = []
    for d in range(20):
        day = start + timedelta(days=d)
        events += [ev(f"ok{d}-{i}", day, response_text="Your refund was issued") for i in range(3)]
        events.append(ev(f"agent{d}", day, escalated=True, resolved=True, l1_minutes=2, ai_turns=1))
        loops = 6 if d == 17 else 1  # 18 November: a burst of loops
        events += [
            ev(f"loop{d}-{i}", day, turns=["where is it", "where is it", "where is it"])
            for i in range(loops)
        ]
    assert client.post("/transactions/batch", json=events).status_code == 202
    out = client.get(
        "/insights", params={"industry": "chatbot", "from": "2026-11-01", "to": "2026-11-30"}
    ).json()
    handoff = next(s for s in out["scenarios"] if s["id"] == "refund_handoff")
    # in words, from the config's labels: "...transactions in the Refunds journey repeat a
    # step twice or more", not "journey = refunds" and "step_repeats >= 2"
    assert handoff["segment"] == "in the Refunds journey"
    assert handoff["trigger"] == "repeat a step twice or more"
    assert handoff["segment_filters"] == {"journey": "refunds"}
    assert handoff["triggered"] == 25 and handoff["saving"] > 0
    assert handoff["assumed"] == {"handling_mode": "ai_then_human"}
    bad = [a for a in out["anomalies"] if a["day"] == "2026-11-18"]
    assert bad and {a["metric"] for a in bad} >= {"net"}
    assert next(a for a in bad if a["metric"] == "net")["cause"] == "looped"
    assert client.get("/insights", params={"industry": "nobody"}).status_code == 404
