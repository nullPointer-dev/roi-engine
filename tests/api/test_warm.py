"""The start-up warm-up: the requests Overview and Compare make, for each industry's
default period (the latest month with its bills, else with data) and the month before;
/health reports when it is done and its slowest request (make demo-check waits for it)."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from roi_api.services import warm


def events() -> list[dict[str, Any]]:
    out = []
    for i, day in enumerate(["2026-10-12", "2026-11-03", "2026-11-20"]):
        out.append(
            {
                "event_id": f"w{i}",
                "transaction_id": f"w{i}",
                "industry": "chatbot",
                "transaction_type": "order_tracking",
                "channel": "web_chat",
                "timestamp": f"{day}T10:00:00+00:00",
                "signals": {"status": "completed", "ai_turns": 1, "turns": ["where is it"]},
            }
        )
    return out


def test_default_periods_follow_the_top_bar():
    dims = {"months": ["2026-09", "2026-10", "2026-11", "2026-12"]}
    billed = {"periods": [{"period": "2026-10", "actual": 5}, {"period": "2026-11", "actual": 7}]}
    assert warm.default_periods(dims, billed) == ["2026-10", "2026-11"]  # latest billed
    assert warm.default_periods(dims, {"periods": []}) == ["2026-11", "2026-12"]  # else data
    assert warm.default_periods({"months": ["2026-12"]}, {}) == ["2026-12"]
    assert warm.default_periods({"months": []}, {}) == []
    # a month is clipped to the data, as the top bar sends it
    assert warm._month_range("2026-12", "2026-09-17", "2026-12-15") == (
        "2026-12-01",
        "2026-12-15",
    )


def test_the_warm_up_asks_for_overview_and_compare_and_reports_the_slowest(client: TestClient):
    client.post("/transactions/batch", json=events())
    asked: list[str] = []

    def fetch(path: str) -> Any:
        asked.append(path)
        r = client.get(path)
        assert r.status_code == 200, (path, r.text)
        return r.json()

    ticks = iter(range(10_000))
    s = warm.warm(fetch, clock=lambda: float(next(ticks)))
    assert s.state == "done"
    chatbot = [p for p in asked if "industry=chatbot" in p and "from=" in p]
    for start, end in (("2026-10-12", "2026-10-31"), ("2026-11-01", "2026-11-20")):
        window = f"from={start}&to={end}"
        assert any(p.startswith("/roi/summary?") and window in p for p in chatbot)
        assert any(p.startswith("/insights?") and window in p for p in chatbot)
        assert any("group_by=journey%2Cchannel" in p and window in p for p in chatbot)
    assert s.requests == len(s.timings) > 0 and s.slowest is not None
    health = client.get("/health").json()["warm"]
    assert health["state"] == "done" and health["slowest"] == s.slowest
