"""The weekly summary with a fake model: figures from the API, formatted as the dashboard
writes them; a paragraph is kept only if every number in it is one of those figures;
at most the cap of requests, never below the reserve, free models only; a week written
is never asked again; Overview reads the latest from GET /insights/weekly."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from roi_api.services import weekly
from roi_api.services.llm import LLMError, PaidModelError, Response
from roi_api.settings import get_settings

FREE = ["vendor/writer:free"]


class Model:
    """A fake model: answers /key from a running count, and each POST from a script of
    paragraphs (a callable gets the figures it was given; an LLMError is raised)."""

    def __init__(self, script: list[Any], *, used: int = 0) -> None:
        self.script, self.used = list(script), used
        self.bodies: list[dict[str, Any]] = []

    def get(self, path: str) -> Response:
        assert path == "/key"
        data = {"used": self.used, "limit": 50, "remaining": 50 - self.used}
        return Response(200, {"data": {"free_model_daily_requests": data}})

    def post(self, path: str, body: dict[str, Any]) -> Response:
        self.bodies.append(body)
        self.used += 1
        step = self.script.pop(0)
        if isinstance(step, LLMError):
            raise step
        given = json.loads(body["messages"][1]["content"].split("figures:\n", 1)[1])
        text = step(given) if callable(step) else step
        content = json.dumps({"paragraph": text})
        return Response(
            200,
            {"model": body["models"][0], "choices": [{"message": {"content": content}}]},
        )


def facts(industry: str = "alpha", net: str = "₹37,565") -> weekly.Facts:
    return weekly.Facts(
        industry=industry,
        label="Alpha ops",
        week_from="2026-12-07",
        week_to="2026-12-13",
        figures={
            "week": "7 to 13 December",
            "transactions": "2,686",
            "net_return": net,
            "roi": "92.4%",
            "cost_to_serve": "₹40,662",
            "penalties": "₹48,535",
        },
        words={},
    )


def faithful(g: dict[str, str]) -> str:
    return (
        f"{g['industry']} made {g['net_return']} of net return in the week of {g['week']}, "
        f"a {g['roi']} ROI on {g['cost_to_serve']} over {g['transactions']} transactions."
    )


def test_figures_are_formatted_as_the_dashboard_writes_them():
    assert weekly.money(162345.4, "INR", "en-IN") == "₹1,62,345"
    assert weekly.money(-1469.9, "INR", "en-IN") == "\u2212₹1,470"
    assert weekly.money(4512.2, "USD", "en-US") == "$4,512"
    assert weekly.pct(0.92384) == "92.4%" and weekly.pct(-0.199) == "\u221219.9%"
    # the latest complete week, Monday to Sunday, on or before the last day of data
    assert weekly.latest_week(date(2026, 12, 15)) == (date(2026, 12, 7), date(2026, 12, 13))
    assert weekly.latest_week(date(2026, 12, 13)) == (date(2026, 12, 7), date(2026, 12, 13))


def test_a_paragraph_is_kept_only_if_every_number_is_a_given_figure():
    f = facts()
    assert weekly.unknown_numbers(faithful({"industry": "Alpha ops", **f.figures}), f) == []
    assert weekly.unknown_numbers("Net return was ₹37,600, about 92% ROI.", f) == [
        "92%",
        "₹37600",
    ]
    assert weekly.unknown_numbers(weekly.deterministic(f), f) == []  # the template's own


def test_the_check_keeps_the_sign_the_unit_and_the_direction():
    f = facts(net="\u2212₹1,469")
    f.figures["net_change"] = "6.1%"
    f.words["net_direction"] = "up"
    # a loss written as a gain
    assert weekly.unknown_numbers("Alpha ops made ₹1,469 of net return.", f) == ["₹1469"]
    assert weekly.unknown_numbers("Alpha ops lost \u2212₹1,469 of net return.", f) == []
    # a percentage written as a plain number, and a ROI as a plain number
    assert weekly.unknown_numbers("Net return rose 6.1 on the week before.", f) == ["6.1"]
    assert weekly.unknown_numbers("ROI was 92.4 this week.", f) == ["92.4"]
    # the right figure, the wrong direction
    assert weekly.wrong_direction("Net return fell 6.1% on the week before.", f)
    assert weekly.wrong_direction("Net return moved 6.1% on the week before.", f)
    assert not weekly.wrong_direction("Net return rose 6.1% on the week before.", f)
    # the other ways a model says it: "a 6.1% rise" is right, not a reason to fall back
    for said in ("a 6.1% rise", "it gained 6.1%", "it grew 6.1%", "6.1% growth", "it climbed 6.1%"):
        assert not weekly.wrong_direction(f"Net return showed {said} on the week before.", f)
    for said in ("a 6.1% drop", "it dropped 6.1%", "a 6.1% decline", "it slipped 6.1%"):
        assert weekly.wrong_direction(f"Net return showed {said} on the week before.", f)
    assert not weekly.wrong_direction(weekly.deterministic(f), f)
    # each case falls back to the template
    for bad in (
        "Alpha ops made ₹1,469 of net return.",
        "Net return rose 6.1 on the week before.",
        "Net return was down 6.1% on the week before.",
    ):
        run = weekly.summarise([f], Model([bad]), FREE, {})
        e = run.entries[f.key()]
        assert e.written_by == "figures" and e.note == weekly.CHECK_FAILED, bad


def test_the_model_writes_from_the_figures_and_a_made_up_number_falls_back():
    model = Model([faithful, "Net return was about ₹38,000 this week."])
    slept: list[float] = []
    run = weekly.summarise(
        [facts("alpha"), facts("beta", net="₹12,000")], model, FREE, {}, sleep=slept.append
    )
    assert run.asked == 2 and slept == [20.0]  # one request each, 20 s apart
    alpha, beta = (
        run.entries[facts(n, net=v).key()] for n, v in (("alpha", "₹37,565"), ("beta", "₹12,000"))
    )
    assert (alpha.written_by, alpha.model) == ("model", "vendor/writer:free")
    assert "₹37,565" in alpha.text
    assert (beta.written_by, beta.model, beta.note) == ("figures", None, weekly.CHECK_FAILED)
    assert beta.text == weekly.deterministic(facts("beta", net="₹12,000"))
    # a week already written, or written and rejected, is never asked again
    again = weekly.summarise(
        [facts("alpha"), facts("beta", net="₹12,000")], model, FREE, run.entries
    )
    assert again.asked == 0 and len(model.bodies) == 2


def test_the_cap_the_reserve_and_free_models_only():
    capped = Model([faithful, faithful])
    run = weekly.summarise(
        [facts("alpha"), facts("beta", net="₹1")],
        capped,
        FREE,
        {},
        max_requests=1,
        sleep=lambda s: None,
    )
    assert run.asked == 1 and "cap" in (run.stopped or "")
    left = run.entries[facts("beta", net="₹1").key()]
    assert left.written_by == "figures" and "cap" in (left.note or "")
    # a later run asks what the cap left over, and nothing else
    later = weekly.summarise(
        [facts("alpha"), facts("beta", net="₹1")], capped, FREE, run.entries, sleep=lambda s: None
    )
    assert later.asked == 1

    near = Model([faithful], used=47)  # 3 left: the reserve
    run = weekly.summarise([facts()], near, FREE, {})
    assert near.bodies == [] and "reserve" in (run.stopped or "")

    with pytest.raises(PaidModelError):
        weekly.summarise([facts()], Model([faithful]), ["vendor/paid-model"], {})


def test_a_failed_request_keeps_the_template_and_is_asked_again_later():
    model = Model([LLMError(0, "timed out"), faithful])
    run = weekly.summarise([facts()], model, FREE, {})
    e = run.entries[facts().key()]
    assert e.written_by == "figures" and "did not answer" in (e.note or "")
    again = weekly.summarise([facts()], model, FREE, run.entries)
    assert again.asked == 1 and again.entries[facts().key()].written_by == "model"


def events() -> list[dict[str, Any]]:
    out = []
    for i, day in enumerate(["2026-11-30", "2026-12-02", "2026-12-08", "2026-12-15"]):
        out.append(
            {
                "event_id": f"wk{i}",
                "transaction_id": f"wk{i}",
                "industry": "chatbot",
                "transaction_type": "order_tracking",
                "channel": "web_chat",
                "timestamp": f"{day}T10:00:00+00:00",
                "signals": {"status": "completed", "http_status": 503},
            }
        )
    return out


def test_figures_come_from_the_api_and_overview_reads_the_latest(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    client.post("/transactions/batch", json=events())

    def fetch(path: str) -> Any:
        r = client.get(path)
        assert r.status_code == 200, (path, r.text)
        return r.json()

    f = weekly.gather(fetch, "chatbot", "Support chatbot", "INR", "en-IN")
    assert f is not None and (f.week_from, f.week_to) == ("2026-12-07", "2026-12-13")
    assert f.figures["week"] == "7 to 13 December" and f.figures["transactions"] == "1"
    assert f.words["net_direction"] in ("up", "down") and "net_change" in f.figures

    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        assert client.get("/insights/weekly?industry=chatbot").json() is None  # not run yet

        def short(g: dict[str, str]) -> str:
            return f"{g['industry']} made {g['net_return']} of net return in {g['week']}."

        run = weekly.summarise(
            [f], Model([short]), FREE, {}, now=lambda: datetime(2026, 12, 22, tzinfo=UTC)
        )
        weekly.write(tmp_path / weekly.CACHE_NAME, run.entries)
        out = client.get("/insights/weekly?industry=chatbot").json()
        assert out["written_by"] == "model" and out["model"] == "vendor/writer:free"
        assert out["week_to"] == "2026-12-13" and "Support chatbot" in out["text"]
    finally:
        get_settings.cache_clear()
