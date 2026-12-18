"""The stories planted in the shipped configs' demo data (SPEC section 15).

Each industry is generated at a small scale and scored by the engine, with bills
for completed months, exactly as `roi seed` does. These tests pin the stories so
a config tweak cannot silently break the demo.
"""

from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
from functools import cache
from zoneinfo import ZoneInfo

import pytest

from roi_api.settings import DEFAULT_DEMO_END_DATE
from roi_engine import Outcome, group, load_dir, resolve, team_totals, total
from roi_engine.aggregate import bucket
from roi_engine.loops.embedding import EmbeddingSimilarity, load_similarity, onnx_encoder
from roi_engine.ml.model import load as load_model
from roi_engine.models import Result, Status
from roi_engine.pipeline import score_batch
from roi_engine.simulate import completed_periods, day_end, plan_actuals, simulate
from tests.conftest import ROOT, latest_version

IST = ZoneInfo("Asia/Kolkata")


def _similarity():  # type: ignore[no-untyped-def]
    """MiniLM embeddings as the seed uses them (the tests' EMBEDDINGS=off is for speed
    elsewhere; the stories depend on the classifier, which reads embeddings)."""
    try:
        return EmbeddingSimilarity(onnx_encoder())
    except Exception:  # no model available: difflib, and the classifier abstains
        return load_similarity()


SIMILARITY = _similarity()
CLASSIFIER = load_model(ROOT / "models", getattr(SIMILARITY, "vectors", None))
LAST_DAY = date.fromisoformat(DEFAULT_DEMO_END_DATE)  # the window `roi seed` uses


@cache
def scored(industry: str, scale: float) -> tuple[Result, ...]:
    source = load_dir(ROOT / "configs")
    versions = [resolve(industry, v, source) for v in source.versions(industry)]
    latest = max(versions, key=lambda v: v.version)
    end = day_end(LAST_DAY, latest.config.timezone)
    generated = simulate(industry, latest.config, end=end, days=90, scale=scale)
    # Scored like the dashboard: with the trained classifier (models/), so wrong
    # answers are caught as they are in the demo.
    first = score_batch(
        generated.events,
        {industry: versions},
        now=end,
        classifier=CLASSIFIER,
        similarity=SIMILARITY,
    )
    periods = completed_periods(LAST_DAY - timedelta(days=89), LAST_DAY)
    bills = plan_actuals(first.results, latest.config, periods=periods, scale=scale)
    return tuple(
        score_batch(
            generated.events,
            {industry: versions},
            now=end,
            actuals={industry: bills},
            classifier=CLASSIFIER,
            similarity=SIMILARITY,
        ).results
    )


def november(results) -> list[Result]:
    return [r for r in results if r.ts.astimezone(IST).strftime("%Y-%m") == "2026-11"]


def test_every_shipped_industry_has_demo_data():
    source = load_dir(ROOT / "configs")
    industries = source.industries()
    assert len(industries) >= 6
    for name in industries:
        latest = max(source.versions(name))
        assert resolve(name, latest, source).config.simulation is not None, name


def test_chatbot_refunds_loop_and_ai_then_a_person_is_best():
    nov = november(scored("chatbot", 0.1))
    refunds = [r for r in nov if r.journey == "refunds"]
    assert len(refunds) > 0.25 * len(nov)  # high volume
    assert total(refunds).net < 0  # and still net-negative
    loop_rate = sum(r.outcome is Outcome.LOOPED for r in refunds) / len(refunds)
    assert loop_rate > 2 * sum(
        r.outcome is Outcome.LOOPED for r in nov if r.journey != "refunds"
    ) / len(nov)
    modes = {k[0]: v for k, v in group(refunds, ["handling_mode"]).items()}
    assert modes["ai_then_human"].net_per_transaction > modes["ai_only"].net_per_transaction


def test_chatbot_support_teams_lose_and_ai_teams_win():
    teams = team_totals(november(scored("chatbot", 0.1)), "cost_share")
    assert teams["support_l1"].roi < 0 and teams["support_l2"].roi < 0
    assert teams["ai_platform"].roi > 1 and teams["platform"].roi > 1
    support_cost = teams["support_l1"].cost + teams["support_l2"].cost
    assert support_cost > 0.5 * sum(t.cost for t in teams.values())  # most of the cost
    assert total(november(scored("chatbot", 0.1))).roi > 0.5


def test_chatbot_errored_spike_on_22_november():
    errors = Counter(
        r.ts.astimezone(IST).date() for r in scored("chatbot", 0.1) if r.outcome is Outcome.ERRORED
    )
    assert max(errors, key=errors.get) == date(2026, 11, 22)


def test_insurance_ai_is_cheaper_per_success_but_wrong_approvals_hurt():
    nov = november(scored("insurance_claims", 0.5))
    modes = {k[0]: v for k, v in group(nov, ["handling_mode"]).items()}
    assert modes["ai_then_human"].cost_per_success < 0.6 * modes["human_only"].cost_per_success
    wrong = [r for r in nov if r.custom_label == "wrong_approval"]
    assert wrong and sum(r.outcome_value for r in wrong) / len(wrong) < -10_000
    ai_wrong = sum(
        r.custom_label == "wrong_approval" for r in nov if r.handling_mode == "ai_then_human"
    )
    human_wrong = sum(
        r.custom_label == "wrong_approval" for r in nov if r.handling_mode == "human_only"
    )
    assert ai_wrong / modes["ai_then_human"].count > human_wrong / modes["human_only"].count
    assert any(r.custom_label == "sent_back" and r.signals["step_repeats"] >= 2 for r in nov)


def test_hospital_no_answer_spike_week():
    results = scored("hospital_admin", 0.5)
    week = lambda r: bucket(r.ts, "week", "Asia/Kolkata")
    calls = Counter(week(r) for r in results)
    unanswered = Counter(week(r) for r in results if r.outcome is Outcome.NO_ANSWER)
    shares = {w: unanswered[w] / n for w, n in calls.items() if n > 20}
    assert max(shares, key=shares.get) == "2026-11-09"
    others = [v for w, v in shares.items() if w != "2026-11-09"]
    assert shares["2026-11-09"] > 2 * (sum(others) / len(others))


def test_ecommerce_uses_the_statements_numbers():
    # At the demo's own scale (docker compose seeds at 0.25): what the dashboard shows.
    nov = november(scored("ecommerce", 0.25))
    carts = [
        r
        for r in nov
        if r.transaction_type == "add_to_cart"
        and r.outcome is Outcome.SUCCESS
        and r.status is not Status.OPEN
    ]
    assert total(carts).cost / len(carts) == pytest.approx(1.0, abs=0.03)  # $1.00 to serve
    assert {r.outcome_value for r in nov if r.outcome is Outcome.WRONG} == {-5.0}
    assert {r.outcome_value for r in nov if r.outcome is Outcome.LOOPED} <= {-10.0, -15.0}
    assert all(
        r.config_version == latest_version("ecommerce") for r in nov
    )  # the latest version re-prices the earlier versions' transactions
