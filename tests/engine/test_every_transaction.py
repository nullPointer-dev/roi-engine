"""Every transaction gets a result: an outcome, a cost and an ROI, even if provisional."""

from __future__ import annotations

from datetime import timedelta

from hypothesis import given, settings
from hypothesis import strategies as st

from roi_engine import Method, score_report
from tests.conftest import BASIC, T0, config_from_yaml

CFG = config_from_yaml(
    BASIC.replace("transaction_types: [ask, buy]", "transaction_types: [ask, buy]\nchannels: [web]")
)

signal_values = st.one_of(st.none(), st.booleans(), st.integers(-5, 600), st.text(max_size=5))
signals = st.dictionaries(
    st.sampled_from(["calls", "ok", "http_status", "status", "other"]), signal_values, max_size=4
)
events = st.lists(
    st.fixed_dictionaries(
        {
            "txn": st.sampled_from([f"t{i}" for i in range(8)]),
            "event_id": st.sampled_from([f"e{i}" for i in range(30)]),
            "offset": st.integers(0, 120),
            "ttype": st.sampled_from(["ask", "buy", "unknown"]),
            "channel": st.sampled_from([None, "web", "elsewhere"]),
            "signals": signals,
        }
    ),
    max_size=40,
)


@settings(max_examples=150, deadline=None)
@given(events, st.integers(0, 200))
def test_every_transaction_gets_a_result(evs, now_offset):
    raw = [
        {
            "event_id": e["event_id"],
            "transaction_id": e["txn"],
            "industry": "test_industry",
            "transaction_type": e["ttype"],
            "channel": e["channel"],
            "timestamp": (T0 + timedelta(minutes=e["offset"])).isoformat(),
            "signals": e["signals"],
        }
        for e in evs
    ]
    report = score_report(raw, CFG, now=T0 + timedelta(minutes=now_offset))
    unique = {}
    for e in raw:
        unique.setdefault(e["event_id"], e)
    transactions = {e["transaction_id"] for e in unique.values()}
    assert len(report.results) == len(transactions)
    assert report.duplicates_ignored == len(raw) - len(unique)
    for r in report.results:
        assert r.outcome is not None and r.status is not None
        assert r.cost_to_serve >= 0
        assert r.net_value == r.outcome_value - r.cost_to_serve
        assert (r.roi is None) == (r.cost_to_serve == 0)
        if r.method is Method.FALLBACK:
            assert r.status.value in ("needs_review", "open")
