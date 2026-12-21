"""The version timeline: each version's own summary and what it re-priced."""

from __future__ import annotations

from fastapi.testclient import TestClient

from roi_api.services.versions import FIRST, price_changes, summary


def by_version(client: TestClient, industry: str) -> dict[int, dict]:
    return {v["version"]: v for v in client.get(f"/configs/{industry}/versions").json()}


def test_chatbot_prices_changed_in_v1_to_v4_only(client: TestClient):
    vs = by_version(client, "chatbot")
    priced = sorted(n for n, v in vs.items() if v["price_changes"])
    assert priced == [1, 2, 3, 4]
    v4 = {c["what"]: c for c in vs[4]["price_changes"]}
    assert (v4["wrong"]["old"], v4["wrong"]["new"]) == (-250, -45)
    assert v4["refund_by_agent"]["old"] is None and v4["refund_by_agent"]["new"] == 62
    assert v4["refund_by_agent"]["rule"]["outcome"] == "resolved_by_agent"
    assert (v4["support_l1_payroll"]["old"], v4["support_l1_payroll"]["new"]) == (310000, 340000)
    assert v4["support_l1_payroll"]["kind"] == "pool"
    v2 = {c["what"]: c for c in vs[2]["price_changes"]}
    assert (v2["loop"]["old"], v2["loop"]["new"]) == (-60, -70)
    assert v2["_shared/llm_pricing"]["kind"] == "pricing"
    assert (v2["_shared/llm_pricing"]["old"], v2["_shared/llm_pricing"]["new"]) == ("v6", "v7")


def test_summary_is_the_first_sentence_of_the_versions_own_header(client: TestClient):
    vs = by_version(client, "chatbot")
    assert vs[3]["summary"].startswith("The loop penalty rises to 90")
    assert vs[4]["summary"].endswith("(-130 on voice).")  # one sentence, across the wrapped lines
    assert vs[1]["summary"] == "The first published version."


def test_summary_falls_back_without_a_header_line():
    assert summary("version: 1\n", 1, None) == FIRST
    assert (
        summary("# v2: older words.\nversion: 3\n", 3, "Rolled back to v2") == "Rolled back to v2"
    )
    assert summary("version: 2\n", 2, "loaded from configs/x/v2.yaml") is None


def test_price_changes_compare_rules_pools_and_drivers():
    a = {
        "value_rules": [
            {"id": "x", "outcome": "looped", "value": -10},
            {"id": "gone", "outcome": "wrong", "value": -1},
        ],
        "cost_pools": [{"name": "p", "estimate_monthly": 100}],
        "cost_drivers": [{"name": "d", "rate": 1.0}],
    }
    b = {
        "value_rules": [{"id": "x", "outcome": "looped", "value": -12}],
        "cost_pools": [{"name": "p", "estimate_monthly": 100}],
        "cost_drivers": [{"name": "d", "rate": 2.0}],
    }
    got = {(c.kind, c.what): (c.old, c.new) for c in price_changes(a, b)}
    assert got == {
        ("value_rule", "x"): (-10, -12),
        ("value_rule", "gone"): (-1, None),
        ("driver", "d"): (1.0, 2.0),
    }
    assert price_changes(b, b) == []


def test_detail_names_inherited_drivers(client: TestClient):
    live = max(by_version(client, "chatbot"))
    detail = client.get(f"/configs/chatbot/{live}").json()
    assert detail["inherited_drivers"] == ["llm_input", "llm_output"]
