"""The money strip's bands: nice widths with 0 always an edge, open ends, totals that add
up to the summary, and the route not captured by /transactions/{transaction_id}."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from roi_api.services.bands import Item, bands, nice_width


def test_widths_are_nice_and_zero_is_an_edge():
    assert nice_width(480, 44) == 20  # 480 / 10 = 48 bands is too many; 20 gives 24
    assert nice_width(100, 44) == 2.5
    assert nice_width(9, 44) == 0.25
    items = [Item(v, "success" if v >= 0 else "looped", 1.0) for v in (-37.5, -12.0, 3.0, 61.0)]
    out = bands(items, max_bands=10)
    edges = [b["lo"] for b in out["bands"]] + [out["bands"][-1]["hi"]]
    assert 0 in edges
    assert all(abs(e / out["width"] - round(e / out["width"])) < 1e-9 for e in edges)
    assert sum(b["count"] for b in out["bands"]) == 4
    assert sum(b["net"] for b in out["bands"]) == pytest.approx(sum(i.net for i in items))


def test_values_beyond_the_range_fold_into_open_end_bands():
    items = [Item(float(v), "success", 1.0) for v in range(200)] + [
        Item(-5000.0, "looped", 1.0),
        Item(9000.0, "success", 1.0),
    ]
    out = bands(items, max_bands=20)
    assert out["bands"][0]["open_low"] and out["bands"][-1]["open_high"]
    assert out["bands"][0]["by_outcome"]["looped"] == {"count": 1, "net": -5000.0}
    assert sum(b["count"] for b in out["bands"]) == len(items)
    assert (out["made"]["count"], out["lost"]["count"]) == (201, 1)
    assert out["leak"] == {"outcome": "looped", "net": -5000.0, "share": 1.0}


def test_an_empty_result_has_no_bands():
    out = bands([])
    assert out["bands"] == [] and out["roi"] is None and out["leak"] is None


def ev(i: int, **signals: Any) -> dict[str, Any]:
    return {
        "event_id": f"b{i}",
        "transaction_id": f"b{i}",
        "industry": "ecommerce",
        "transaction_type": "add_to_cart",
        "channel": "web",
        "timestamp": f"2026-11-{3 + i:02d}T10:00:00+00:00",
        "signals": {"status": "completed", "compute_ms": 200, **signals},
    }


@pytest.fixture
def seeded(client: TestClient) -> TestClient:
    events = [
        ev(0, cart_updated=True, cart_value=60),
        ev(1, cart_updated=True, cart_value=900),
        ev(2, item_mismatch=True),
        ev(3, http_status=503),
        ev(4, abandoned=True),
        ev(5, cart_updated=True, cart_value=40),
    ]
    assert client.post("/transactions/batch", json=events).status_code == 202
    return client


WINDOW = {"industry": "ecommerce", "from": "2026-11-01", "to": "2026-11-30"}


def test_band_nets_add_up_to_the_summary_and_counts_to_the_closed_total(seeded: TestClient):
    out = seeded.get("/transactions/bands", params=WINDOW).json()
    summary = seeded.get("/roi/summary", params=WINDOW).json()["total"]
    assert sum(b["net"] for b in out["bands"]) == pytest.approx(summary["net"])
    assert sum(b["count"] for b in out["bands"]) == summary["count"] == 6
    assert out["currency"] == "USD" and out["net"] == pytest.approx(summary["net"])
    assert out["roi"] == pytest.approx(summary["roi"])
    assert out["made"]["count"] + out["lost"]["count"] == 6
    assert out["leak"]["net"] < 0 and out["p1"] <= out["p99"]
    los = [b["lo"] for b in out["bands"]] + [out["bands"][-1]["hi"]]
    assert 0 in los


def test_the_route_is_not_captured_by_a_transaction_id_and_net_bounds_filter_the_list(
    seeded: TestClient,
):
    r = seeded.get("/transactions/bands", params=WINDOW)
    assert r.status_code == 200 and "bands" in r.json()
    listed = seeded.get("/transactions", params=WINDOW).json()["items"]
    losses = seeded.get("/transactions", params={**WINDOW, "net_max": 0}).json()["items"]
    gains = seeded.get("/transactions", params={**WINDOW, "net_min": 0}).json()["items"]
    assert losses and all(t["net_value"] < 0 for t in losses)
    assert gains and all(t["net_value"] >= 0 for t in gains)
    assert len(losses) + len(gains) == len(listed)
    empty = seeded.get("/transactions/bands", params={**WINDOW, "journey": "none"}).json()
    assert empty["bands"] == []
