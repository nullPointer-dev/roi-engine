"""make demo-check's wording: live judging is paused, with why, whenever it is stopped."""

from __future__ import annotations

import sys

from tests.conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))

from demo_check import live_state, requests_left


def test_live_judging_reads_paused_with_its_reason_when_stopped():
    assert live_state({"live": False, "stopped": "off"}) == "off"
    assert live_state({"live": True, "stopped": None}) == "on"
    assert (
        live_state({"live": True, "stopped": "only 3 free requests left today (reserve 3)"})
        == "paused: only 3 free requests left today (reserve 3)"
    )


def test_the_requests_left_read_the_key_count_as_an_overestimate():
    assert requests_left({"remaining": None, "reserve": 3}) == "unknown"
    assert requests_left({"remaining": 18, "key_remaining": 24, "key_lag": 6, "reserve": 3}) == (
        "about 18 (OpenRouter's /key says 24, an overestimate: it runs about 6 behind); "
        "live judging stops at 3 left"
    )
    assert requests_left({"remaining": 5, "key_lag": 0, "reserve": 3}) == (
        "about 5 at most (OpenRouter's /key can run a few requests behind after a batch run); "
        "live judging stops at 3 left"
    )
