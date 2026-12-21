"""make demo-check's wording: live judging is paused, with why, whenever it is stopped."""

from __future__ import annotations

import sys

from tests.conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))

from demo_check import live_state


def test_live_judging_reads_paused_with_its_reason_when_stopped():
    assert live_state({"live": False, "stopped": "off"}) == "off"
    assert live_state({"live": True, "stopped": None}) == "on"
    assert (
        live_state({"live": True, "stopped": "only 3 free requests left today (reserve 3)"})
        == "paused: only 3 free requests left today (reserve 3)"
    )
