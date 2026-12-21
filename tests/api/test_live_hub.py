"""The live hub: one simulator per industry, shared by its viewers, stopped a while
after the last one leaves."""

from __future__ import annotations

import asyncio

from roi_api.services.live import Hub


def test_viewers_share_one_simulator_that_lingers_then_stops():
    async def scenario() -> None:
        hub = Hub(factory=None, rate=200, linger=0.2)  # type: ignore[arg-type]
        made: list[str] = []

        def score(industry: str) -> dict:
            made.append(industry)
            # the shape of live.payload(): the hub reads the currency from it
            return {"transaction_id": f"t{len(made)}", "industry": industry, "currency": "USD"}

        hub._score = score  # type: ignore[method-assign]
        hub._check = lambda industry: None  # type: ignore[method-assign]  # no database here
        a = await hub.subscribe("alpha")
        b = await hub.subscribe("alpha")
        assert len(hub.sims) == 1  # one simulator for the industry
        # bounded waits: a simulator that never delivers fails here instead of hanging
        first_a = await asyncio.wait_for(a.get(), 5)
        first_b = await asyncio.wait_for(b.get(), 5)
        assert first_a == first_b  # both viewers get the same transactions
        hub.unsubscribe("alpha", a)
        await asyncio.sleep(0.3)
        assert "alpha" in hub.sims  # one viewer is still watching
        hub.unsubscribe("alpha", b)
        await asyncio.sleep(0.05)
        assert "alpha" in hub.sims  # lingers after the last viewer leaves
        c = await hub.subscribe("alpha")  # a reload within the linger keeps it
        await asyncio.sleep(0.3)
        assert "alpha" in hub.sims
        hub.unsubscribe("alpha", c)
        await asyncio.sleep(0.4)
        assert "alpha" not in hub.sims  # stopped
        stopped_at = len(made)
        await asyncio.sleep(0.1)
        assert len(made) == stopped_at
        await hub.close()

    asyncio.run(scenario())
