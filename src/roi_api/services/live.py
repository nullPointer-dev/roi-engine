"""Live mode: one shared simulator per industry, scoring through the normal ingest path.

The first viewer of an industry starts its simulator; it makes `rate` transactions a
second from the industry's live config's `simulation` block (read from the database,
so an industry published from YAML a minute ago streams too) and sends each one through
`scoring.ingest`, exactly as an API client would: events and result history are kept,
the judge answers from its cache only, and the uncertain band goes to review. Every
viewer of the industry gets the same transactions. When the last viewer leaves, the
simulator stops after `linger` seconds, so a page reload does not restart it.

Ingests are serialised by one lock across industries: the demo's SQLite takes one
writer at a time, and one scoring at a time keeps a 0.1 CPU instance responsive. If
scoring cannot keep up with the rate, the simulator does not queue: it starts the next
transaction when the last is scored, and counts how far behind it fell.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session, sessionmaker

from roi_api.services import scoring
from roi_api.services.configs import DbSource, live_version
from roi_engine.models import Event
from roi_engine.simulate import live_transaction

log = logging.getLogger("roi_api.live")

QUEUE = 100
"""Transactions a slow viewer may fall behind before the oldest are dropped."""


class NoSimulationError(LookupError):
    """The industry is unknown, or its live config has no simulation block."""


def live_config(session: Session, industry: str) -> Any:
    """The industry's config in effect now, if it can be simulated."""
    live = live_version(DbSource(session).published(industry))
    if live is None:
        raise NoSimulationError(f"unknown industry {industry!r}")
    if live.config.simulation is None:
        raise NoSimulationError(f"{industry} has no simulation block, so it cannot run live")
    return live.config


def demo_now(day: date, timezone: str, now: datetime | None = None) -> datetime:
    """The demo clock: `day` (the seeded window's last day) at the current time of day
    in the industry's timezone, so live transactions extend the seeded month."""
    zone = ZoneInfo(timezone)
    local = (now or datetime.now(UTC)).astimezone(zone)
    return datetime.combine(day, local.time(), zone).astimezone(UTC)


def payload(result: Any, currency: str) -> dict[str, Any]:
    """What a viewer needs for one scored transaction."""
    return {
        "transaction_id": result.transaction_id,
        "industry": result.industry,
        "ts": result.ts.isoformat(),
        "outcome": result.outcome.value,
        "custom_label": result.custom_label,
        "status": result.status.value,
        "method": result.method.value,
        "cost_to_serve": result.cost_to_serve,
        "net_value": result.net_value,
        "roi": result.roi,
        "currency": currency,
    }


@dataclass(slots=True)
class Simulator:
    industry: str
    viewers: set[asyncio.Queue[dict[str, Any]]] = field(default_factory=set)
    task: asyncio.Task[None] | None = None
    stopper: asyncio.TimerHandle | None = None
    made: int = 0
    currency: str | None = None
    behind: float = 0.0
    """Seconds the simulator fell behind its rate, in all."""


class Hub:
    def __init__(
        self,
        factory: sessionmaker[Session],
        rate: float,
        linger: float = 120.0,
        demo_day: date | None = None,
    ) -> None:
        self.factory = factory
        self.rate = rate
        self.linger = linger
        self.demo_day = demo_day
        """With the demo clock on: the day live transactions are stamped on."""
        self.sims: dict[str, Simulator] = {}
        self.lock = asyncio.Lock()

    async def subscribe(self, industry: str) -> asyncio.Queue[dict[str, Any]]:
        """A queue of the industry's scored live transactions; starts its simulator."""
        await asyncio.to_thread(self._check, industry)
        sim = self.sims.setdefault(industry, Simulator(industry))
        if sim.stopper is not None:
            sim.stopper.cancel()
            sim.stopper = None
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(QUEUE)
        sim.viewers.add(queue)
        if sim.task is None or sim.task.done():
            sim.task = asyncio.create_task(self._run(sim))
        return queue

    def _check(self, industry: str) -> None:
        """Raises NoSimulationError unless the industry can run live."""
        with self.factory() as session:
            live_config(session, industry)

    def unsubscribe(self, industry: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        sim = self.sims.get(industry)
        if sim is None:
            return
        sim.viewers.discard(queue)
        if not sim.viewers and sim.stopper is None:
            sim.stopper = asyncio.get_running_loop().call_later(self.linger, self._stop, sim)

    def _stop(self, sim: Simulator) -> None:
        sim.stopper = None
        if sim.viewers:
            return
        if sim.task is not None:
            sim.task.cancel()
        self.sims.pop(sim.industry, None)

    async def close(self) -> None:
        for sim in list(self.sims.values()):
            if sim.stopper is not None:
                sim.stopper.cancel()
            if sim.task is not None:
                sim.task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await sim.task
        self.sims.clear()

    def publish_update(self, industry: str, results: list[Any]) -> None:
        """Send re-scored transactions (the judge decided them) to the industry's viewers
        as `update` events. Call on the event loop (from a thread: call_soon_threadsafe)."""
        sim = self.sims.get(industry)
        if sim is None or not sim.viewers or sim.currency is None:
            return
        for r in results:
            item = {**payload(r, sim.currency), "_event": "update"}
            for queue in list(sim.viewers):
                if queue.full():
                    queue.get_nowait()
                queue.put_nowait(item)

    def running(self) -> dict[str, dict[str, Any]]:
        return {
            name: {"viewers": len(s.viewers), "made": s.made, "behind_s": round(s.behind, 1)}
            for name, s in self.sims.items()
        }

    def _score(self, industry: str) -> dict[str, Any]:
        """Make one transaction ending now and ingest it; the viewer's payload."""
        rng = random.Random()  # noqa: S311  (live traffic is not meant to repeat)
        with self.factory() as session:
            cfg = live_config(session, industry)
            txn = f"live-{uuid.uuid4().hex[:12]}"
            now = demo_now(self.demo_day, cfg.timezone) if self.demo_day else datetime.now(UTC)
            raw = live_transaction(industry, cfg, now=now, txn_id=txn, rng=rng)
            summary = scoring.ingest(session, [Event.model_validate(e) for e in raw], now=now)
            result = next(r for r in summary.results if r.transaction_id == txn)
            return payload(result, cfg.currency)

    async def _run(self, sim: Simulator) -> None:
        loop = asyncio.get_running_loop()
        interval = 1.0 / self.rate if self.rate > 0 else 60.0
        due = loop.time()
        while True:
            try:
                async with self.lock:
                    item = await asyncio.to_thread(self._score, sim.industry)
            except asyncio.CancelledError:
                raise
            except Exception:  # keep running: one bad transaction must not stop live mode
                log.exception("live transaction for %s failed", sim.industry)
                await asyncio.sleep(interval)
                continue
            sim.made += 1
            sim.currency = item["currency"]
            for queue in list(sim.viewers):
                if queue.full():  # a slow viewer loses the oldest, never blocks the rest
                    queue.get_nowait()
                queue.put_nowait(item)
            due += interval
            late = loop.time() - due
            if late > 0:  # scoring took longer than the interval: no catch-up burst
                sim.behind += late
                due = loop.time()
            else:
                await asyncio.sleep(-late)
