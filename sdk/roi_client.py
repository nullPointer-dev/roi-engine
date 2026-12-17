"""A tiny client for the Transaction ROI Engine. Standard library only.

    client = RoiClient("http://localhost:8000", industry="my_industry")

    with client.transaction("lookup", channel="web") as txn:
        txn.event(tokens_in=812, turns=["how do I reset my password"])
        ...
        txn.finish(status="completed", response_text=answer)

    @client.track_transaction("lookup", channel="web")
    def handle(question: str, txn: Transaction) -> str:
        txn.event(turns=[question])
        return "..."

Events are buffered and sent in one batch when the block or function ends. If the
code inside raises, an event with `error_signals` is added first (default
{"error": True, "error_type": <exception class>}), so a failure is still scored.
Signal names are yours: the engine reads only what your industry's config names.
Sending never breaks your application: transport errors are logged, unless
`raise_errors=True`.
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
import urllib.request
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, ParamSpec, TypeVar

log = logging.getLogger("roi_client")
Transport = Callable[[str, Any], Any]
P = ParamSpec("P")
R = TypeVar("R")


def http_transport(base_url: str, timeout: float = 5.0) -> Transport:
    def send(path: str, payload: Any) -> Any:
        request = urllib.request.Request(  # noqa: S310  (the URL is the caller's own server)
            base_url.rstrip("/") + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return json.loads(response.read() or b"null")

    return send


class Transaction:
    """One transaction's events, buffered until it ends."""

    def __init__(
        self,
        client: RoiClient,
        transaction_type: str,
        transaction_id: str | None,
        dims: Mapping[str, str | None],
    ) -> None:
        self.client = client
        self.transaction_type = transaction_type
        self.id = transaction_id or uuid.uuid4().hex
        self.dims = {k: v for k, v in dims.items() if v is not None}
        self.events: list[dict[str, Any]] = []
        self.response: Any = None

    def event(self, **signals: Any) -> None:
        """Record one step with whatever signals it has (tokens, minutes, turns, status...)."""
        self.events.append(
            {
                "event_id": f"{self.id}-{len(self.events) + 1}",
                "transaction_id": self.id,
                "tenant": self.client.tenant,
                "industry": self.client.industry,
                "transaction_type": self.transaction_type,
                "timestamp": self.client.clock().isoformat(),
                "signals": signals,
                **self.dims,
            }
        )

    def finish(self, **signals: Any) -> None:
        """Record the last step, typically with the status your config treats as terminal."""
        self.event(**signals)


class RoiClient:
    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        *,
        industry: str,
        tenant: str = "default",
        transport: Transport | None = None,
        error_signals: Callable[[BaseException], dict[str, Any]] | None = None,
        raise_errors: bool = False,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.industry = industry
        self.tenant = tenant
        self.transport = transport or http_transport(base_url)
        self.error_signals = error_signals or (
            lambda exc: {"error": True, "error_type": type(exc).__name__}
        )
        self.raise_errors = raise_errors
        self.clock = clock

    def send(self, events: list[dict[str, Any]]) -> Any:
        if not events:
            return None
        try:
            return self.transport("/transactions/batch", events)
        except Exception:
            if self.raise_errors:
                raise
            log.warning("could not send %d events to the ROI engine", len(events), exc_info=True)
            return None

    @contextmanager
    def transaction(
        self,
        transaction_type: str,
        *,
        transaction_id: str | None = None,
        journey: str | None = None,
        channel: str | None = None,
        team: str | None = None,
        modality: str | None = None,
    ) -> Iterator[Transaction]:
        txn = Transaction(
            self,
            transaction_type,
            transaction_id,
            {"journey": journey, "channel": channel, "team": team, "modality": modality},
        )
        try:
            yield txn
        except BaseException as exc:
            txn.event(**self.error_signals(exc))
            raise
        finally:
            txn.response = self.send(txn.events)

    def track_transaction(
        self, transaction_type: str, **dims: str | None
    ) -> Callable[[Callable[P, R]], Callable[P, R]]:
        """Decorator: the function runs inside a transaction. If it takes a `txn`
        argument, the Transaction is passed in so it can record signals."""

        def wrap(fn: Callable[P, R]) -> Callable[P, R]:
            wants_txn = "txn" in inspect.signature(fn).parameters

            @functools.wraps(fn)
            def run(*args: P.args, **kwargs: P.kwargs) -> R:
                with self.transaction(transaction_type, **dims) as txn:
                    if wants_txn:
                        kwargs["txn"] = txn
                    return fn(*args, **kwargs)

            return run

        return wrap
