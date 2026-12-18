"""The FastAPI app: thin routers over the services, which are thin over roi_engine."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session, sessionmaker

import roi_engine
from roi_api.db.session import make_engine, session_factory
from roi_api.routers import configs, costs, ingest, insights, live, ml, review, roi, transactions
from roi_api.services import fingerprint
from roi_api.services import ml as ml_models
from roi_api.services.configs import ConflictError, NotFoundError
from roi_api.services.live import Hub
from roi_api.services.scoring import sweep_idle
from roi_api.settings import get_settings
from roi_engine.config import ConfigError

log = logging.getLogger("roi_api")


async def _sweeper(factory: sessionmaker[Session], every: int) -> None:
    """Close transactions that went quiet, even when nobody sends another event."""
    while True:
        await asyncio.sleep(every)
        try:
            with factory() as session:
                await asyncio.to_thread(sweep_idle, session)
        except Exception:  # keep sweeping; one bad pass must not stop the loop
            log.exception("idle sweep failed")


def _warm_models() -> None:
    ml_models.similarity()
    ml_models.classifier()


def create_app(
    factory: sessionmaker[Session] | None = None, *, sweep_seconds: int | None = None
) -> FastAPI:
    settings = get_settings()
    factory = factory or session_factory(make_engine(settings.database_url))
    every = settings.sweep_seconds if sweep_seconds is None else sweep_seconds
    hub = Hub(factory, settings.live_rate, settings.live_linger)

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(_sweeper(factory, every)) if every > 0 else None
        # Load the embedding model and classifiers in the background, so the first
        # request that scores (or re-prices a window) does not wait for them.
        warm = (
            asyncio.create_task(asyncio.to_thread(_warm_models)) if settings.warm_models else None
        )
        yield
        await hub.close()
        if warm:
            warm.cancel()
        if task:
            task.cancel()

    app = FastAPI(
        title="Transaction ROI Engine",
        version="0.2.0",
        description=(
            "Scores every transaction's outcome, cost, value and ROI from versioned config."
        ),
        lifespan=lifespan,
    )
    app.state.session_factory = factory
    app.state.live = hub
    app.state.live_heartbeat = settings.live_heartbeat
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST", "PATCH"],
            allow_headers=["Content-Type"],
        )

    @app.exception_handler(ConfigError)
    async def _config_error(_: Request, exc: ConfigError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": f"invalid config: {exc.where}", "problems": exc.problems},
        )

    @app.exception_handler(NotFoundError)
    async def _not_found(_: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(ConflictError)
    async def _conflict(_: Request, exc: ConflictError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.get("/health", tags=["health"])
    def health() -> dict[str, Any]:
        """Liveness, plus what the demo data was built from (one row, no model load)."""
        with factory() as session:
            seed = fingerprint.stored(session)
        return {
            "status": "ok",
            "engine": roi_engine.__name__,
            "model_version": seed.get("model_version") if seed else None,
            "seed": seed,
            # live simulators now running: viewers, transactions made, seconds behind
            "live": hub.running(),
        }

    app.include_router(configs.router)
    app.include_router(ingest.router)
    app.include_router(costs.router)
    app.include_router(transactions.router)
    app.include_router(roi.router)
    app.include_router(ml.router)
    app.include_router(review.router)
    app.include_router(insights.router)
    app.include_router(live.router)
    return app


app = create_app()
