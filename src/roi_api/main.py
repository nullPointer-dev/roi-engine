"""The FastAPI app: thin routers over the services, which are thin over roi_engine."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

import roi_engine
from roi_api.routers import configs
from roi_api.services.configs import ConflictError, NotFoundError
from roi_engine.config import ConfigError


def create_app() -> FastAPI:
    app = FastAPI(
        title="Transaction ROI Engine",
        version="0.2.0",
        description=(
            "Scores every transaction's outcome, cost, value and ROI from versioned config."
        ),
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
    def health() -> dict[str, str]:
        return {"status": "ok", "engine": roi_engine.__name__}

    app.include_router(configs.router)
    return app


app = create_app()
