"""The FastAPI app. Phase 1 serves only health and the OpenAPI docs; the
endpoints arrive in phase 2."""

from __future__ import annotations

from fastapi import FastAPI

import roi_engine

app = FastAPI(
    title="Transaction ROI Engine",
    version="0.1.0",
    description="Scores every transaction's outcome, cost, value and ROI from versioned config.",
)


@app.get("/health", tags=["health"])
def health() -> dict[str, str]:
    return {"status": "ok", "engine": roi_engine.__name__}
