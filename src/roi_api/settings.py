"""Runtime settings, read from the environment (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Settings:
    database_url: str
    config_dir: Path
    seed_scale: float
    sweep_seconds: int
    """How often open transactions are checked for the idle timeout."""


@lru_cache
def get_settings() -> Settings:
    return Settings(
        database_url=os.environ.get("DATABASE_URL", "sqlite:///./roi.db"),
        config_dir=Path(os.environ.get("CONFIG_DIR", "configs")),
        seed_scale=float(os.environ.get("SEED_SCALE", "0.25")),
        sweep_seconds=int(os.environ.get("SWEEP_SECONDS", "60")),
    )
