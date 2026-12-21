"""Runtime settings, read from the environment (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

DEFAULT_DEMO_END_DATE = "2026-12-15"


@dataclass(frozen=True, slots=True)
class Settings:
    database_url: str
    config_dir: Path
    seed_scale: float
    sweep_seconds: int
    """How often open transactions are checked for the idle timeout."""
    demo_end_date: date
    """The last day of seeded demo data. Pinned, so the demo is the same whenever it runs."""
    models_dir: Path
    """The trained classifier (wrong_model.joblib), its evaluation, and the judge's
    committed answers (judge_cache.jsonl)."""
    judge_cache: Path
    """An extra file of judge answers to read, besides the committed cache."""
    cors_origins: tuple[str, ...]
    """Origins allowed to call the API from a browser (CORS_ORIGINS, comma-separated):
    the deployed static site, whose Live mode opens its event stream on the API's own
    URL. Empty: same-origin only, as behind nginx."""
    warm_models: bool
    """Load the embedding model and the classifier at start-up (WARM_MODELS=1, the
    default). The deploy sets 0: they load only when new text must be scored, so a
    small server that only serves stored results never holds them in memory."""
    live_rate: float = 1.0
    """Live mode: transactions per second each industry's simulator makes while someone
    watches (LIVE_RATE). The deploy's is measured on the free instance
    (docs/measurements/live-deploy.txt)."""
    live_linger: float = 120.0
    """Seconds a simulator keeps running after its last viewer leaves (LIVE_LINGER)."""
    live_heartbeat: float = 15.0
    """Seconds between heartbeats on a quiet stream (LIVE_HEARTBEAT)."""
    demo_clock: bool = False
    """Live transactions are stamped on the seeded window's last day at the current time
    of day (DEMO_CLOCK=1), so the demo's December reads as one month."""
    warm_start: bool = True
    """At start-up, in the background (WARM_START=1, the default; tests set 0): apply
    judge verdicts already bought to transactions still waiting, and warm the Overview and
    Compare caches, so a restored snapshot and the first page load are both ready."""
    warm_url: str = "http://127.0.0.1:8000"
    """Where the start-up warm-up reaches the API itself (WARM_URL)."""
    judge_live: bool = False
    """The API asks the judge about new band items (JUDGE_LIVE=1, and a key at run time).
    On in docker compose; off in tests and CI."""
    judge_reserve: int = 3
    """Stop asking with this many free requests left today (JUDGE_RESERVE)."""
    judge_max_per_hour: int = 20
    """At most this many judge requests in any hour (JUDGE_MAX_PER_HOUR)."""
    judge_pending_max_age: float = 1800.0
    """Seconds an item may wait to be asked live (JUDGE_PENDING_MAX_AGE); older items, and
    everything when the UTC day changes, wait for the next batch run or a person."""
    judge_key_lag: int = 0
    """Requests OpenRouter's /key has not counted yet (JUDGE_KEY_LAG), taken off its
    remaining count so the reserve holds."""
    judge_batch: int = 5
    judge_flush_s: float = 15.0
    judge_timeout_s: float = 60.0


@lru_cache
def get_settings() -> Settings:
    return Settings(
        database_url=os.environ.get("DATABASE_URL", "sqlite:///./roi.db"),
        config_dir=Path(os.environ.get("CONFIG_DIR", "configs")),
        seed_scale=float(os.environ.get("SEED_SCALE", "0.25")),
        sweep_seconds=int(os.environ.get("SWEEP_SECONDS", "60")),
        demo_end_date=date.fromisoformat(os.environ.get("DEMO_END_DATE", DEFAULT_DEMO_END_DATE)),
        models_dir=Path(os.environ.get("MODELS_DIR", "models")),
        judge_cache=Path(os.environ.get("JUDGE_CACHE_WRITE", "data/judge_cache.jsonl")),
        warm_models=os.environ.get("WARM_MODELS", "1") != "0",
        cors_origins=tuple(
            o.strip() for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()
        ),
        live_rate=float(os.environ.get("LIVE_RATE", "1.0")),
        live_linger=float(os.environ.get("LIVE_LINGER", "120")),
        live_heartbeat=float(os.environ.get("LIVE_HEARTBEAT", "15")),
        demo_clock=os.environ.get("DEMO_CLOCK", "0") == "1",
        warm_start=os.environ.get("WARM_START", "1") != "0",
        warm_url=os.environ.get("WARM_URL", "http://127.0.0.1:8000"),
        judge_live=os.environ.get("JUDGE_LIVE", "0") == "1",
        judge_reserve=int(os.environ.get("JUDGE_RESERVE", "3")),
        judge_max_per_hour=int(os.environ.get("JUDGE_MAX_PER_HOUR", "20")),
        judge_pending_max_age=float(os.environ.get("JUDGE_PENDING_MAX_AGE", "1800")),
        judge_key_lag=int(os.environ.get("JUDGE_KEY_LAG", "0")),
        judge_batch=int(os.environ.get("JUDGE_BATCH", "5")),
        judge_flush_s=float(os.environ.get("JUDGE_FLUSH_SECONDS", "15")),
        judge_timeout_s=float(os.environ.get("JUDGE_TIMEOUT_SECONDS", "60")),
    )
