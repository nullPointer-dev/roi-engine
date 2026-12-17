"""Demo data for training and evaluating the classifier, generated from the configs.

Both scripts regenerate the same data (fixed seed and window), so the split by
template is reproducible without storing the data.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from roi_api.settings import get_settings
from roi_engine import load_dir, resolve
from roi_engine.config.resolve import ResolvedConfig
from roi_engine.simulate import Generated, day_end, simulate


@dataclass
class Industry:
    name: str
    versions: list[ResolvedConfig]
    latest: ResolvedConfig
    generated: Generated
    end: Any


def industries(configs: Path, scale: float, days: int = 90, seed: int = 7) -> list[Industry]:
    """Industries whose latest version uses the sklearn classifier and has demo data."""
    source = load_dir(configs)
    last: date = get_settings().demo_end_date
    out = []
    for name in source.industries():
        versions = [resolve(name, v, source) for v in source.versions(name)]
        latest = max(versions, key=lambda v: v.version)
        cfg = latest.config
        if cfg.simulation is None or cfg.classification.ml.wrong_classifier != "sklearn":
            continue
        end = day_end(last, cfg.timezone)
        g = simulate(name, cfg, end=end, days=days, scale=scale, seed=seed)
        out.append(Industry(name, versions, latest, g, end))
    return out
