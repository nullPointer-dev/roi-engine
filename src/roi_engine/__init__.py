"""roi_engine: score every transaction's outcome, cost, value and ROI from versioned config.

A plain Python library with no web or database imports. The API, CLI and SDK are
thin layers over `score()`.
"""

from roi_engine.aggregate import Totals, group, outcome_economics, team_totals, total
from roi_engine.allocation import Actual, ReconciliationLine, allocate
from roi_engine.classify import AbstainingClassifier, Classifier, Prediction
from roi_engine.config import ConfigError, ResolvedConfig, load_dir, resolve
from roi_engine.models import (
    Category,
    CostLine,
    Event,
    Method,
    Outcome,
    Provenance,
    Result,
    Status,
)
from roi_engine.pipeline import (
    BatchReport,
    HumanLabel,
    ScoreReport,
    score,
    score_batch,
    score_report,
)

__all__ = [
    "AbstainingClassifier",
    "Actual",
    "BatchReport",
    "Category",
    "Classifier",
    "ConfigError",
    "CostLine",
    "Event",
    "HumanLabel",
    "Method",
    "Outcome",
    "Prediction",
    "Provenance",
    "ReconciliationLine",
    "ResolvedConfig",
    "Result",
    "ScoreReport",
    "Status",
    "Totals",
    "allocate",
    "group",
    "load_dir",
    "outcome_economics",
    "resolve",
    "score",
    "score_batch",
    "score_report",
    "team_totals",
    "total",
]
