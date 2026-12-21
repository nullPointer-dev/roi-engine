from __future__ import annotations

import itertools
import os
import textwrap
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from roi_engine.config import MemorySource, parse_document
from roi_engine.config.resolve import ResolvedConfig, resolve_document

# Tests score with difflib: deterministic, and no model download. The embedding path
# has its own tests with a stand-in encoder.
os.environ.setdefault("EMBEDDINGS", "off")
# API tests score without the trained classifiers, so their rules decide as written;
# the classifier has its own tests.
os.environ.setdefault("MODELS_DIR", str(Path(__file__).resolve().parent / "no-models"))
# Tests never call the LLM judge: no key, and its run-time cache stays out of the repo.
os.environ.pop("OPENROUTER_API_KEY", None)
os.environ.setdefault("JUDGE_CACHE_WRITE", "/dev/null/judge_cache.jsonl")
# No start-up work in the background (known verdicts, cache warming): tests call it.
os.environ.setdefault("WARM_START", "0")

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "problem_statement"
T0 = datetime(2026, 11, 10, 10, 0, tzinfo=UTC)

_ids = itertools.count()


def config_from_yaml(
    text: str, name: str = "test_industry", *libraries: tuple[str, str]
) -> ResolvedConfig:
    """Resolve a YAML string (plus optional (name, yaml) libraries) into a config."""
    docs = [parse_document(n, textwrap.dedent(t)) for n, t in libraries]
    doc = parse_document(name, textwrap.dedent(text))
    return resolve_document(doc, MemorySource([*docs, doc]))


def event(
    txn: str, *, ts: datetime | None = None, minutes: float = 0, ttype: str = "ask", **kwargs: Any
) -> dict[str, Any]:
    """A raw event dict. Dimension kwargs go on the event, everything else into signals."""
    dims = {
        k: kwargs.pop(k)
        for k in ("journey", "channel", "team", "modality", "tenant")
        if k in kwargs
    }
    return {
        "event_id": kwargs.pop("event_id", f"ev{next(_ids)}"),
        "transaction_id": txn,
        "industry": "test_industry",
        "transaction_type": ttype,
        "timestamp": ((ts or T0) + timedelta(minutes=minutes)).isoformat(),
        **dims,
        "signals": kwargs,
    }


BASIC = """
version: 1
effective_from: 2026-01-01
currency: USD
timezone: UTC
signals:
  merge: {status: last}
lifecycle:
  terminal_when: {field: status, op: eq, value: done}
  close_after_idle: 30m
transaction_types: [ask, buy]
classification:
  rules:
    - {id: err, outcome: errored, when: {field: http_status, op: gte, value: 500}}
    - {id: unanswered, outcome: no_answer, when: {field: idle_closed, op: eq, value: true}}
    - {id: ok, outcome: success, when: {field: ok, op: eq, value: true}}
cost_drivers:
  - {name: calls, category: infra, type: per_unit, signal: calls, rate: 0.5}
value_rules:
  - {outcome: success, value: 3}
  - {outcome: errored, value: -1}
  - {outcome: no_answer, value: -1}
"""


@pytest.fixture
def basic() -> ResolvedConfig:
    return config_from_yaml(BASIC)


@pytest.fixture
def golden() -> ResolvedConfig:
    doc = parse_document("problem_statement", (FIXTURE / "config.yaml").read_text())
    return resolve_document(doc, MemorySource([doc]))


def latest_version(industry: str) -> int:
    """The newest version of an industry in `configs/`, from the registry, so a test
    that needs "the live version" never pins a number a new version would change."""
    from roi_engine import load_dir

    return max(load_dir(ROOT / "configs").versions(industry))
