"""Versioned configuration: schema, loading, inheritance, selection and diff."""

from roi_engine.config.diff import Change, resolved_diff, text_diff
from roi_engine.config.loader import (
    ConfigDocument,
    ConfigError,
    ConfigSource,
    MemorySource,
    load_dir,
    parse_document,
)
from roi_engine.config.resolve import ResolvedConfig, resolve, resolve_document, validate_all
from roi_engine.config.schema import IndustryConfig, parse_duration
from roi_engine.config.select import effective_at, rollback_text, select_version

__all__ = [
    "Change",
    "ConfigDocument",
    "ConfigError",
    "ConfigSource",
    "IndustryConfig",
    "MemorySource",
    "ResolvedConfig",
    "effective_at",
    "load_dir",
    "parse_document",
    "parse_duration",
    "resolve",
    "resolve_document",
    "resolved_diff",
    "rollback_text",
    "select_version",
    "text_diff",
    "validate_all",
]
