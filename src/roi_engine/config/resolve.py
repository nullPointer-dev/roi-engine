"""Resolving `extends`: pinned parents, deep merge, validation and a content hash.

Every parent must be pinned (`_shared/llm_pricing@v7`), so changing a shared file
never silently changes an industry's results: the industry has to publish a new
version that moves the pin. The hash covers the fully resolved content, so two
results with the same hash were priced by exactly the same rules.

Merge rules (child wins):
- mappings merge key by key, recursively;
- lists whose items all carry a `name` (cost_drivers, cost_pools) merge by name:
  a child item with the same name merges into the parent's item, new names append;
- any other list (ordered rules, value rules) is replaced as a whole, because
  splicing ordered rules from two files would make their order unreadable.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from pydantic import ValidationError

from roi_engine.config.loader import (
    ConfigDocument,
    ConfigError,
    ConfigSource,
    format_validation_error,
    is_library,
)
from roi_engine.config.schema import LIBRARY_KEYS, IndustryConfig

_PIN = re.compile(r"^(?P<name>[A-Za-z0-9_\-/]+)@v(?P<version>\d+)$")
_OWN_KEYS = ("version", "effective_from", "extends")


@dataclass(slots=True, frozen=True)
class ResolvedConfig:
    name: str
    version: int
    config: IndustryConfig
    resolved: dict[str, Any]
    hash: str
    lineage: tuple[str, ...]
    """Every document that went into this one, parents first, e.g. `_shared/llm_pricing@v7`."""
    text: str

    @property
    def effective_from(self) -> date:
        return self.config.effective_from

    @property
    def short_hash(self) -> str:
        return self.hash[:12]


def parse_pin(ref: str) -> tuple[str, int]:
    m = _PIN.match(ref)
    if not m:
        raise ValueError(f"extends entry {ref!r} must pin a version, like _shared/llm_pricing@v7")
    return m.group("name"), int(m.group("version"))


def _is_named_list(v: Any) -> bool:
    return isinstance(v, list) and bool(v) and all(isinstance(x, dict) and "name" in x for x in v)


def deep_merge(base: Any, over: Any) -> Any:
    """Merge `over` into `base` (child wins). Inputs are not modified."""
    if isinstance(base, dict) and isinstance(over, dict):
        out = dict(base)
        for k, v in over.items():
            out[k] = deep_merge(base[k], v) if k in base else copy.deepcopy(v)
        return out
    if _is_named_list(base) and _is_named_list(over):
        merged = {x["name"]: x for x in base}
        order = [x["name"] for x in base]
        for item in over:
            if item["name"] in merged:
                merged[item["name"]] = deep_merge(merged[item["name"]], item)
            else:
                merged[item["name"]] = copy.deepcopy(item)
                order.append(item["name"])
        return [merged[n] for n in order]
    return copy.deepcopy(over)


def _merged(
    doc: ConfigDocument, source: ConfigSource, stack: tuple[str, ...]
) -> tuple[dict[str, Any], list[str]]:
    ref = f"{doc.name}@v{doc.version}"
    if ref in stack:
        raise ConfigError(ref, [f"extends forms a cycle: {' -> '.join((*stack, ref))}"])
    extends = doc.data.get("extends") or []
    if not isinstance(extends, list):
        raise ConfigError(ref, ["`extends` must be a list"])
    result: dict[str, Any] = {}
    lineage: list[str] = []
    for parent_ref in extends:
        try:
            pname, pver = parse_pin(str(parent_ref))
        except ValueError as exc:
            raise ConfigError(ref, [str(exc)]) from None
        parent = source.get(pname, pver)
        if is_library(pname):
            unknown = sorted(set(parent.data) - LIBRARY_KEYS)
            if unknown:
                raise ConfigError(f"{pname}@v{pver}", [f"unknown keys: {', '.join(unknown)}"])
        pdata, plineage = _merged(parent, source, (*stack, ref))
        result = deep_merge(result, pdata)
        lineage.extend(x for x in plineage if x not in lineage)
    own = dict(doc.data)
    result = deep_merge(result, own)
    lineage.append(ref)
    return result, lineage


def content_hash(resolved: dict[str, Any]) -> str:
    canonical = json.dumps(resolved, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def resolve_document(doc: ConfigDocument, source: ConfigSource) -> ResolvedConfig:
    """Resolve and validate one industry document against its (pinned) parents."""
    if doc.is_library:
        raise ConfigError(doc.name, ["shared libraries and modalities are not scored on their own"])
    merged, lineage = _merged(doc, source, ())
    for k in _OWN_KEYS:  # never inherited
        if k in doc.data:
            merged[k] = copy.deepcopy(doc.data[k])
        else:
            merged.pop(k, None)
    try:
        cfg = IndustryConfig.model_validate(merged)
    except ValidationError as exc:
        raise ConfigError(
            doc.path or f"{doc.name}@v{doc.version}", format_validation_error(exc)
        ) from None
    return ResolvedConfig(
        name=doc.name,
        version=doc.version,
        config=cfg,
        resolved=merged,
        hash=content_hash(merged),
        lineage=tuple(lineage),
        text=doc.text,
    )


def resolve(name: str, version: int, source: ConfigSource) -> ResolvedConfig:
    return resolve_document(source.get(name, version), source)


def validate_all(source: ConfigSource) -> tuple[list[ResolvedConfig], list[ConfigError]]:
    """Resolve every industry version and check every library. Collects all errors."""
    ok: list[ResolvedConfig] = []
    errors: list[ConfigError] = []
    for name in source.names():
        for v in source.versions(name):
            doc = source.get(name, v)
            if doc.is_library:
                unknown = sorted(set(doc.data) - LIBRARY_KEYS)
                if unknown:
                    errors.append(
                        ConfigError(doc.path or name, [f"unknown keys: {', '.join(unknown)}"])
                    )
                continue
            try:
                ok.append(resolve_document(doc, source))
            except ConfigError as exc:
                errors.append(exc)
    return ok, errors
