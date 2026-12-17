"""Comparing two config versions: as text (what a person wrote) and as resolved
content (what actually changed after inheritance)."""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Any

_MISSING = object()


@dataclass(slots=True, frozen=True)
class Change:
    path: str
    old: Any
    new: Any

    @property
    def kind(self) -> str:
        if self.old is _MISSING:
            return "added"
        if self.new is _MISSING:
            return "removed"
        return "changed"


def text_diff(a: str, b: str, *, a_name: str = "a", b_name: str = "b") -> str:
    """A unified diff of two YAML texts."""
    return "".join(
        difflib.unified_diff(
            a.splitlines(keepends=True), b.splitlines(keepends=True), fromfile=a_name, tofile=b_name
        )
    )


def _flatten(value: Any, path: str, out: dict[str, Any]) -> None:
    if isinstance(value, dict):
        if not value and path:
            out[path] = value
        for k, v in value.items():
            _flatten(v, f"{path}.{k}" if path else str(k), out)
    elif (
        isinstance(value, list)
        and value
        and all(isinstance(x, dict) and "name" in x for x in value)
    ):
        for item in value:
            _flatten({k: v for k, v in item.items() if k != "name"}, f"{path}[{item['name']}]", out)
    else:
        out[path] = value


def resolved_diff(a: dict[str, Any], b: dict[str, Any]) -> list[Change]:
    """Leaf-level changes between two resolved configs. Named lists diff by name."""
    fa: dict[str, Any] = {}
    fb: dict[str, Any] = {}
    _flatten(a, "", fa)
    _flatten(b, "", fb)
    changes = []
    for path in sorted(fa.keys() | fb.keys()):
        old, new = fa.get(path, _MISSING), fb.get(path, _MISSING)
        if old != new:
            changes.append(Change(path, old, new))
    return changes
