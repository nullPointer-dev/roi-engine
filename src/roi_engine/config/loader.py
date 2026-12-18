"""Reading config files and turning validation failures into readable messages.

Layout on disk:
    configs/<industry>/v<N>.yaml
    configs/_shared/<library>/v<N>.yaml       -> name "_shared/<library>"
    configs/_modalities/<modality>/v<N>.yaml  -> name "_modalities/<modality>"

The loader knows nothing about any particular industry: it discovers whatever
folders exist. In the API the database is the source of truth and offers the same
`ConfigSource` interface, so resolution code is shared.
"""

from __future__ import annotations

import copy
import functools
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml
from pydantic import ValidationError

_FILE = re.compile(r"^v(\d+)\.ya?ml$")
LIBRARY_PREFIXES = ("_shared/", "_modalities/")


class ConfigError(Exception):
    """A config could not be loaded, resolved or validated. Lists every problem found."""

    def __init__(self, where: str, problems: Iterable[str]) -> None:
        self.where = where
        self.problems = list(problems)
        super().__init__(self.render())

    def render(self) -> str:
        lines = "\n".join(f"  - {p}" for p in self.problems)
        return f"{self.where}:\n{lines}"


@dataclass(slots=True, frozen=True)
class ConfigDocument:
    """One version of one config, as written by a person."""

    name: str
    version: int
    text: str
    data: dict[str, Any]
    path: str | None = None
    status: str = "published"
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def is_library(self) -> bool:
        return is_library(self.name)


def is_library(name: str) -> bool:
    return name.startswith(LIBRARY_PREFIXES)


class ConfigSource(Protocol):
    def get(self, name: str, version: int) -> ConfigDocument: ...
    def versions(self, name: str) -> list[int]: ...
    def names(self) -> list[str]: ...


class MemorySource:
    """A ConfigSource backed by a dict. The directory loader returns one."""

    def __init__(self, docs: Iterable[ConfigDocument] = ()) -> None:
        self._docs: dict[str, dict[int, ConfigDocument]] = {}
        for d in docs:
            self.add(d)

    def add(self, doc: ConfigDocument) -> None:
        self._docs.setdefault(doc.name, {})[doc.version] = doc

    def get(self, name: str, version: int) -> ConfigDocument:
        try:
            return self._docs[name][version]
        except KeyError:
            raise ConfigError(name, [f"version v{version} of {name!r} does not exist"]) from None

    def versions(self, name: str) -> list[int]:
        return sorted(self._docs.get(name, {}))

    def names(self) -> list[str]:
        return sorted(self._docs)

    def industries(self) -> list[str]:
        return [n for n in self.names() if not is_library(n)]


_Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
"""libyaml's C parser when PyYAML has it (about ten times faster), else the Python one."""


@functools.lru_cache(maxsize=512)
def _parse_cached(text: str) -> Any:
    return yaml.load(text, Loader=_Loader)  # noqa: S506  (a safe loader)


def _parsed(text: str) -> Any:
    """The YAML of a config, parsed once per text per process. Every request that
    resolves configs reads every stored version, and a published version never
    changes, so its text is the cache key. A copy is returned, because resolving
    merges into the data."""
    return copy.deepcopy(_parse_cached(text))


def parse_document(
    name: str, text: str, *, version: int | None = None, path: str | None = None
) -> ConfigDocument:
    """Parse YAML text into a document. `version` in the file must match the file name."""
    where = path or name
    try:
        data = _parsed(text)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        at = f" (line {mark.line + 1}, column {mark.column + 1})" if mark else ""
        raise ConfigError(where, [f"not valid YAML{at}: {getattr(exc, 'problem', exc)}"]) from None
    if not isinstance(data, dict):
        raise ConfigError(where, ["the file must be a mapping of keys to values"])
    declared = data.get("version")
    if not isinstance(declared, int) or isinstance(declared, bool):
        raise ConfigError(where, ["`version` must be a whole number"])
    if version is not None and declared != version:
        raise ConfigError(where, [f"`version: {declared}` does not match the file name v{version}"])
    return ConfigDocument(name=name, version=declared, text=text, data=data, path=path)


def load_dir(root: Path | str) -> MemorySource:
    """Discover and parse every config file under `root`. Raises on the first bad file set."""
    root = Path(root)
    if not root.is_dir():
        raise ConfigError(str(root), ["config folder does not exist"])
    source = MemorySource()
    problems: list[str] = []
    for path in sorted(root.rglob("*.y*ml")):
        rel = path.relative_to(root)
        m = _FILE.match(path.name)
        if not m:
            problems.append(f"{rel}: config files must be named v<N>.yaml")
            continue
        name = "/".join(rel.parts[:-1])
        if not name:
            problems.append(f"{rel}: config files live in a folder named after the industry")
            continue
        try:
            source.add(
                parse_document(name, path.read_text(), version=int(m.group(1)), path=str(rel))
            )
        except ConfigError as exc:
            problems.extend(f"{exc.where}: {p}" for p in exc.problems)
    if problems:
        raise ConfigError(str(root), problems)
    return source


def format_validation_error(exc: ValidationError) -> list[str]:
    """Pydantic errors as `path.to.field: message` lines."""
    out = []
    for err in exc.errors():
        parts: list[str] = []
        for p in err["loc"]:
            if isinstance(p, int):
                parts.append(f"[{p}]")
            elif p in ("per_unit", "rate_by_key", "fixed", "allocated"):
                continue  # discriminator tag: noise for a reader
            else:
                parts.append(("." if parts else "") + str(p))
        loc = "".join(parts) or "(top level)"
        msg = err["msg"].removeprefix("Value error, ")
        out.append(f"{loc}: {msg}")
    return out
