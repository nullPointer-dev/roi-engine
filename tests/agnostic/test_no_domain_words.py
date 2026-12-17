"""Guard test: no industry name or domain word in engine, API, CLI, SDK or frontend source.

The examples folder is exempt: an instrumented example is about one industry by
design. Frontend tests and their fixtures are exempt like the backend's tests.
"""

from __future__ import annotations

import re
from pathlib import Path

from tests.conftest import ROOT

SCANNED = [
    ROOT / "src" / "roi_engine",
    ROOT / "src" / "roi_api",
    ROOT / "src" / "roi_cli",
    ROOT / "sdk",
    ROOT / "frontend" / "src",
]
SOURCE = ("*.py", "*.ts", "*.tsx", "*.css", "*.html")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")
_WORD = re.compile(r"[A-Za-z]+")


def tokens(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(_CAMEL.sub(" ", text))]


def banned_phrases() -> set[tuple[str, ...]]:
    lines = (Path(__file__).parent / "banned_words.txt").read_text().splitlines()
    phrases = {tuple(tokens(line)) for line in lines if line.strip() and not line.startswith("#")}
    for folder in (ROOT / "configs").iterdir():
        if folder.is_dir() and not folder.name.startswith("_"):
            phrases.add(tuple(tokens(folder.name)))
    return phrases


def find(text: str, phrases: set[tuple[str, ...]]) -> set[str]:
    toks = tokens(text)
    hits = set()
    for phrase in phrases:
        n = len(phrase)
        if any(tuple(toks[i : i + n]) == phrase for i in range(len(toks) - n + 1)):
            hits.add(" ".join(phrase))
    return hits


def test_matching_is_whole_word():
    phrases = {("cart",), ("supply", "chain")}
    assert find("basketCart = 1", phrases) == {"cart"}
    assert find("cart_value", phrases) == {"cart"}
    assert find("cartography; carton", phrases) == set()
    assert find("the inheritance chain", phrases) == set()
    assert find("SupplyChain", phrases) == {"supply chain"}
    assert find("ORDER BY ordered rules, merge policy", {("x",)}) == set()


def test_engine_api_cli_sdk_and_frontend_hold_no_domain_words():
    phrases = banned_phrases()
    assert ("chatbot",) in phrases and ("ecommerce",) in phrases
    offenders = {}
    for base in SCANNED:
        for path in (p for pattern in SOURCE for p in base.rglob(pattern)):
            if ".test." in path.name or "test" in path.relative_to(base).parts[:-1]:
                continue
            hits = find(path.read_text(), phrases)
            if hits:
                offenders[str(path.relative_to(ROOT))] = sorted(hits)
    assert not offenders, f"industry words in generic code: {offenders}"
