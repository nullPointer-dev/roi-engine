"""Text helpers for the classifier: cleaning for TF-IDF, and the stable hold-out of
transactions without reply text in the chain evaluation. (The classifier itself is
`roi_engine.ml.model`; see docs/ml.md.)"""

from __future__ import annotations

import hashlib
import re

_DIGITS = re.compile(r"\d")
TEST_SHARE = 25
"""Percent of templates held out for evaluation."""


def clean(text: str) -> str:
    """Lower case, digits masked: order numbers and amounts carry no meaning here."""
    return _DIGITS.sub("0", text.lower())


def held_out(template: str | None, salt: str = "") -> bool:
    """Whether a template belongs to the hold-out set (stable across runs)."""
    if template is None:
        return False
    digest = hashlib.sha256(f"{salt}{template}".encode()).hexdigest()
    return int(digest[:8], 16) % 100 < TEST_SHARE
