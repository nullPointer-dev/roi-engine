"""Currency conversion into the reporting currency through the config's `fx` table.

`fx: {INR: 0.0119}` means one INR is worth 0.0119 of the reporting currency. The
table is versioned with the rest of the config, so a result's money can always be
traced to the rates that produced it.
"""

from __future__ import annotations

from collections.abc import Mapping


class FxError(KeyError):
    pass


def to_reporting(
    amount: float, currency: str | None, reporting: str, fx: Mapping[str, float]
) -> tuple[float, float | None, str | None]:
    """(converted amount, original amount, original currency). Originals are None
    when no conversion happened."""
    if currency is None or currency == reporting:
        return amount, None, None
    rate = fx.get(currency)
    if rate is None:
        raise FxError(f"no fx rate from {currency} into {reporting}")
    return amount * rate, amount, currency
