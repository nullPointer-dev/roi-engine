"""Time every API call the pages make, first and warm, against a running server.

    python scripts/measure_deploy.py http://localhost:10000 chatbot ecommerce

Used to measure the deploy image under Render's free limits
(`docker run -m 512m --cpus 0.1`); the numbers go in DECISIONS.md. The calls are
the ones each page's queries send, for November (the default period: the latest
billed month) in each industry named.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from typing import Any

FROM, TO = "2026-11-01", "2026-11-30"


def get(base: str, path: str, params: dict[str, Any] | None = None) -> tuple[float, Any]:
    url = base.rstrip("/") + path + ("?" + urllib.parse.urlencode(params) if params else "")
    started = time.perf_counter()
    with urllib.request.urlopen(url, timeout=600) as resp:  # noqa: S310 (a URL we were given)
        body = json.loads(resp.read() or b"null")
    return time.perf_counter() - started, body


def calls(base: str, industry: str) -> list[tuple[str, str, dict[str, Any]]]:
    scope = {"industry": industry, "from": FROM, "to": TO}
    _, versions = get(base, f"/configs/{industry}/versions")
    live = next(v["version"] for v in versions if v["live"])
    _, page = get(base, "/transactions", {**scope, "limit": 1})
    txn = page["items"][0]["transaction_id"]
    return [
        ("shell", "/configs", {}),
        ("shell", "/dimensions", {"industry": industry}),
        ("shell", "/reconciliation", {"industry": industry}),
        ("shell", "/data-quality", scope),
        ("overview", "/roi/summary", scope),
        ("overview", "/roi/summary", {**scope, "group_by": "outcome"}),
        ("overview", "/roi/timeseries", {**scope, "period": "day"}),
        ("overview", "/roi/outcomes", {**scope, "baseline": "errored"}),
        ("overview", "/roi/drivers", scope),
        ("overview", "/insights", scope),
        ("compare", "/roi/summary", {**scope, "group_by": "journey,channel"}),
        ("compare", "/roi/summary", {**scope, "group_by": "journey"}),
        ("compare", "/roi/summary", {**scope, "group_by": "channel"}),
        ("compare", "/roi/handling-modes", scope),
        ("transactions", "/transactions", {**scope, "limit": 50}),
        ("transactions", f"/transactions/{txn}", {}),
        ("costs", "/roi/teams", scope),
        ("costs", "/reconciliation", {"industry": industry, "period": "2026-11"}),
        ("config", f"/configs/{industry}/versions", {}),
        ("config", f"/configs/{industry}/{live}", {}),
        ("config", f"/configs/{industry}/diff", {"a": live - 1, "b": live}),
        ("config", f"/configs/{industry}/value-rules", scope),
        ("review", "/ml/metrics", scope),
        ("review", "/review", scope),
    ]


def main() -> None:
    base, industries = sys.argv[1], sys.argv[2:]
    t, _ = get(base, "/health")
    print(f"/health {t:.2f}s")
    for industry in industries:
        print(f"== {industry}")
        for page, path, params in calls(base, industry):
            first, _ = get(base, path, params)
            warm, _ = get(base, path, params)
            extra = ",".join(
                f"{k}={v}" for k, v in params.items() if k not in ("industry", "from", "to")
            )
            print(f"{page:<13}{path:<34}{extra:<26} first {first:6.2f}s  warm {warm:6.2f}s")


if __name__ == "__main__":
    main()
