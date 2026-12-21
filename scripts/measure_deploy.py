"""Time every API call the pages make, first and warm, against a running server.

    python scripts/measure_deploy.py http://localhost:10000 chatbot ecommerce
    python scripts/measure_deploy.py --ingest http://localhost:10000 chatbot 50

Used to measure the deploy image under Render's free limits
(`docker run -m 512m --cpus 0.1`); its output is kept in docs/measurements/. The calls are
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
        ("flows", "/roi/flows", scope),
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


def post(base: str, path: str, body: Any) -> float:
    req = urllib.request.Request(  # noqa: S310 (a URL we were given)
        base.rstrip("/") + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as resp:  # noqa: S310 (a URL we were given)
        resp.read()
    return time.perf_counter() - started


def fresh_events(industry: str, n: int, seed: int) -> list[list[dict[str, Any]]]:
    """`n` new transactions with text, from the industry's own simulation under another
    seed and ids, so their texts are new to every cache: the path that loads the
    embedding model and the classifier."""
    from datetime import datetime

    from roi_engine import load_dir, resolve
    from roi_engine.simulate import simulate

    src = load_dir("configs")
    cfg = resolve(industry, max(src.versions(industry)), src).config
    end = datetime.fromisoformat("2026-12-15T12:00:00+00:00")
    g = simulate(industry, cfg, end=end, days=3, scale=1.0, seed=seed)
    by_txn: dict[str, list[dict[str, Any]]] = {}
    for e in g.events:
        e = {
            **e,
            "event_id": f"m{seed}-{e['event_id']}",
            "transaction_id": f"m{seed}-{e['transaction_id']}",
        }
        by_txn.setdefault(e["transaction_id"], []).append(e)
    texty = [evs for evs in by_txn.values() if any("response_text" in e["signals"] for e in evs)]
    return texty[:n]


def ingest(base: str, industry: str, n: int) -> None:
    """Time scoring new text: the first batch loads the models, the second is warm."""
    for seed, label in ((901, "first"), (902, "warm")):
        batch = [e for evs in fresh_events(industry, n, seed) for e in evs]
        took = post(base, "/transactions/batch", batch)
        print(f"ingest {industry} {n} new transactions with text ({label}): {took:.2f}s")


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] == "--ingest":
        base, industry, n = args[1], args[2], int(args[3])
        ingest(base, industry, n)
        return
    base, industries = args[0], args[1:]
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
