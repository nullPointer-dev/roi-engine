"""The weekly summary (`make summarise-week`): one paragraph per industry for its latest
complete week, written by a free model from figures the API computes, every number
checked against them.

Run on the morning it is due, before judge-day (it spends at most 7 requests, one per
industry, 20 s apart, and stops with 3 free requests left). It reads the figures from
the running API (`docker compose up` first), asks the free models the configs' judge lists
(the same ones, in order, as fallbacks), and writes `models/weekly_summary.json`, which
is committed and read by the API for Overview. A paragraph whose numbers are not all
among the given figures is replaced by the template's; a week already written is never
asked again.

    make summarise-week                       # ask the model, up to 7 requests
    make summarise-week ARGS="--dry-run"      # the figures and the template; no requests

One of the three scripts allowed to call the network; its make target loads .env. The
key is never printed.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from roi_api.services import weekly
from roi_api.services.llm import allowance, from_env, is_free


def http_fetch(base: str) -> weekly.Fetch:
    def fetch(path: str) -> Any:
        url = base.rstrip("/") + path
        if not url.startswith(("http://", "https://")):
            raise SystemExit("--api must be an http(s) URL")
        with urllib.request.urlopen(url, timeout=300) as resp:  # noqa: S310 (scheme checked)
            return json.loads(resp.read())

    return fetch


def judge_models(fetch: weekly.Fetch, configs: list[dict[str, Any]]) -> list[str]:
    """The free models the live configs' judges list, in their order."""
    out: list[str] = []
    for c in configs:
        detail = fetch(f"/configs/{urllib.parse.quote(c['industry'])}/{c['live_version']}")
        judge = ((detail.get("resolved") or {}).get("classification") or {}).get("ml", {})
        for m in (judge.get("judge") or {}).get("models") or []:
            if is_free(m) and m not in out:
                out.append(m)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--out", type=Path, default=Path("models") / weekly.CACHE_NAME)
    parser.add_argument("--max-requests", type=int, default=7)
    parser.add_argument("--dry-run", action="store_true", help="no requests: the template")
    args = parser.parse_args()

    fetch = http_fetch(args.api)
    try:
        configs = [c for c in fetch("/configs") if c.get("published")]
    except OSError as exc:
        print(f"the API is not answering at {args.api} ({exc}): run docker compose up first")
        return 1
    facts = []
    for c in configs:
        f = weekly.gather(fetch, c["industry"], c["label"], c["currency"], c["locale"])
        if f is None:
            print(f"{c['industry']}: no complete week yet")
            continue
        facts.append(f)
    models = judge_models(fetch, configs)
    client = None
    if not args.dry_run:
        client = from_env()
        if client.api_key is None:
            print("no OPENROUTER_API_KEY: writing the template paragraphs only")
            client = None
        elif not models:
            print("no free judge model in the live configs: writing the template paragraphs")
            client = None
        else:
            a = allowance(client)
            print(f"allowance: {a.used} of {a.limit} used, {a.remaining} left; models {models}")
    if args.dry_run:
        for f in facts:
            print(f"\n{f.industry}, {f.figures['week']}:\n  {weekly.deterministic(f)}")
        return 0
    run = weekly.summarise(
        facts, client, models, weekly.read(args.out), max_requests=args.max_requests
    )
    weekly.write(args.out, run.entries)
    for line in run.lines:
        print(line)
    print(f"requests sent: {run.asked}{f'; stopped: {run.stopped}' if run.stopped else ''}")
    if client is not None:
        a = allowance(client)
        print(f"allowance now: {a.used} of {a.limit} used, {a.remaining} left")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
