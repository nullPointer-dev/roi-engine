"""Check the demo stack before recording (make demo-check): the API's health and model
version, that the judge's verdicts are applied, the judge requests left today and
whether live judging is on. It reads the API only: the requests left come from the
API's /judge/status, which reads OpenRouter's /key (not a model request); this script
never sees the key.

    uv run python scripts/demo_check.py [http://localhost:8000]
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def get(base: str, path: str) -> Any:
    with urllib.request.urlopen(base.rstrip("/") + path, timeout=60) as resp:  # noqa: S310 (a local URL)
        return json.loads(resp.read())


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
    problems: list[str] = []
    try:
        health = get(base, "/health")
    except OSError as exc:
        print(f"API: not answering at {base} ({exc}); run make demo")
        return 1
    want = json.loads((ROOT / "models" / "classifier_metrics.json").read_text())["version"]
    model = health.get("model_version")
    print(f"API: up; model {model} (models/ has {want})")
    if model != want:
        problems.append("the seeded data was scored by another model: make demo reseeds it")
    cached = sum(1 for line in (ROOT / "models" / "judge_cache.jsonl").open() if line.strip())
    judged = 0
    live = 0
    for c in get(base, "/configs"):
        if not c.get("published"):
            continue
        m = get(base, f"/ml/metrics?industry={c['industry']}")
        judged += int(m["decided_by"].get("judge", 0))
        live += int(m.get("judged_live", 0))
    print(
        f"verdicts: {cached} in the committed cache; "
        f"{judged} transactions decided by the judge ({live} live)"
    )
    if judged == 0:
        problems.append("no transaction is decided by the judge: the cache is not applied")
    s = get(base, "/judge/status")
    left = "unknown" if s["remaining"] is None else s["remaining"]
    print(f"judge requests left today: {left} (live judging stops at {s['reserve']} left)")
    print(
        f"live judging: {'on' if s['live'] else 'off'}{'; ' + s['stopped'] if s['stopped'] else ''}"
    )
    if not s["live"]:
        problems.append("live judging is off: is OPENROUTER_API_KEY in .env?")
    for p in problems:
        print(f"check: {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
