"""Check the demo stack before recording (make demo-check): the API's health and model
version, that the start-up warm-up of the page caches is done (it waits for it, and
prints the slowest request), whether the snapshot make demo-reset restores matches the
files on disk, that
the judge's verdicts are applied, the judge requests left today and whether live judging
is on. It reads the API (and asks the API container to compare the snapshot's
fingerprint): the requests left come from the API's /judge/status, which reads
OpenRouter's /key (not a model request); this script never sees the key.

    uv run python scripts/demo_check.py [http://localhost:8000]
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FILES = ("configs", "model", "judge_cache", "seed_code")
"""The fingerprint's inputs that are files in the image, so can fall behind the disk."""


def get(base: str, path: str) -> Any:
    with urllib.request.urlopen(base.rstrip("/") + path, timeout=60) as resp:  # noqa: S310 (a local URL)
        return json.loads(resp.read())


def dns_inside_api() -> tuple[bool, str]:
    """Resolve openrouter.ai inside the API container: live judging needs it (a lookup,
    not a request to OpenRouter)."""
    started = time.monotonic()
    try:
        got = subprocess.run(
            [  # noqa: S607
                "docker",
                "compose",
                "exec",
                "-T",
                "api",
                "python",
                "-c",
                "import socket; print(socket.gethostbyname('openrouter.ai'))",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "no answer in 30 s"
    took = time.monotonic() - started
    if got.returncode != 0:
        last = (got.stderr.strip().splitlines() or ["failed"])[-1]
        return False, f"{last} ({took:.1f} s)"
    return True, f"openrouter.ai is {got.stdout.strip()} ({took:.1f} s)"


def requests_left(s: dict[str, Any]) -> str:
    """The day's free requests left, with OpenRouter's own count read as an overestimate
    while it lags (JUDGE_KEY_LAG is taken off it)."""
    if s.get("remaining") is None:
        return "unknown"
    out = f"about {s['remaining']}"
    if s.get("key_lag"):
        out += (
            f" (OpenRouter's /key says {s.get('key_remaining')}, an overestimate: it runs about "
            f"{s['key_lag']} behind)"
        )
    else:
        out += " at most (OpenRouter's /key can run a few requests behind after a batch run)"
    return f"{out}; live judging stops at {s['reserve']} left"


def live_state(s: dict[str, Any]) -> str:
    """off; on; or paused, with why (the reserve, the cap, a backoff, no allowance read)."""
    if not s["live"]:
        return "off"
    return f"paused: {s['stopped']}" if s.get("stopped") else "on"


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
    problems: list[str] = []
    try:
        health = get(base, "/health")
    except OSError as exc:
        print(f"API: not answering at {base} ({exc}); run make demo")
        return 1
    want = json.loads((ROOT / "models" / "classifier_metrics.json").read_text())["version"]
    # the start-up warm-up of the pages' caches: wait for it, so the first take is warm
    waited = 0
    while (health.get("warm") or {}).get("state") in ("pending", "warming") and waited < 600:
        if waited == 0:
            print("waiting for the page caches to warm", end="", flush=True)
        time.sleep(5)
        waited += 5
        print(".", end="", flush=True)
        health = get(base, "/health")
    if waited:
        print()
    w = health.get("warm") or {}
    if w.get("state") == "done":
        print(
            f"page caches: warm ({w['requests']} requests in {w['seconds']} s; the slowest "
            f"took {w['slowest_s']} s: {w['slowest']})"
        )
    else:
        print(f"page caches: {w.get('state', 'unknown')}")
        problems.append("the page caches are not warm: the first page load will be slow")
    ok, said = dns_inside_api()
    print(f"DNS inside the API: {'ok' if ok else 'failing'}; {said}")
    if not ok:
        problems.append(
            "the API container can't resolve openrouter.ai: live judging would stop "
            "(check API_DNS_1/API_DNS_2 in .env, then make demo)"
        )
    model = health.get("model_version")
    print(f"API: up; model {model} (models/ has {want})")
    if model != want:
        problems.append("the seeded data was scored by another model: make demo reseeds it")
    # the image's files (configs, model, judge answers) against the files on disk: a
    # judge-day run or a retrain changes them until make demo rebuilds
    from roi_api.services import fingerprint

    image = subprocess.run(
        ["docker", "compose", "exec", "-T", "api", "roi", "fingerprint"],  # noqa: S607
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    disk = fingerprint.current(ROOT / "configs", ROOT / "models", 0.0, date(2000, 1, 1))
    try:
        built = json.loads(image.stdout)
        behind = [k for k in FILES if built.get(k) != disk[k]]
    except json.JSONDecodeError:
        behind = ["unknown"]
    print(
        "stack: built from the files on disk"
        if not behind
        else f"stack: behind the files on disk ({', '.join(behind)})"
    )
    if behind:
        problems.append("the stack was built from older files: run make demo")
    snap = subprocess.run(  # noqa: S603 (a fixed command)
        ["sh", str(ROOT / "scripts" / "demo.sh"), "current"],  # noqa: S607
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    why = (snap.stdout or snap.stderr).strip().splitlines()[-1:] or ["unknown"]
    print(f"snapshot: {why[0]}")
    if snap.returncode != 0:
        problems.append("make demo-reset would restore old data: run make demo for a new snapshot")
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
    print(f"judge requests left today: {requests_left(s)}")
    print(f"live judging: {live_state(s)}")
    oldest = s.get("oldest_pending_s")
    print(
        f"waiting to ask: {s.get('pending', 0)}"
        + (f" (the oldest for {oldest:.0f} s)" if oldest is not None else "")
    )
    if not s["live"]:
        problems.append("live judging is off: is OPENROUTER_API_KEY in .env?")
    if (s.get("stopped") or "").startswith("can't reach OpenRouter"):
        problems.append(
            "the API can't reach OpenRouter to read today's allowance: Ask now is blocked "
            "(docker compose restart api, then check its network)"
        )
    for p in problems:
        print(f"check: {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
