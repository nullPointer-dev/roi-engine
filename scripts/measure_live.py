"""Measure Live mode on a running server: one viewer per industry, for a while.

    python scripts/measure_live.py http://localhost:10000 roi-live 240

Opens GET /stream for every industry with a simulation block (one viewer each), counts
the transactions each one receives, samples the container's CPU and memory every second
(`docker stats`), times /health and a warm summary call while it runs, and reads each
simulator's own count and how far it fell behind its rate from /health. The first
`--warm` seconds (the models loading on the first text) are left out of the rates.

Used to choose the deploy's LIVE_RATE under Render's free limits
(`docker run -m 512m --cpus 0.1`); the results go in docs/measurements/live-deploy.txt.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


def industries(configs: Path) -> list[str]:
    from roi_engine import load_dir, resolve

    src = load_dir(configs)
    return [
        name
        for name in src.industries()
        if resolve(name, max(src.versions(name)), src).config.simulation is not None
    ]


def watch(base: str, industry: str, stop: threading.Event, got: list[float]) -> None:
    url = f"{base.rstrip('/')}/stream?{urllib.parse.urlencode({'industry': industry})}"
    with urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310 (a URL we were given)
        for raw in resp:
            if stop.is_set():
                return
            if raw.startswith(b"event: transaction"):
                got.append(time.monotonic())


def get(base: str, path: str) -> tuple[float, Any]:
    started = time.perf_counter()
    with urllib.request.urlopen(base.rstrip("/") + path, timeout=120) as resp:  # noqa: S310
        body = json.loads(resp.read())
    return time.perf_counter() - started, body


def stats(container: str) -> tuple[float, float]:
    """CPU % of one core, and memory in MiB."""
    out = subprocess.run(  # noqa: S603 (fixed command, a container name we were given)
        ["docker", "stats", "--no-stream", "--format", "{{.CPUPerc}} {{.MemUsage}}", container],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    cpu = float(out[0].rstrip("%"))
    mem = out[1]
    mib = float(mem[:-3]) * (1024 if mem.endswith("GiB") else 1)
    return cpu, mib


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("base")
    parser.add_argument("container")
    parser.add_argument("seconds", type=int)
    parser.add_argument("--warm", type=int, default=60, help="seconds left out of the rates")
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    args = parser.parse_args()

    names = industries(args.configs)
    stop = threading.Event()
    got: dict[str, list[float]] = {n: [] for n in names}
    started = time.monotonic()
    threads = [
        threading.Thread(target=watch, args=(args.base, n, stop, got[n]), daemon=True)
        for n in names
    ]
    for t in threads:
        t.start()
    samples: list[tuple[float, float, float]] = []
    health: list[tuple[float, float]] = []
    summary: list[tuple[float, float]] = []
    while time.monotonic() - started < args.seconds:
        now = time.monotonic() - started
        cpu, mib = stats(args.container)
        samples.append((now, cpu, mib))
        if int(now) % 15 == 0:
            health.append((now, get(args.base, "/health")[0]))
            q = "/roi/summary?industry=chatbot&from=2026-11-01&to=2026-11-30"
            summary.append((now, get(args.base, q)[0]))
        time.sleep(1)
    _, h = get(args.base, "/health")
    stop.set()

    window = args.seconds - args.warm
    after = [s for s in samples if s[0] >= args.warm]
    rate = h.get("live", {})
    print(f"viewers: one per industry, {len(names)} industries ({', '.join(names)})")
    print(
        f"measured for {args.seconds} s; rates over the last {window} s "
        f"(after {args.warm} s warm-up)"
    )
    for n in names:
        late = [t for t in got[n] if t - started >= args.warm]
        sim = rate.get(n, {})
        print(
            f"  {n}: {len(got[n])} received, {len(late) / window:.3f}/s after warm-up; "
            f"simulator made {sim.get('made')}, {sim.get('behind_s')} s behind its rate"
        )
    total = sum(len([t for t in got[n] if t - started >= args.warm]) for n in names)
    print(f"all industries: {total / window:.3f} transactions/s after warm-up")
    cpus = [c for _, c, _ in after]
    print(
        f"CPU (% of one core; the limit is the container's --cpus): "
        f"mean {sum(cpus) / len(cpus):.1f}, max {max(cpus):.1f} after warm-up"
    )
    print(f"memory peak: {max(m for _, _, m in samples):.1f} MiB (whole run, warm-up included)")
    print(
        f"after warm-up: /health max {max(t for w, t in health if w >= args.warm):.2f} s; "
        f"chatbot November summary max {max(t for w, t in summary if w >= args.warm):.2f} s "
        f"(first call, cold: {summary[0][1]:.2f} s)"
    )


if __name__ == "__main__":
    main()
