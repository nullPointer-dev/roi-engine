"""Step 4c before and after, as markdown, from the report files.

    uv run python docs/measurements/step4c/compare.py

Before: `before-metrics.json` and `before-hard-templates.json` here (the Step 4b model,
evaluated after the held-out split fix). After: `models/metrics.json` and
`models/hard_templates.json`.
"""

import json
import os
from pathlib import Path

HERE = Path(__file__).parent
MODELS = Path(os.environ.get("AFTER", "models"))
PREFIX = os.environ.get("PREFIX", "")
"""AFTER=docs/measurements/step4c/runs PREFIX=C-chosen- (or A-pinned-) for the saved runs."""
NAMED = {
    "chatbot": ["order_answers#13", "order_answers#2", "refund_answers#1"],
    "voice_agent": ["outage_answers#6", "outage_answers#20", "outage_answers#2", "outage_answers#10"],
}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def pct(v, d=1):
    return "n/a" if v is None else f"{v:.{d}%}"


def side(m: dict) -> dict:
    c = m["checks"]
    a, b = c["automatic"], c["band"]
    nov = next(x for x in c["prior_by_month"] if x["month"] == "2026-11")
    iv = a.get("interval")
    return {
        "auto": f"{a['right']}/{a['calls']} = {pct(a['precision'])}"
        + (f" ({pct(iv[0])} to {pct(iv[1])})" if iv else ""),
        "recall": pct(a["recall"]),
        "band": pct(b.get("share")),
        "lean": f"{b['right']}/{b['calls']}" + (f" = {pct(b['right'] / b['calls'], 0)}" if b["calls"] else ""),
        "em": f"{pct(nov['estimated'])} ({pct(nov['interval'][0])} to {pct(nov['interval'][1])})",
        "true": pct(nov["true_share"]),
        "em_held": _held(c),
    }


def _held(c: dict) -> str:
    rows = c.get("prior_by_month_held_out") or []
    nov = next((x for x in rows if x["month"] == "2026-11"), None)
    if nov is None or nov["interval"] is None:
        return "n/a"
    lo, hi = nov["interval"]
    return f"{pct(nov['estimated'])} ({pct(lo)} to {pct(hi)}) vs {pct(nov['true_share'])}"


def main() -> None:
    before, after = load(HERE / "before-metrics.json"), load(MODELS / f"{PREFIX}metrics.json")
    print("| Industry | | Automatic wrong calls: right / calls (Wilson 95%) | Recall | Band share | Band leanings to wrong: right / calls | EM, November (95%) | True share | EM on held-out templates only, November, vs their true share |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name in sorted(after):
        for label, m in (("before", before.get(name)), ("after", after[name])):
            if m is None:
                continue
            s = side(m)
            print(f"| {name} | {label} | {s['auto']} | {s['recall']} | {s['band']} | {s['lean']} | {s['em']} | {s['true']} | {s['em_held']} |")
    print()
    hb, ha = load(HERE / "before-hard-templates.json"), load(MODELS / f"{PREFIX}hard_templates.json")
    print("| Industry | Template | Mean p_clean before / after | In the band before / after | Leaning wrong in the band before / after | Called wrong automatically before / after |")
    print("|---|---|---|---|---|---|")
    for name, templates in NAMED.items():
        for t in templates:
            b = next((x for x in hb.get(name, []) if x["template"] == t), None)
            a = next((x for x in ha.get(name, []) if x["template"] == t), None)
            if b is None or a is None:
                print(f"| {name} | `{t}` | missing | | | |")
                continue
            print(
                f"| {name} | `{t}` ({a['split']}) | {b['p_clean']:.3f} / {a['p_clean']:.3f} | "
                f"{pct(b['band'])} / {pct(a['band'])} | {pct(b['band_leaning_wrong'])} / {pct(a['band_leaning_wrong'])} | "
                f"{pct(b['called_wrong'])} / {pct(a['called_wrong'])} |"
            )


if __name__ == "__main__":
    main()
