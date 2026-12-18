"""Record, or check, the classifier's frozen test split (`models/test_split.json`).

    uv run python scripts/freeze_test_split.py           # write the record
    uv run python scripts/freeze_test_split.py --check   # exit 1 if the split moved

The judge's cached answers are keyed by exact text, and every reported figure is
measured on this split, so it must never change after it is frozen. The record holds,
per text industry, the split's fingerprint (a hash of every example), its size, how
many of its examples are wrong, and how many request and reply templates it uses.
`tests/test_scripts_ml.py` runs the check.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from roi_engine.ml.corpus import fingerprint
from train import text_industries

RECORD = "test_split.json"


def record(configs: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, (_, examples) in sorted(text_industries(configs).items()):
        test = [e for e in examples if e.split == "test"]
        out[name] = {
            "fingerprint": fingerprint(test),
            "examples": len(test),
            "wrong": sum(e.true_label == "wrong" for e in test),
            "request_templates": len({e.request_template for e in test}),
            "reply_templates": len({e.reply_template for e in test}),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--check", action="store_true", help="compare with the record")
    args = parser.parse_args()
    now = record(args.configs)
    path = args.models / RECORD
    if args.check:
        frozen = json.loads(path.read_text())
        moved = sorted(n for n in set(frozen) | set(now) if frozen.get(n) != now.get(n))
        if moved:
            print(f"the frozen test split moved for: {', '.join(moved)}")
            sys.exit(1)
        print("the test split matches its record")
        return
    path.write_text(json.dumps(now, indent=2, sort_keys=True) + "\n")
    for name, r in now.items():
        print(
            f"{name}: {r['examples']} examples ({r['wrong']} wrong), "
            f"{r['reply_templates']} reply templates, fingerprint {r['fingerprint']}"
        )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
