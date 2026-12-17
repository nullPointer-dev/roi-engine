"""Write the config JSON Schema to schema/config.schema.json (make schema)."""

from __future__ import annotations

import json
from pathlib import Path

from roi_engine.config.schema import IndustryConfig

OUT = Path(__file__).resolve().parent.parent / "schema" / "config.schema.json"

if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(IndustryConfig.model_json_schema(), indent=2) + "\n")
    print(f"wrote {OUT}")
