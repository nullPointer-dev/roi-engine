"""Write the API's OpenAPI document to frontend/openapi.json (make openapi).

The frontend's TypeScript types are generated from it (`npm run gen:api`), so the
UI is checked against the API's real response models. A test fails when it is stale.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from roi_api.main import create_app

OUT = Path(__file__).resolve().parent.parent / "frontend" / "openapi.json"


def document() -> dict[str, Any]:
    # No database is touched: the document comes from the routes and models alone.
    app = create_app(sessionmaker(create_engine("sqlite://")), sweep_seconds=0)
    return app.openapi()


def render() -> str:
    return json.dumps(document(), indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    OUT.write_text(render())
    print(f"wrote {OUT}")
