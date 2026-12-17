"""The frontend's API types come from frontend/openapi.json; it must match the API."""

from __future__ import annotations

import runpy

from tests.conftest import ROOT


def test_openapi_export_is_current():
    script = runpy.run_path(str(ROOT / "scripts" / "export_openapi.py"))
    current = (ROOT / "frontend" / "openapi.json").read_text()
    assert script["render"]() == current, "run `make openapi`, then `npm run gen:api` in frontend/"
