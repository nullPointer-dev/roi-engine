from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from roi_cli.main import app, money, pct
from tests.conftest import FIXTURE, ROOT

runner = CliRunner()


def test_validate_ok_and_failing(tmp_path: Path):
    ok = runner.invoke(app, ["config", "validate", str(ROOT / "configs")])
    assert ok.exit_code == 0, ok.output
    assert "ecommerce v2" in ok.output
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "v1.yaml").write_text(
        "version: 1\neffective_from: 2026-01-01\ncurrency: usd\n"
    )
    bad = runner.invoke(app, ["config", "validate", str(tmp_path)])
    assert bad.exit_code == 1
    assert "transaction_types: Field required" in bad.output
    missing = runner.invoke(app, ["config", "validate", str(tmp_path / "nowhere")])
    assert missing.exit_code == 1


def test_diff_shows_the_loop_penalty_change():
    out = runner.invoke(app, ["config", "diff", "ecommerce", "1", "2", str(ROOT / "configs")])
    assert out.exit_code == 0, out.output
    assert "value_rules" in out.output and "-6" in out.output and "-10" in out.output
    assert "cost_drivers[llm_input].rate" in out.output
    assert (
        runner.invoke(
            app, ["config", "diff", "ecommerce", "1", "9", str(ROOT / "configs")]
        ).exit_code
        == 1
    )


def test_score_prints_receipts():
    out = runner.invoke(app, ["score", str(FIXTURE), "--now", "2026-11-11T00:00:00+00:00"])
    assert out.exit_code == 0, out.output
    assert "cost to serve         $1.00" in out.output
    assert "−$5.00" in out.output and "−$10.00" in out.output
    assert "5.0x errored" in out.output and "5.0x no_answer" in out.output
    as_json = runner.invoke(
        app, ["score", str(FIXTURE), "--json", "--now", "2026-11-11T00:00:00+00:00"]
    )
    rows = [json.loads(line) for line in as_json.output.splitlines()]
    assert len(rows) == 5
    assert runner.invoke(app, ["score", str(ROOT / "configs")]).exit_code != 0


def test_formatting():
    assert money(-1234.5, "INR") == "−₹1,234.50"
    assert money(2, "EUR") == "€2.00"
    assert money(2, "NOK") == "NOK 2.00"
    assert pct(None).startswith("n/a")
    assert pct(-4.12) == "−412%"
