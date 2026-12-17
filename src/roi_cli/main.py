"""The `roi` command line.

    roi config validate [ROOT]          resolve and validate every config version
    roi config diff NAME A B [ROOT]     text and resolved diff between two versions
    roi score DIR                       score DIR/events.jsonl under DIR/config.yaml

`publish` and `rollback` need the config store and arrive with the API in phase 2.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer

from roi_engine import ConfigError, Outcome, Result, load_dir, score_report
from roi_engine.aggregate import outcome_economics
from roi_engine.config import MemorySource, parse_document, resolve, resolved_diff, text_diff
from roi_engine.config.resolve import ResolvedConfig, resolve_document, validate_all

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Transaction ROI Engine")
config_app = typer.Typer(no_args_is_help=True, help="Validate and compare configs.")
app.add_typer(config_app, name="config")

MINUS = "−"
_SYMBOLS = {"USD": "$", "INR": "₹", "EUR": "€", "GBP": "£"}


def money(amount: float, currency: str) -> str:
    sign = MINUS if amount < -0.005 else ""
    sym = _SYMBOLS.get(currency, f"{currency} ")
    return f"{sign}{sym}{abs(amount):,.2f}"


def pct(v: float | None) -> str:
    if v is None:
        return "n/a (no cost)"
    return f"{MINUS if v < 0 else ''}{abs(v) * 100:,.0f}%"


@config_app.command("validate")
def validate(root: Annotated[Path, typer.Argument()] = Path("configs")) -> None:
    """Resolve and validate every config under ROOT. Exits 1 on any error."""
    try:
        source = load_dir(root)
    except ConfigError as exc:
        typer.echo(exc.render(), err=True)
        raise typer.Exit(1) from None
    ok, errors = validate_all(source)
    for rc in ok:
        typer.echo(f"ok   {rc.name} v{rc.version}  {rc.short_hash}  ({' + '.join(rc.lineage)})")
    for err in errors:
        typer.echo(f"FAIL {err.render()}", err=True)
    if errors:
        raise typer.Exit(1)
    typer.echo(
        f"{len(ok)} industry versions valid, "
        f"{len(source.names()) - len({r.name for r in ok})} libraries"
    )


@config_app.command("diff")
def diff(
    name: str,
    a: int,
    b: int,
    root: Annotated[Path, typer.Argument()] = Path("configs"),
) -> None:
    """Show what changed between versions A and B of NAME."""
    try:
        source = load_dir(root)
        ra, rb = resolve(name, a, source), resolve(name, b, source)
    except ConfigError as exc:
        typer.echo(exc.render(), err=True)
        raise typer.Exit(1) from None
    typer.echo(text_diff(ra.text, rb.text, a_name=f"{name}/v{a}", b_name=f"{name}/v{b}"))
    typer.echo("Resolved changes:")
    for c in resolved_diff(ra.resolved, rb.resolved):
        typer.echo(
            f"  {c.kind:8} {c.path}: {c.old if c.kind != 'added' else ''} -> "
            f"{c.new if c.kind != 'removed' else ''}"
        )


def _load_fixture(folder: Path) -> ResolvedConfig:
    path = folder / "config.yaml"
    doc = parse_document(folder.name, path.read_text(), path=str(path))
    return resolve_document(doc, MemorySource([doc]))


def _receipt(r: Result, currency: str) -> str:
    label = f" ({r.custom_label})" if r.custom_label else ""
    lines = [
        f"{r.transaction_id}  {r.transaction_type}  "
        f"ended as {r.outcome.value}{label}  [{r.status.value}]",
        f"  why: {r.reason}" + (f"  (rule {r.rule_id})" if r.rule_id else ""),
    ]
    for cl in r.cost_lines:
        lines.append(
            f"    {cl.category.value:7} {cl.driver:18} {cl.provenance.value:10} "
            f"{cl.owner_team or '-':14} {money(cl.amount, currency):>12}"
        )
    lines += [
        f"  cost to serve  {money(r.cost_to_serve, currency):>12}   "
        f"(infra {money(r.infra, currency)}, labour {money(r.labour, currency)})",
        f"  value          {money(r.outcome_value, currency):>12}   "
        f"(value rule {r.value_rule_id or 'none'})",
        f"  net return     {money(r.net_value, currency):>12}",
        f"  ROI            {pct(r.roi):>12}",
    ]
    if r.waste:
        lines.append(f"  waste          {money(r.waste, currency):>12}")
    return "\n".join(lines)


@app.command("score")
def score_cmd(
    folder: Path,
    now: Annotated[
        str | None, typer.Option(help="Score as of this ISO time (default: now).")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print results as JSON lines.")] = False,
) -> None:
    """Score FOLDER/events.jsonl under FOLDER/config.yaml and print a receipt per transaction."""
    try:
        rc = _load_fixture(folder)
    except ConfigError as exc:
        typer.echo(exc.render(), err=True)
        raise typer.Exit(1) from None
    events = [
        json.loads(line)
        for line in (folder / "events.jsonl").read_text().splitlines()
        if line.strip()
    ]
    at = datetime.fromisoformat(now) if now else None
    report = score_report(events, rc, now=at)
    cur = rc.config.currency
    if as_json:
        from dataclasses import asdict

        for r in report.results:
            typer.echo(json.dumps(asdict(r), default=str))
        return
    typer.echo(f"{rc.name} v{rc.version}  hash {rc.short_hash}  currency {cur}\n")
    for r in report.results:
        typer.echo(_receipt(r, cur) + "\n")
    typer.echo("Outcome economics (penalty multiple against each baseline):")
    for baseline in (Outcome.ERRORED, Outcome.NO_ANSWER):
        for row in outcome_economics(report.results, baseline):
            if row.outcome is baseline or row.value_multiple is None or row.avg_value >= 0:
                continue
            typer.echo(
                f"  {row.outcome.value:9} avg value {money(row.avg_value, cur):>9}  "
                f"= {row.value_multiple:.1f}x {baseline.value}"
            )
    if report.duplicates_ignored:
        typer.echo(f"\n{report.duplicates_ignored} duplicate events ignored")


if __name__ == "__main__":  # pragma: no cover
    app()
