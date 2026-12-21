"""The `roi` command line.

    roi config validate [ROOT]          resolve and validate every config version
    roi config diff NAME A B [ROOT]     text and resolved diff between two versions
    roi score DIR                       score DIR/events.jsonl under DIR/config.yaml

Against the database (DATABASE_URL):
    roi db upgrade                      apply migrations
    roi config load [ROOT]              add config files not yet in the store
    roi config publish NAME [VERSION]   publish a draft, or --file a new version
    roi config rollback NAME --to N     publish version N again as a new version
    roi rescore INDUSTRY                re-score stored transactions (history kept)
    roi seed                            load configs and generate the demo data
    roi fingerprint [--compare FILE]    what a fresh seed would be built from
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NoReturn

import typer

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

from roi_engine import ConfigError, Outcome, Result, load_dir, score_report
from roi_engine.aggregate import outcome_economics
from roi_engine.config import MemorySource, parse_document, resolve, resolved_diff, text_diff
from roi_engine.config.resolve import ResolvedConfig, resolve_document, validate_all

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Transaction ROI Engine")
config_app = typer.Typer(no_args_is_help=True, help="Validate and compare configs.")
app.add_typer(config_app, name="config")
db_app = typer.Typer(no_args_is_help=True, help="Database maintenance.")
app.add_typer(db_app, name="db")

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


def _session() -> Session:
    from roi_api.db.session import make_engine, session_factory
    from roi_api.settings import get_settings

    return session_factory(make_engine(get_settings().database_url))()


def _fail(message: str) -> NoReturn:
    typer.echo(message, err=True)
    raise typer.Exit(1)


@db_app.command("upgrade")
def db_upgrade() -> None:
    """Apply database migrations up to the latest."""
    from alembic import command
    from alembic.config import Config

    from roi_api.settings import get_settings

    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    cfg.attributes["url"] = get_settings().database_url
    command.upgrade(cfg, "head")
    typer.echo("database is up to date")


@config_app.command("load")
def load(root: Annotated[Path, typer.Argument()] = Path("configs")) -> None:
    """Add every config file version that is not yet in the store, as published."""
    from roi_api.services.configs import seed_from_dir

    with _session() as session:
        try:
            added = seed_from_dir(session, root)
        except ConfigError as exc:
            _fail(exc.render())
    typer.echo(f"loaded {len(added)} config versions" + (f": {', '.join(added)}" if added else ""))


@config_app.command("publish")
def publish_cmd(
    name: str,
    version: Annotated[int | None, typer.Argument()] = None,
    file: Annotated[
        Path | None, typer.Option(help="Publish this YAML file as a new version.")
    ] = None,
    note: Annotated[str | None, typer.Option(help="Change note.")] = None,
    author: Annotated[str | None, typer.Option()] = None,
    rescore: Annotated[
        bool, typer.Option(help="Re-score stored transactions from its date.")
    ] = False,
) -> None:
    """Publish a saved draft (NAME VERSION), or a YAML file as a new version (--file)."""
    from roi_api.services import configs as store

    if (version is None) == (file is None):
        _fail("give either a draft VERSION or --file")
    with _session() as session:
        try:
            if file is not None:
                version = store.create_draft(
                    session, name, file.read_text(), author=author, change_note=note
                ).version
            assert version is not None
            row = store.publish(session, name, version, author=author, change_note=note)
        except ConfigError as exc:
            _fail(exc.render())
        except (store.NotFoundError, store.ConflictError) as exc:
            _fail(str(exc))
        typer.echo(f"published {name} v{row.version} ({(row.resolved_hash or '')[:12]})")
        if rescore:
            _rescore(session, name, row.effective_from, None, "publish")


@config_app.command("rollback")
def rollback_cmd(
    name: str,
    to: Annotated[int, typer.Option(help="The version to publish again.")],
    note: Annotated[str | None, typer.Option()] = None,
    author: Annotated[str | None, typer.Option()] = None,
    rescore: Annotated[bool, typer.Option()] = False,
) -> None:
    """Publish an earlier version again as a new version. History is append-only."""
    from roi_api.services import configs as store

    with _session() as session:
        try:
            row = store.rollback(session, name, to, author=author, change_note=note)
        except (store.NotFoundError, store.ConflictError) as exc:
            _fail(str(exc))
        typer.echo(f"published {name} v{row.version}, a copy of v{to}")
        if rescore:
            _rescore(session, name, row.effective_from, None, "publish")


def _rescore(
    session: Session,
    industry: str,
    start: date | None,
    end: date | None,
    trigger: str,
    method: str | None = None,
) -> None:
    from sqlalchemy import select

    from roi_api.db.tables import ResultRow
    from roi_api.services import scoring
    from roi_api.services.filters import Filters

    f = Filters(industry=industry, date_from=start, date_to=end, method=method)
    keys = [
        (t, x)
        for t, x in session.execute(f.apply(select(ResultRow.tenant, ResultRow.transaction_id)))
    ]
    scoring.rescore(session, keys, trigger=trigger)
    typer.echo(f"re-scored {len(keys)} {industry} transactions")


@app.command("rescore")
def rescore_cmd(
    industry: str,
    date_from: Annotated[
        str | None, typer.Option("--from", help="First local day, YYYY-MM-DD.")
    ] = None,
    date_to: Annotated[str | None, typer.Option("--to", help="Last local day, YYYY-MM-DD.")] = None,
    only_fallback: Annotated[
        bool,
        typer.Option(
            "--only-fallback",
            help="Only transactions the fallback decided, e.g. once a classifier can read them.",
        ),
    ] = False,
) -> None:
    """Re-score stored transactions under the versions now in effect (history kept)."""
    with _session() as session:
        _rescore(
            session,
            industry,
            date.fromisoformat(date_from) if date_from else None,
            date.fromisoformat(date_to) if date_to else None,
            "rescore",
            method="fallback" if only_fallback else None,
        )


@app.command("precompute")
def precompute_cmd() -> None:
    """Store what pages would otherwise compute on first load: the like-for-like
    re-pricing of every month's previous window. Run after seeding the deploy image."""
    from roi_api.services.like_for_like import precompute

    with _session() as session:
        for line in precompute(session):
            typer.echo(line)


@app.command("fingerprint")
def fingerprint_cmd(
    root: Annotated[Path, typer.Option(help="Config folder.")] = Path("configs"),
    compare: Annotated[
        Path | None,
        typer.Option(
            help="A saved fingerprint (JSON; - for stdin): exit 0 if the files on disk "
            "would seed the same data, 1 and the inputs that changed if not."
        ),
    ] = None,
) -> None:
    """The fingerprint the files on disk would give a fresh seed (the configs, the
    model, the committed judge answers, the scale and the end date), as JSON. make demo
    saves it beside its snapshot, so a stale snapshot is found before it is restored."""
    import sys

    from roi_api.services import fingerprint
    from roi_api.settings import get_settings

    settings = get_settings()
    wanted = fingerprint.current(
        root, settings.models_dir, settings.seed_scale, settings.demo_end_date
    )
    wanted = {k: wanted[k] for k in fingerprint.COMPARED}
    if compare is None:
        typer.echo(json.dumps(wanted, sort_keys=True))
        return
    text = sys.stdin.read() if str(compare) == "-" else compare.read_text()
    try:
        saved = json.loads(text) if text.strip() else None
    except json.JSONDecodeError:
        saved = None
    changed = (
        list(fingerprint.COMPARED)
        if not isinstance(saved, dict)
        else [k for k in fingerprint.COMPARED if saved.get(k) != wanted.get(k)]
    )
    if changed:
        typer.echo("stale: " + ", ".join(changed) + " changed")
        raise typer.Exit(1)
    typer.echo("current")


@app.command("seed")
def seed_cmd(
    root: Annotated[Path, typer.Option(help="Config folder.")] = Path("configs"),
    scale: Annotated[
        float | None, typer.Option(help="Volume multiplier (default: SEED_SCALE).")
    ] = None,
    days: Annotated[int, typer.Option()] = 90,
    seed: Annotated[int, typer.Option(help="Random seed: the same seed gives the same data.")] = 7,
    if_empty: Annotated[bool, typer.Option(help="Do nothing if events already exist.")] = False,
    if_stale: Annotated[
        bool,
        typer.Option(
            help="Do nothing if the data was built from the same configs, model, judge "
            "answers, scale and end date; otherwise wipe it and seed again."
        ),
    ] = False,
    fresh: Annotated[
        bool,
        typer.Option(
            help="Wipe the demo data first (bought judge verdicts stay) and seed again: "
            "a freshly seeded database, as make demo snapshots it."
        ),
    ] = False,
    labelled: Annotated[Path, typer.Option(help="Where to write the labelled reply set.")] = Path(
        "data/labelled.jsonl"
    ),
    industry: Annotated[list[str] | None, typer.Option(help="Only these industries.")] = None,
    end: Annotated[
        str | None, typer.Option(help="Last day of data, YYYY-MM-DD (default: DEMO_END_DATE).")
    ] = None,
) -> None:
    """Load configs, then generate and score demo data for every industry with a
    simulation block: 90 days ending on DEMO_END_DATE, bills for completed months."""
    from roi_api.services.seed import seed as run_seed
    from roi_api.settings import get_settings

    with _session() as session:
        if fresh:
            from roi_api.services import fingerprint

            fingerprint.wipe(session)
        try:
            summary = run_seed(
                session,
                config_dir=root,
                scale=scale if scale is not None else get_settings().seed_scale,
                days=days,
                seed_value=seed,
                if_empty=if_empty,
                if_stale=if_stale,
                labelled_path=labelled,
                industries=industry,
                end_date=date.fromisoformat(end) if end else get_settings().demo_end_date,
            )
        except ConfigError as exc:
            _fail(exc.render())
    if summary.skipped:
        if if_stale:
            typer.echo("demo data is up to date with its fingerprint: not regenerated")
        else:
            typer.echo("events already exist: demo data not generated (configs loaded)")
        return
    if summary.rebuilt:
        typer.echo("the demo data was stale, so it was wiped and seeded again")
    per = ", ".join(f"{k} {v:,}" for k, v in summary.industries.items())
    typer.echo(f"seeded {sum(summary.industries.values()):,} transactions ({per})")
    typer.echo(
        f"{summary.events:,} events, {summary.bills} bills, {summary.labelled:,} labelled replies "
        f"in {summary.seconds:.1f}s"
    )


if __name__ == "__main__":  # pragma: no cover
    app()
