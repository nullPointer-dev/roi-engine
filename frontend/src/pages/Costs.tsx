/**
 * Costs (design/Coral-Costs.dc.html): bills allocated down to each transaction and
 * reconciled to the invoices (idle capacity on its own line), net return and ROI by
 * owner team, where each cost figure came from, and data quality.
 */
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";

import { ApiError, post, type S } from "../api/client";
import { useDataQuality, useReconciliation, useTeams } from "../api/queries";
import { Bar, DivBar, Mix, Settled, StatRow, Swatch } from "../components/marks";
import { ScrollX } from "../components/ScrollX";
import { PageHead } from "../components/PageHead";
import { Panel } from "../components/Panel";
import { EmptyState, Region, SkeletonBlock, SkeletonRows } from "../components/states";
import { UploadBills } from "../components/UploadBills";
import { monthLabel, monthName, monthRange } from "../lib/dates";
import { amount, count, money, percent, scaleFor, unitName } from "../lib/format";
import { useGlobal } from "../lib/global";
import { humanise, label, NOT_SET } from "../lib/labels";

type Period = S["PeriodReconciliationOut"];
type Pool = S["PoolReconciliation"];

/**
 * A measured pool matches its invoice when its measured cost covers at least 95% of
 * it (invoices carry small gaps: rounding, retries, minimum charges). Allocated pools
 * spread the whole bill, or leave unused capacity idle on purpose.
 */
const MATCHED = 0.95;

function isFinal(p: Period): boolean {
  return p.pools.length > 0 && p.pools.every((x) => x.actual != null);
}

function joinNames(names: string[]): string {
  return names.length > 1
    ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`
    : (names[0] ?? "");
}

export function CostsPage() {
  const g = useGlobal();
  const recon = useReconciliation(g.industry);
  const periods = recon.data?.periods ?? [];
  const current = periods.find((p) => p.period === g.period);
  const finals = periods.filter(isFinal).map((p) => monthName(p.period, g.money.locale));
  const open = periods.filter((p) => !isFinal(p)).map((p) => monthName(p.period, g.money.locale));
  const status =
    finals.length || open.length
      ? ` ${[
          finals.length ? `${joinNames(finals)} ${finals.length > 1 ? "are" : "is"} final` : "",
          open.length
            ? `${joinNames(open)} ${open.length > 1 ? "are" : "is"} estimated until ${open.length > 1 ? "their" : "its"} bills arrive`
            : "",
        ]
          .filter(Boolean)
          .join("; ")}.`
      : "";

  return (
    <main className="page">
      <PageHead
        title="Costs"
        sub={`Team and system bills, allocated down to each transaction, then checked against the invoices.${status}`}
        tools={
          g.period && (
            <div className="tools">
              <TrueUp period={current} />
              <UploadBills
                industry={g.industry}
                period={g.period}
                periodName={monthLabel(g.period, g.money.locale)}
                pools={current?.pools.map((p) => p.pool) ?? []}
              />
            </div>
          )
        }
      />
      {g.period ? (
        <>
          <Reconciliation query={recon} period={g.period} />
          <div className="grid">
            <Teams />
            <Provenance periods={periods} />
            <Quality />
          </div>
        </>
      ) : (
        <section className="panel" aria-label="No data">
          <EmptyState title="No transactions scored yet">
            Costs are allocated once transactions arrive. Bills can be uploaded at any time.
          </EmptyState>
        </section>
      )}
    </main>
  );
}

/**
 * True-up scales allocations so a period's totals match its bills exactly. The API
 * re-runs the allocation against the bills it already holds, so it can be undone.
 */
function TrueUp({ period }: { period: Period | undefined }) {
  const g = useGlobal();
  const client = useQueryClient();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const billed = period?.pools.filter((p) => p.actual != null) ?? [];
  const on = billed.length > 0 && billed.every((p) => p.trued_up);

  const run = async () => {
    if (!period) return;
    setBusy(true);
    setError(null);
    try {
      await post("/reconciliation/true-up", null, {
        industry: g.industry,
        period: period.period,
        on: !on,
      });
      await client.invalidateQueries();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "true-up failed");
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      {error && (
        <span className="note" role="alert">
          {error}
        </span>
      )}
      <button
        className="btn"
        type="button"
        disabled={billed.length === 0 || busy}
        title={billed.length === 0 ? "True-up needs this period's bills" : undefined}
        onClick={() => void run()}
      >
        {on ? "Undo true-up" : "Run true-up"}
      </button>
    </>
  );
}

/** How a pool reaches transactions, in the config's words ("capacity, by Support L1 time"). */
function method(p: Pool, labels: Record<string, string>): string {
  const names = p.driver_labels.length ? p.driver_labels : p.driver_signals;
  const by =
    names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : (names[0] ?? "");
  switch (p.method) {
    case "capacity":
      return by ? `capacity, by ${by}` : "capacity";
    case "by_driver":
      return by ? `shared by ${by}` : "shared by use";
    case "measured":
      return by ? `measured: ${by}` : "measured";
    case "equal_split":
      return "split equally";
    case "weighted":
      return "weighted by type";
    default:
      return label(p.method, labels).toLowerCase();
  }
}

function idleCapacity(p: Pool): boolean {
  return p.method === "capacity" && p.actual != null && (p.idle ?? 0) > 0.005 * p.actual;
}

function poolStatus(p: Pool): string {
  if (p.actual == null) return "Estimated";
  if (p.trued_up) return "Trued up";
  if (idleCapacity(p)) return "Idle capacity";
  return (p.coverage ?? 0) >= MATCHED ? "Matched" : "Unattributed gap";
}

function reconHeadline(p: Period, scaleMoney: (v: number) => string, month: string): string {
  if (!isFinal(p)) return `${month} is estimated until its bills arrive`;
  const idle = p.pools.filter(idleCapacity);
  const gaps = p.pools.filter((x) => !idleCapacity(x) && poolStatus(x) === "Unattributed gap");
  const others = p.pools.filter((x) => !idle.includes(x) && !gaps.includes(x));
  const name = (x: Pool) => x.label ?? humanise(x.pool);
  const parts: string[] = [];
  if (others.length > 0 && idle.length > 0) {
    parts.push(
      `${joinNames(others.map(name))} ${others.length > 1 ? "match their bills" : "matches its bill"}`,
    );
  }
  if (gaps.length > 0)
    parts.push(
      `${joinNames(gaps.map(name))} ${gaps.length > 1 ? "fall" : "falls"} short of the invoice`,
    );
  if (idle.length > 0) {
    const total = idle.reduce((s, x) => s + (x.idle ?? 0), 0);
    parts.push(`${scaleMoney(total)} of ${joinNames(idle.map(name))} is idle capacity`);
  }
  return parts.length ? parts.join("; ") : `Every pool matches its bill for ${month}`;
}

function Reconciliation({
  query,
  period,
}: {
  query: ReturnType<typeof useReconciliation>;
  period: string;
}) {
  const g = useGlobal();
  const m = g.money;
  const month = monthName(period, m.locale);
  const p = query.data?.periods.find((x) => x.period === period);
  // One unit for the whole table, set by its largest figure: the total.
  const scale = scaleFor(
    [p?.actual, ...(p?.pools ?? []).flatMap((x) => [x.actual, x.attributed + x.estimated])],
    m.locale,
  );
  const final = p ? isFinal(p) : false;
  const trued = p?.pools.some((x) => x.trued_up) ?? false;

  return (
    <Panel
      id="recon"
      title={p ? reconHeadline(p, (v) => money(v, m, { scale }), month) : "Reconciliation"}
      note={`${month} reconciliation by cost pool, in ${unitName(scale, m)}`}
      tools={
        p &&
        (final ? (
          <Settled>Final, reconciled to bills</Settled>
        ) : (
          <span className="note">Estimated, waiting for bills</span>
        ))
      }
    >
      <Region
        query={query}
        what="The reconciliation"
        skeleton={<SkeletonRows columns={9} rows={5} />}
        isEmpty={() => !p}
        empty={
          <EmptyState title={`No costs recorded for ${month}`}>
            Upload {month}’s bills, or send transactions with cost signals.
          </EmptyState>
        }
      >
        {() => {
          if (!p) return null;
          const fmt = (v: number | null | undefined) =>
            v == null ? "" : amount(v, m.locale, scale);
          const attributed = (x: Pool) => x.attributed + (x.actual == null ? x.estimated : 0);
          const totalAttributed = p.pools.reduce((s, x) => s + attributed(x), 0);
          return (
            <>
              <StatRow
                items={[
                  {
                    label: "Actual bills",
                    value: final || p.actual ? money(p.actual, m, { scale }) : "None yet",
                  },
                  {
                    label: "Attributed to transactions",
                    value: money(totalAttributed, m, { scale }),
                  },
                  {
                    label: "Coverage",
                    value: p.actual
                      ? percent(p.attributed / p.actual, m.locale, { digits: 1 })
                      : "None yet",
                  },
                  { label: "Idle, shown and not spread", value: money(p.idle, m, { scale }) },
                ]}
              />
              <ScrollX>
                <table className="tbl" style={{ minWidth: 920 }}>
                  <thead>
                    <tr>
                      <th scope="col" style={{ width: "19%" }}>
                        Cost pool
                      </th>
                      <th scope="col" style={{ width: "8%" }}>
                        Type
                      </th>
                      <th scope="col" style={{ width: "16%" }}>
                        Allocated
                      </th>
                      <th scope="col" className="r" style={{ width: "7%" }}>
                        Actual
                      </th>
                      <th scope="col" className="r" style={{ width: "9%" }}>
                        Attributed
                      </th>
                      <th scope="col" className="r" style={{ width: "6%" }}>
                        Idle
                      </th>
                      <th scope="col" style={{ width: "14%" }}>
                        <span className="visually-hidden">Coverage, drawn</span>
                      </th>
                      <th scope="col" className="r" style={{ width: "8%" }}>
                        Coverage
                      </th>
                      <th scope="col" style={{ width: "13%" }}>
                        Status
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {p.pools.map((x) => (
                      <tr key={x.pool}>
                        <th scope="row">{x.label ?? humanise(x.pool)}</th>
                        <td>{humanise(x.category)}</td>
                        <td className="muted">{method(x, g.labels)}</td>
                        <td className="r fig">{fmt(x.actual)}</td>
                        <td className="r fig">{fmt(attributed(x))}</td>
                        <td className="r fig">{fmt(x.idle)}</td>
                        <td>
                          {x.coverage != null && <Bar thin share={x.coverage} mark="m-main" />}
                        </td>
                        <td className="r fig">{percent(x.coverage, m.locale, { digits: 1 })}</td>
                        <td>{poolStatus(x)}</td>
                      </tr>
                    ))}
                  </tbody>
                  <tfoot>
                    <tr>
                      <th scope="row">Total</th>
                      <td />
                      <td />
                      <td className="r fig">{fmt(p.actual || null)}</td>
                      <td className="r fig">{fmt(totalAttributed)}</td>
                      <td className="r fig">{fmt(p.idle)}</td>
                      <td />
                      <td className="r fig">
                        {p.actual ? percent(p.attributed / p.actual, m.locale, { digits: 1 }) : ""}
                      </td>
                      <td />
                    </tr>
                  </tfoot>
                </table>
              </ScrollX>
              <p className="note">
                {!final
                  ? "Estimated until the bills arrive, at each pool's latest billed rate where it has one and its config estimate otherwise. Idle capacity is known once a bill is."
                  : trued
                    ? "Allocated plus idle always equals the bill. True-up is on, so allocations are scaled to match each bill exactly."
                    : "Allocated plus idle always equals the bill. True-up is off, so idle time stays visible instead of raising every transaction’s cost."}
              </p>
            </>
          );
        }}
      </Region>
    </Panel>
  );
}

function teamsHeadline(
  rows: S["TeamRow"][],
  total: S["TotalsOut"],
  labels: Record<string, string>,
  locale: string,
): string {
  const losing = rows.filter((r) => r.totals.net < 0);
  if (losing.length === 0) return "Every team makes money on the work it touches";
  const share = total.cost ? losing.reduce((s, r) => s + r.totals.cost, 0) / total.cost : 0;
  const names = joinNames(losing.map((r) => label(r.team, labels)));
  const verb = losing.length > 1 ? "carry" : "carries";
  const lose = losing.length > 1 ? "lose" : "loses";
  return `${names} ${verb} ${percent(share, locale)} of the cost and ${lose} money on it`;
}

function Teams() {
  const g = useGlobal();
  const teams = useTeams(g.scope());
  const m = g.money;
  const split =
    teams.data?.split === "primary"
      ? "Each transaction’s value or penalty goes to its primary team."
      : "A transaction’s value or penalty is shared across its teams in proportion to their cost.";
  const scale = scaleFor(
    (teams.data?.rows ?? []).flatMap((r) => [r.totals.cost, r.totals.value, r.totals.net]),
    m.locale,
  );
  return (
    <Panel
      id="teams"
      className="span-6"
      title={
        teams.data
          ? teamsHeadline(teams.data.rows, teams.data.total, g.labels, m.locale)
          : "Net return by owner team"
      }
      note={`Net return and ROI by owner team, in ${unitName(scale, m)}. ${split}`}
    >
      <Region
        query={teams}
        what="Teams"
        skeleton={<SkeletonRows columns={6} rows={4} />}
        isEmpty={(t) => t.rows.length === 0}
      >
        {(t) => {
          const max = Math.max(...t.rows.map((r) => Math.abs(r.totals.net)), 0);
          const fmt = (v: number, sign = false) => amount(v, m.locale, scale, { sign });
          return (
            <ScrollX>
              <table className="tbl" style={{ minWidth: 480 }}>
                <thead>
                  <tr>
                    <th scope="col" style={{ width: "24%" }}>
                      Owner team
                    </th>
                    <th scope="col" className="r" style={{ width: "13%" }}>
                      Cost
                    </th>
                    <th scope="col" className="r" style={{ width: "13%" }}>
                      Value
                    </th>
                    <th scope="col" style={{ width: "22%" }}>
                      <span className="visually-hidden">Net, drawn</span>
                    </th>
                    <th scope="col" className="r" style={{ width: "14%" }}>
                      Net
                    </th>
                    <th scope="col" className="r" style={{ width: "14%" }}>
                      ROI
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {t.rows.map((r) => (
                    <tr key={String(r.team)}>
                      <th scope="row">
                        {r.team ? (
                          <Link to={g.linkTo("/transactions", { team: r.team })}>
                            {label(r.team, g.labels)}
                          </Link>
                        ) : (
                          NOT_SET
                        )}
                      </th>
                      <td className="r fig">{fmt(r.totals.cost)}</td>
                      <td className="r fig">{fmt(r.totals.value)}</td>
                      <td>
                        <DivBar value={r.totals.net} max={max} />
                      </td>
                      <td className="r fig">{fmt(r.totals.net, true)}</td>
                      <td className="r fig">{percent(r.totals.roi, m.locale, { sign: true })}</td>
                    </tr>
                  ))}
                </tbody>
                <tfoot>
                  <tr>
                    <th scope="row">All teams</th>
                    <td className="r fig">{fmt(t.total.cost)}</td>
                    <td className="r fig">{fmt(t.total.value)}</td>
                    <td />
                    <td className="r fig">{fmt(t.total.net, true)}</td>
                    <td className="r fig">{percent(t.total.roi, m.locale, { sign: true })}</td>
                  </tr>
                </tfoot>
              </table>
            </ScrollX>
          );
        }}
      </Region>
    </Panel>
  );
}

const PROVENANCE = [
  { key: "measured", name: "Measured from signals", mark: "m-main" },
  { key: "allocated", name: "Allocated from bills", mark: "m-ctx" },
  { key: "estimated", name: "Estimated, waiting for a bill", mark: "m-r2" },
] as const;

function Provenance({ periods }: { periods: Period[] }) {
  const g = useGlobal();
  const dq = useDataQuality(g.scope());
  // The latest month still waiting for bills, if it is not the one on screen.
  const pending = [...periods].reverse().find((p) => !isFinal(p) && p.period !== g.period);
  const later = useDataQuality(
    { industry: g.industry, ...(pending ? monthRange(pending.period) : {}) },
    Boolean(pending),
  );
  const m = g.money;
  const shares = (d: S["DataQualityOut"]) => {
    const total = Object.values(d.cost_by_provenance).reduce((s, v) => s + v, 0);
    return (key: string) => (total ? (d.cost_by_provenance[key] ?? 0) / total : 0);
  };
  const laterEstimated = pending && later.data ? shares(later.data)("estimated") : null;

  return (
    <Panel
      id="prov"
      className="span-3"
      title={
        dq.data
          ? (() => {
              const s = shares(dq.data);
              return s("estimated") > 0
                ? `${percent(s("estimated"), m.locale)} of cost is still estimated`
                : `${percent(s("allocated"), m.locale)} of cost comes from bills`;
            })()
          : "Where cost comes from"
      }
      note="Where each cost line’s figure came from"
    >
      <Region query={dq} what="Provenance" skeleton={<SkeletonBlock lines={4} />}>
        {(d) => {
          const s = shares(d);
          const scale = scaleFor(Object.values(d.cost_by_provenance), m.locale);
          return (
            <>
              <Mix
                label={PROVENANCE.map((p) => `${p.name} ${percent(s(p.key), m.locale)}`).join(", ")}
                parts={PROVENANCE.map((p) => ({ key: p.key, mark: p.mark, share: s(p.key) }))}
              />
              <dl className="kv">
                {PROVENANCE.map((p) => (
                  <div key={p.key} className="contents">
                    <dt>
                      <Swatch mark={p.mark} />
                      {p.name}
                    </dt>
                    <dd className="fig">{money(d.cost_by_provenance[p.key] ?? 0, m, { scale })}</dd>
                  </div>
                ))}
              </dl>
              {pending && laterEstimated != null && (
                <p className="note">
                  {monthName(pending.period, m.locale)} so far is{" "}
                  {percent(laterEstimated, m.locale)} estimated.
                </p>
              )}
            </>
          );
        }}
      </Region>
    </Panel>
  );
}

function costed(d: S["DataQualityOut"]): number {
  return d.transactions ? (d.transactions - d.missing_signals) / d.transactions : 0;
}

function Quality() {
  const g = useGlobal();
  const dq = useDataQuality(g.scope());
  const n = (v: number) => count(v, g.money.locale);
  return (
    <Panel
      id="dq"
      className="span-3"
      title={
        dq.data && dq.data.transactions
          ? `${percent(costed(dq.data), g.money.locale, { digits: costed(dq.data) === 1 ? 0 : 1 })} of transactions fully costed`
          : "Data quality"
      }
      note="Every transaction counted once"
    >
      <Region query={dq} what="Data quality" skeleton={<SkeletonBlock lines={6} />}>
        {(d) => {
          const unknownTypes = Object.values(d.unknown_types).reduce((s, v) => s + v, 0);
          const unknownChannels = Object.values(d.unknown_channels).reduce((s, v) => s + v, 0);
          return (
            <dl className="kv">
              <dt>Complete cost signals</dt>
              <dd className="fig">{n(d.transactions - d.missing_signals)}</dd>
              <dt>Missing signals, counted as zero</dt>
              <dd className="fig">{n(d.missing_signals)}</dd>
              <dt>Open, waiting to close</dt>
              <dd className="fig">{n(d.open)}</dd>
              <dt>Decided by the fallback</dt>
              <dd className="fig">
                <Link to={g.linkTo("/transactions", { method: "fallback" })}>{n(d.fallback)}</Link>
              </dd>
              <dt>Waiting for review</dt>
              <dd className="fig">
                <Link to={g.linkTo("/transactions", { status: "needs_review" })}>
                  {n(d.needs_review)}
                </Link>
              </dd>
              <dt>Unknown types or channels</dt>
              <dd className="fig">{n(unknownTypes + unknownChannels)}</dd>
              <dt>Duplicate events ignored</dt>
              <dd className="fig">{n(d.duplicates_ignored)}</dd>
            </dl>
          );
        }}
      </Region>
    </Panel>
  );
}
