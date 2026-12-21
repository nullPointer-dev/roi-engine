/**
 * Compare (design/Coral-Compare.dc.html): a pivot of any two dimensions with a
 * metric switch, outcome economics against a baseline, and handling modes for one
 * journey. Every cell links to its transactions; every title is built from the data.
 */
import { Link, useSearchParams } from "react-router";

import type { S } from "../api/client";
import { useDimensions, useHandlingModes, useOutcomes, useSummary } from "../api/queries";
import { Seg, SelectField } from "../components/controls";
import { Bar, DivBar, Swatch, Tag } from "../components/marks";
import { ScrollX } from "../components/ScrollX";
import { PageHead } from "../components/PageHead";
import { Panel } from "../components/Panel";
import { EmptyState, Region, SkeletonRows } from "../components/states";
import {
  type Cell,
  type Dim,
  dim,
  DIMENSIONS,
  fresh,
  groupKey,
  heat,
  type Metric,
  metricOf,
  METRICS,
  outcomeHeadline,
  pivotHeadline,
  valueLabel,
} from "../lib/compare";
import { monthName } from "../lib/dates";
import {
  amount,
  count,
  money,
  NO_SCALE,
  percent,
  type Scale,
  scaleFor,
  times,
  unitName,
} from "../lib/format";
import { useGlobal } from "../lib/global";
import {
  humanise,
  inline,
  label,
  modeLabel,
  NOT_HANDLED_NOTE,
  outcomeMark,
  OUTCOMES,
} from "../lib/labels";

/** The two outcomes the problem statement compares against. */
const BASELINES = ["errored", "no_answer"] as const;

export function ComparePage() {
  const g = useGlobal();
  const [params, setParams] = useSearchParams();
  const rows = dim(params.get("rows") ?? "journey").key as Dim;
  let cols = dim(params.get("cols") ?? "channel").key as Dim;
  if (cols === rows) cols = rows === "channel" ? "journey" : "channel";
  const metric = (METRICS.find((m) => m.key === params.get("metric"))?.key ??
    "net_per_transaction") as Metric;

  const set = (changes: Record<string, string>) =>
    setParams((prev) => {
      const next = new URLSearchParams(prev);
      for (const [k, v] of Object.entries(changes)) next.set(k, v);
      return next;
    });

  if (!g.range) {
    return (
      <main className="page">
        <PageHead title="Compare" />
        <section className="panel" aria-label="No data">
          <EmptyState title="No transactions scored yet">
            Once transactions arrive, any two dimensions can be compared here.
          </EmptyState>
        </section>
      </main>
    );
  }

  return (
    <main className="page">
      <PageHead
        title="Compare"
        sub={`${humanise(dim(rows).plural)} against ${dim(cols).plural}, outcomes against each other, and AI against people, on ${monthName(g.period ?? "", g.money.locale)}’s transactions.`}
        tools={
          <Seg
            label="Metric"
            options={METRICS.map((m) => ({ value: m.key, label: m.name }))}
            value={metric}
            onChange={(v) => set({ metric: v })}
          />
        }
      />
      <Pivot
        rows={rows}
        cols={cols}
        metric={metric}
        onRows={(v) => set(v === cols ? { rows: v, cols: rows } : { rows: v })}
        onCols={(v) => set(v === rows ? { cols: v, rows: cols } : { cols: v })}
      />
      <div className="grid">
        <OutcomeEconomics />
        <HandlingModes />
      </div>
    </main>
  );
}

type Fmt = { cell: (v: number | null) => string; words: (v: number) => string; unit: string };

function formatter(
  metric: Metric,
  values: (number | null)[],
  g: ReturnType<typeof useGlobal>,
): Fmt {
  const m = g.money;
  if (metric === "roi") {
    return {
      cell: (v) => percent(v, m.locale, { sign: true }),
      words: (v) => percent(v, m.locale, { sign: true }),
      unit: "ROI",
    };
  }
  const scale: Scale = metric === "net" ? scaleFor(values, m.locale) : NO_SCALE;
  const sign = metric !== "cost_per_success";
  const digits = metric === "net" ? 2 : metric === "cost_per_success" ? 2 : 1;
  return {
    cell: (v) => amount(v, m.locale, scale, { sign, digits }),
    words: (v) => money(v, m, { sign, scale: metric === "net" ? undefined : NO_SCALE, digits: 2 }),
    unit: unitName(scale, m),
  };
}

function keyOf(row: S["GroupRow"], d: Dim): string | null {
  return row.key[groupKey(d)] ?? null;
}

function Pivot({
  rows,
  cols,
  metric,
  onRows,
  onCols,
}: {
  rows: Dim;
  cols: Dim;
  metric: Metric;
  onRows: (v: string) => void;
  onCols: (v: string) => void;
}) {
  const g = useGlobal();
  const period = rows === "week" || cols === "week" ? "week" : "day";
  // A query keeps its previous response while the next one loads; a response for other
  // dimensions must never be read with these, or its keys come out empty.
  const both = fresh(
    useSummary(g.scope({ group_by: `${groupKey(rows)},${groupKey(cols)}`, period })),
    [groupKey(rows), groupKey(cols)],
  );
  const byRow = fresh(useSummary(g.scope({ group_by: groupKey(rows), period })), [groupKey(rows)]);
  const byCol = fresh(useSummary(g.scope({ group_by: groupKey(cols), period })), [groupKey(cols)]);
  const name = (d: Dim, v: string | null) => valueLabel(d, v, g.labels, g.money.locale);

  const cells: Cell[] = (both.data?.rows ?? []).map((r) => ({
    row: keyOf(r, rows),
    col: keyOf(r, cols),
    value: metricOf(r.totals, metric),
  }));
  const fmt = formatter(
    metric,
    cells.map((c) => c.value),
    g,
  );
  const info = METRICS.find((m) => m.key === metric);
  const ready = both.data && byRow.data && byCol.data;
  const what =
    metric === "roi"
      ? "ROI"
      : metric === "net"
        ? `Net return in ${fmt.unit}`
        : metric === "cost_per_success"
          ? `Cost per success in ${fmt.unit}`
          : `Net return per transaction in ${fmt.unit}`;

  const pickers = (
    <div className="tools">
      <SelectField
        label="Rows"
        name="rows"
        value={rows}
        options={DIMENSIONS.map((d) => ({ value: d.key, label: d.name }))}
        onChange={onRows}
      />
      <SelectField
        label="Columns"
        name="cols"
        value={cols}
        options={DIMENSIONS.map((d) => ({ value: d.key, label: d.name }))}
        onChange={onCols}
      />
    </div>
  );

  return (
    <Panel
      id="heat"
      title={
        ready
          ? pivotHeadline(cells, rows, cols, metric, name, fmt.words)
          : `${dim(rows).name} by ${dim(cols).name.toLowerCase()}`
      }
      note={`${what}. Pick any two dimensions; each cell opens its transactions.${
        (rows === "handling_mode" || cols === "handling_mode") &&
        cells.some((c) => (rows === "handling_mode" ? c.row : c.col) == null)
          ? ` ${NOT_HANDLED_NOTE}`
          : ""
      }`}
      tools={pickers}
    >
      <Region
        query={both}
        what="The comparison"
        skeleton={<SkeletonRows columns={6} rows={5} />}
        isEmpty={(s) => s.rows.length === 0}
      >
        {() => {
          const rowKeys = order(byRow.data?.rows ?? [], rows);
          const colKeys = order(byCol.data?.rows ?? [], cols);
          const lookup = new Map(cells.map((c) => [`${c.row}\u0000${c.col}`, c.value]));
          const rowTotal = new Map(
            (byRow.data?.rows ?? []).map((r) => [keyOf(r, rows), metricOf(r.totals, metric)]),
          );
          const colTotal = new Map(
            (byCol.data?.rows ?? []).map((r) => [keyOf(r, cols), metricOf(r.totals, metric)]),
          );
          const all = byRow.data ? metricOf(byRow.data.total, metric) : null;
          const max = Math.max(
            ...cells.map((c) => Math.abs(c.value ?? 0)),
            ...[...rowTotal.values()].map((v) => Math.abs(v ?? 0)),
            0,
          );
          const link = (r: string | null | undefined, c: string | null | undefined) =>
            g.linkTo("/transactions", {
              ...(r !== undefined ? { [dim(rows).filter]: r } : {}),
              ...(c !== undefined ? { [dim(cols).filter]: c } : {}),
            });
          const width = `${Math.floor(80 / (colKeys.length + 1))}%`;
          return (
            <>
              <ScrollX>
                <table className="hm" style={{ minWidth: 760 }}>
                  <thead>
                    <tr>
                      <th scope="col" style={{ width: "20%", textAlign: "left" }}>
                        {dim(rows).name}
                      </th>
                      {colKeys.map((c) => (
                        <th key={String(c)} scope="col" style={{ width }}>
                          {name(cols, c)}
                        </th>
                      ))}
                      <th scope="col" style={{ width }}>
                        All {dim(cols).plural}
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {rowKeys.map((r) => (
                      <tr key={String(r)}>
                        <th scope="row">{name(rows, r)}</th>
                        {colKeys.map((c) => (
                          <HeatCell
                            key={String(c)}
                            value={lookup.get(`${r}\u0000${c}`) ?? null}
                            max={max}
                            fmt={fmt}
                            diverging={info?.diverging ?? true}
                            to={link(r, c)}
                          />
                        ))}
                        <HeatCell
                          value={rowTotal.get(r) ?? null}
                          max={max}
                          fmt={fmt}
                          diverging={info?.diverging ?? true}
                          to={link(r, undefined)}
                        />
                      </tr>
                    ))}
                  </tbody>
                  <tfoot>
                    <tr>
                      <th scope="row">All {dim(rows).plural}</th>
                      {colKeys.map((c) => (
                        <td key={String(c)} className="fig">
                          <Link to={link(undefined, c)}>
                            {fmt.cell(colTotal.get(c) ?? null) || "n/a"}
                          </Link>
                        </td>
                      ))}
                      <td className="fig">
                        <Link to={g.linkTo("/transactions")}>{fmt.cell(all) || "n/a"}</Link>
                      </td>
                    </tr>
                  </tfoot>
                </table>
              </ScrollX>
              <p className="note">
                {info?.diverging
                  ? "Bars run left for a loss and right for a gain, against the largest figure. Within 5% of it counts as even."
                  : "Bars show each figure against the largest."}
              </p>
            </>
          );
        }}
      </Region>
    </Panel>
  );
}

/** Rows in the API's order (largest cost first), weeks in date order. */
function order(rows: S["GroupRow"][], d: Dim): (string | null)[] {
  const keys = rows.map((r) => keyOf(r, d));
  return d === "week" ? [...keys].sort((a, b) => String(a).localeCompare(String(b))) : keys;
}

function HeatCell({
  value,
  max,
  fmt,
  diverging,
  to,
}: {
  value: number | null;
  max: number;
  fmt: Fmt;
  diverging: boolean;
  to: string;
}) {
  if (value == null) {
    return (
      <td>
        <span className="visually-hidden">No transactions</span>
      </td>
    );
  }
  return (
    <td className={diverging ? heat(value, max) : ""}>
      <Link className="fig" to={to}>
        {fmt.cell(value)}
      </Link>
      {diverging ? (
        <DivBar className="cellbar" value={value} max={max} />
      ) : (
        <span className="cellbar">
          <Bar thin share={max ? Math.abs(value) / max : 0} mark="m-main" />
        </span>
      )}
    </td>
  );
}

function OutcomeEconomics() {
  const g = useGlobal();
  const [params, setParams] = useSearchParams();
  const asked = params.get("baseline");
  const fallback = g.config.baseline_outcome ?? "errored";
  const baseline = asked && (BASELINES as readonly string[]).includes(asked) ? asked : fallback;
  const outcomes = useOutcomes(g.scope({ baseline }));
  const m = g.money;

  return (
    <Panel
      id="econ"
      className="span-6"
      title={
        outcomes.data
          ? outcomeHeadline(outcomes.data.rows, outcomes.data.baseline, m.locale)
          : "Outcome economics"
      }
      note="Per transaction. Net is the value or penalty, less the cost to serve."
      tools={
        <SelectField
          label="Compared with"
          name="baseline"
          value={baseline}
          options={BASELINES.map((b) => ({ value: b, label: label(b, g.labels) }))}
          onChange={(v) =>
            setParams((prev) => {
              const next = new URLSearchParams(prev);
              next.set("baseline", v);
              return next;
            })
          }
        />
      }
    >
      <Region
        query={outcomes}
        what="Outcome economics"
        skeleton={<SkeletonRows columns={6} rows={5} />}
        isEmpty={(o) => o.rows.length === 0}
      >
        {(o) => {
          const rows = [...o.rows].sort(
            (a, b) =>
              OUTCOMES.indexOf(a.outcome as (typeof OUTCOMES)[number]) -
              OUTCOMES.indexOf(b.outcome as (typeof OUTCOMES)[number]),
          );
          const max = Math.max(...rows.map((r) => Math.abs(r.avg_net)), 0);
          const worst = Math.max(
            ...rows
              .filter((r) => r.avg_net < 0 && r.outcome !== o.baseline)
              .map((r) => r.net_multiple ?? 0),
          );
          const exact = { scale: NO_SCALE };
          return (
            <ScrollX>
              <table className="tbl" style={{ minWidth: 540 }}>
                <thead>
                  <tr>
                    <th scope="col" style={{ width: "18%" }}>
                      Outcome
                    </th>
                    <th scope="col" className="r" style={{ width: "15%" }}>
                      Cost to serve
                    </th>
                    <th scope="col" className="r" style={{ width: "17%" }}>
                      Value or penalty
                    </th>
                    <th scope="col" style={{ width: "20%" }}>
                      <span className="visually-hidden">Net, drawn</span>
                    </th>
                    <th scope="col" className="r" style={{ width: "16%" }}>
                      Net
                    </th>
                    <th scope="col" className="r" style={{ width: "14%" }}>
                      vs {inline(label(o.baseline, g.labels))}
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => {
                    const versus =
                      r.outcome === o.baseline
                        ? "Base"
                        : r.avg_net >= 0
                          ? "Gain"
                          : times(r.net_multiple, m.locale);
                    return (
                      <tr key={r.outcome}>
                        <th scope="row">
                          <Swatch mark={outcomeMark(r.outcome)} />
                          <Link to={g.linkTo("/transactions", { outcome: r.outcome })}>
                            {label(r.outcome, g.labels)}
                          </Link>
                        </th>
                        <td className="r fig">{money(r.avg_cost, m, exact)}</td>
                        <td className="r fig">{money(r.avg_value, m, { ...exact, sign: true })}</td>
                        <td>
                          <DivBar value={r.avg_net} max={max} />
                        </td>
                        <td className="r fig">{money(r.avg_net, m, { ...exact, sign: true })}</td>
                        <td className="r fig">
                          {r.net_multiple === worst && r.avg_net < 0 && r.outcome !== o.baseline ? (
                            <strong>{versus}</strong>
                          ) : (
                            versus
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </ScrollX>
          );
        }}
      </Region>
    </Panel>
  );
}

function HandlingModes() {
  const g = useGlobal();
  const [params, setParams] = useSearchParams();
  const dims = useDimensions(g.scope());
  const journeys = useSummary(g.scope({ group_by: "journey" }));
  const list = dims.data?.journeys ?? [];
  // Default to the journey that loses the most: that is where routing matters.
  const losing = [...(journeys.data?.rows ?? [])]
    .filter((r) => r.key.journey)
    .sort((a, b) => a.totals.net - b.totals.net)[0]?.key.journey;
  const asked = params.get("mode_journey");
  const journey = asked && list.includes(asked) ? asked : (losing ?? list[0] ?? null);
  const modes = useHandlingModes(g.scope({ journey }));
  const m = g.money;
  const exact = { scale: NO_SCALE };
  const jName = journey ? label(journey, g.labels) : "All journeys";

  const recommended = modes.data?.rows.find((r) => r.recommended);
  const title = !modes.data
    ? "Handling modes"
    : recommended
      ? // when every mode loses money, the best one loses the least: never "returns"
        `${jName}: ${modeLabel(recommended.handling_mode, g.labels)} ${
          (recommended.totals.net_per_transaction ?? recommended.totals.net) < 0
            ? "loses the least per transaction"
            : "returns the most per transaction"
        }`
      : `${jName} is handled one way`;

  return (
    <Panel
      id="modes"
      className="span-6"
      title={title}
      note={
        modes.data &&
        `${jName}, ${count(
          modes.data.rows.reduce((s, r) => s + r.totals.count, 0),
          m.locale,
        )} transactions.${modes.data.rows.some((r) => r.handling_mode == null) ? ` ${NOT_HANDLED_NOTE}` : ""}`
      }
      tools={
        list.length > 0 && (
          <SelectField
            label="Journey"
            name="mode_journey"
            value={journey ?? ""}
            options={list.map((j) => ({ value: j, label: label(j, g.labels) }))}
            onChange={(v) =>
              setParams((prev) => {
                const next = new URLSearchParams(prev);
                next.set("mode_journey", v);
                return next;
              })
            }
          />
        )
      }
    >
      <Region
        query={modes}
        what="Handling modes"
        skeleton={<SkeletonRows columns={5} rows={3} />}
        isEmpty={(h) => h.rows.length === 0}
      >
        {(h) => (
          <ScrollX>
            <table className="tbl" style={{ minWidth: 460 }}>
              <thead>
                <tr>
                  <th scope="col" style={{ width: "38%" }}>
                    Handled by
                  </th>
                  <th scope="col" className="r" style={{ width: "16%" }}>
                    Count
                  </th>
                  <th scope="col" className="r" style={{ width: "14%" }}>
                    Success
                  </th>
                  <th scope="col" className="r" style={{ width: "16%" }}>
                    Per success
                  </th>
                  <th scope="col" className="r" style={{ width: "16%" }}>
                    Net
                  </th>
                </tr>
              </thead>
              <tbody>
                {h.rows.map((r) => (
                  <tr key={String(r.handling_mode)}>
                    <th scope="row">
                      {modeLabel(r.handling_mode, g.labels)}
                      {r.recommended && (
                        <>
                          {" "}
                          <Tag>Recommended</Tag>
                        </>
                      )}
                    </th>
                    <td className="r fig">
                      <Link
                        to={g.linkTo("/transactions", {
                          journey,
                          handling_mode: r.handling_mode,
                        })}
                      >
                        {count(r.totals.count, m.locale)}
                      </Link>
                    </td>
                    <td className="r fig">{percent(r.success_rate, m.locale)}</td>
                    <td className="r fig">{money(r.totals.cost_per_success, m, exact) || "n/a"}</td>
                    <td className="r fig">
                      {money(r.totals.net_per_transaction, m, { ...exact, sign: true })}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </ScrollX>
        )}
      </Region>
    </Panel>
  );
}
