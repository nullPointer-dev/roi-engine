/**
 * Flows (design/Coral-Flows.dc.html): a Sankey from the channel a customer used,
 * through the journey, to how it ended, sized by cost to serve, net return or
 * transactions; then the biggest leaks. Every link, node and row opens Transactions
 * with the same filters. Provisional outcomes count as on every page, and each link
 * and leak says how many are waiting for the judge or a person.
 */
import type { EChartsOption } from "echarts";
import { Link, useNavigate, useSearchParams } from "react-router";

import type { S } from "../api/client";
import { useFlows } from "../api/queries";
import { Chart, type ChartClick } from "../components/Chart";
import { Seg } from "../components/controls";
import { Bar, Swatch } from "../components/marks";
import { ScrollX } from "../components/ScrollX";
import { PageHead } from "../components/PageHead";
import { Panel } from "../components/Panel";
import { EmptyState, Region, SkeletonBlock, SkeletonRows } from "../components/states";
import { monthName } from "../lib/dates";
import {
  type Agg,
  figure,
  type FlowLink,
  flowLinks,
  flowTitle,
  keyOf,
  leaks,
  linkFilters,
  nameOf,
  NEEDS_REVIEW,
  OPEN,
  SIZES,
  type Size,
  sizeOf,
  tooltip,
} from "../lib/flows";
import { count, money, percent, scaleFor } from "../lib/format";
import { useGlobal } from "../lib/global";
import { label, outcomeMark } from "../lib/labels";
import { token, viz } from "../lib/viz";

const LEAKS = 8;

/** The theme colour of an outcome's node and link (looped argues in the signal colour). */
function outcomeColour(outcome: string): string {
  const mark = outcomeMark(outcome).replace("m-", "");
  return token(`--viz-${mark}`);
}

export function FlowsPage() {
  const g = useGlobal();
  const [params, setParams] = useSearchParams();
  const by = (SIZES.find((s) => s.value === params.get("by"))?.value ?? "cost") as Size;
  const flows = useFlows(g.scope());
  const month = g.period ? monthName(g.period, g.money.locale) : "this period";
  const measure = SIZES.find((s) => s.value === by)!.label.toLowerCase();
  return (
    <main className="page">
      <PageHead
        title="Flows"
        sub={`${month}’s ${measure}, from the channel a customer used, through the journey, to how it ended.`}
        tools={
          <Seg
            label="Size flows by"
            options={SIZES}
            value={by}
            onChange={(v) =>
              setParams((prev) => {
                const next = new URLSearchParams(prev);
                if (v === "cost") next.delete("by");
                else next.set("by", v);
                return next;
              })
            }
          />
        }
      />
      <div className="grid">
        <FlowPanel query={flows} by={by} month={month} />
        <LeaksPanel query={flows} />
      </div>
    </main>
  );
}

type FlowsQuery = ReturnType<typeof useFlows>;

function FlowPanel({ query, by, month }: { query: FlowsQuery; by: Size; month: string }) {
  const g = useGlobal();
  const navigate = useNavigate();
  const data = query.data;
  const links = data ? flowLinks(data.rows) : [];
  const outcomeName = (o: string) => (o === OPEN ? "Still open" : label(o, g.labels));
  const t = data?.total;
  const waiting = data?.provisional ?? 0;
  const note = t
    ? `${by === "net" ? `${money(t.net, g.money, { sign: true })} net return` : by === "cost" ? `${money(t.cost, g.money)} cost to serve` : `${count(t.count, g.money.locale)} transactions`} in ${month}. ${
        waiting > 0
          ? `${count(waiting, g.money.locale)} of ${month}’s ${count(t.count, g.money.locale)} transactions (${percent(t.count ? waiting / t.count : 0, g.money.locale, { digits: 1 })}) are provisional, waiting for the judge or a person; they count here as on every page. `
          : ""
      }Hover a band for its exact value; choose one to see its transactions.`
    : undefined;
  return (
    <Panel
      id="flow"
      className="span-12"
      title={data ? flowTitle(links, by, g.money, g.labels) : "Where the money flows"}
      note={note}
    >
      <Region
        query={query}
        what="Flows"
        skeleton={<SkeletonBlock lines={8} />}
        isEmpty={(d) => d.rows.length === 0}
        empty={<EmptyState title={`No transactions in ${month}`} />}
      >
        {(d) => (
          <FlowChart
            rows={d.rows}
            links={links}
            by={by}
            outcomeName={outcomeName}
            onOpen={(filters) => navigate(g.linkTo("/transactions", filters))}
            label={`Sankey of ${month}’s ${SIZES.find((s) => s.value === by)!.label.toLowerCase()} from channel to journey to how it ended. ${flowTitle(links, by, g.money, g.labels)}.`}
          />
        )}
      </Region>
      <Legend by={by} />
    </Panel>
  );
}

function FlowChart({
  rows,
  links,
  by,
  outcomeName,
  onOpen,
  label: aria,
}: {
  rows: S["FlowRow"][];
  links: FlowLink[];
  by: Size;
  outcomeName: (o: string) => string;
  onOpen: (filters: Record<string, string | undefined>) => void;
  label: string;
}) {
  const g = useGlobal();
  const v = viz();
  const shown = links.filter((l) => sizeOf(l.agg, by) > 0);
  // node ids carry their column, so a journey and a channel may share a name
  const id = (stage: number, key: string) => `${stage}:${key}`;
  const names = new Map<string, string>();
  const nodeFilter = new Map<string, Record<string, string | undefined>>();
  const order: string[] = [];
  const addNode = (stage: number, key: string, name: string, filter: Record<string, string>) => {
    const k = id(stage, key);
    if (names.has(k)) return;
    names.set(k, name);
    nodeFilter.set(k, filter);
    order.push(k);
  };
  // each node's own totals: a channel from its outgoing links, a journey from its
  // outgoing (every outcome), an outcome from its incoming
  const nodeAgg = new Map<string, Agg>();
  const addTo = (k: string, a: Agg) => {
    const t = nodeAgg.get(k) ?? { count: 0, cost: 0, net: 0, penalties: 0, provisional: 0 };
    t.count += a.count;
    t.cost += a.cost;
    t.net += a.net;
    t.penalties += a.penalties;
    t.provisional += a.provisional;
    nodeAgg.set(k, t);
  };
  for (const l of links) {
    if (l.stage === 0) addTo(id(0, l.source), l.agg);
    else {
      addTo(id(1, l.source), l.agg);
      addTo(id(2, l.target), l.agg);
    }
  }
  // one unit for every node's figure, as the design labels them (₹2.51L)
  const scale = scaleFor(
    [...nodeAgg.values()].map((a) => (by === "net" ? a.net : a.cost)),
    g.money.locale,
  );
  const nodeLabel = (k: string) => {
    const a = nodeAgg.get(k);
    return `${names.get(k) ?? k}${a ? `\n${figure(a, by, g.money, scale)}` : ""}`;
  };
  for (const l of shown) {
    if (l.stage === 0) {
      addNode(0, l.source, nameOf(l.source, g.labels), l.source ? { channel: l.source } : {});
      addNode(1, l.target, nameOf(l.target, g.labels), l.target ? { journey: l.target } : {});
    } else {
      addNode(1, l.source, nameOf(l.source, g.labels), l.source ? { journey: l.source } : {});
      addNode(
        2,
        l.target,
        outcomeName(l.target),
        l.target === OPEN ? { status: OPEN } : { outcome: l.target },
      );
    }
  }
  const linkColour = (l: FlowLink): { color: string; opacity: number } => {
    if (by === "net")
      return l.agg.net < 0
        ? { color: v.hi, opacity: 0.5 }
        : { color: token("--viz-link"), opacity: 0.3 };
    if (l.stage === 0) return { color: token("--viz-link"), opacity: 0.32 };
    return { color: outcomeColour(l.target), opacity: l.target === "looped" ? 0.5 : 0.3 };
  };
  const option: EChartsOption = {
    animation: false,
    tooltip: {
      trigger: "item",
      confine: true,
      formatter: (p: unknown) => {
        const q = p as { dataType?: string; dataIndex: number; name?: string };
        if (q.dataType === "edge") {
          const l = shown[q.dataIndex];
          return l ? tooltip(l, by, g.money, g.labels, outcomeName) : "";
        }
        return nodeLabel(q.name ?? "").replace("\n", ": ");
      },
    },
    series: [
      {
        type: "sankey",
        left: 8,
        right: 140,
        top: 8,
        // room under the last node, so a label pushed down by its neighbours is not cut off
        bottom: 36,
        nodeWidth: 14,
        // at least a two-line label apart (2 x lineHeight), so the smallest outcomes'
        // labels never run into each other
        nodeGap: 30,
        layoutIterations: 0,
        draggable: false,
        emphasis: { focus: "adjacency" },
        label: {
          color: v.ink,
          fontFamily: v.font,
          lineHeight: 14,
          formatter: (p: { name: string }) => nodeLabel(p.name),
        },
        // small outcomes sit close together: labels that would collide move down instead
        labelLayout: { moveOverlap: "shiftY" },
        data: order.map((k) => ({
          name: k,
          depth: Number(k.split(":")[0]),
          itemStyle: {
            color: k.startsWith("2:") ? outcomeColour(k.slice(2)) : token("--viz-node"),
          },
        })),
        links: shown.map((l) => ({
          source: id(l.stage, l.source),
          target: id(l.stage + 1, l.target),
          value: sizeOf(l.agg, by),
          lineStyle: { ...linkColour(l), curveness: 0.5 },
        })),
      },
    ],
  };
  const onClick = (p: ChartClick) => {
    if (p.dataType === "edge") {
      const l = shown[p.dataIndex];
      if (l) onOpen(linkFilters(l));
    } else if (p.dataType === "node") {
      const k = order[p.dataIndex];
      if (k) onOpen(nodeFilter.get(k) ?? {});
    }
  };
  const height = Math.max(420, Math.min(680, new Set(rows.map((r) => keyOf(r.journey))).size * 64));
  return <Chart option={option} height={height} label={aria} onClick={onClick} />;
}

function Legend({ by }: { by: Size }) {
  if (by === "net") {
    return (
      <div className="legend">
        <span>
          <Swatch mark="m-hi" />
          Loses money
        </span>
        <span>
          <Swatch mark="m-ctx" />
          Makes money
        </span>
      </div>
    );
  }
  return (
    <div className="legend">
      <span>
        <Swatch mark="m-ok" />
        Success
      </span>
      <span>
        <Swatch mark="m-hi" />
        Looped
      </span>
      <span>
        <Swatch mark="m-r1" />
        Wrong, errored or no answer
      </span>
      <span>
        <Swatch mark="m-ctx" />
        Channel to journey
      </span>
    </div>
  );
}

function LeaksPanel({ query }: { query: FlowsQuery }) {
  const g = useGlobal();
  const loc = g.money.locale;
  const all = query.data ? leaks(query.data.rows) : [];
  const top = all.slice(0, LEAKS);
  const worst = top[0];
  const title = worst
    ? `${nameOf(worst.journey, g.labels)} ending as ${label(worst.outcome, g.labels).toLowerCase()} is the biggest leak, ${money(worst.agg.net, g.money)} net`
    : "Biggest leaks";
  // one unit for the table's money, as the design's ₹0.78L
  const scale = scaleFor(
    top.flatMap((l) => [l.agg.cost, l.agg.penalties, l.agg.net]),
    loc,
  );
  const cash = (v: number) => money(v, g.money, { scale });
  const to = (l: (typeof all)[number], extra: Record<string, string> = {}) =>
    g.linkTo("/transactions", {
      ...(l.journey ? { journey: l.journey } : {}),
      ...(l.outcome === OPEN ? { status: OPEN } : { outcome: l.outcome }),
      ...extra,
    });
  return (
    <Panel
      id="leaks"
      className="span-12"
      title={title}
      note={`Cost to serve plus the penalty for how it ended, ranked by net loss${all.length > LEAKS ? `; the ${LEAKS} worst of ${count(all.length, loc)}` : ""}. Provisional transactions are waiting for the judge or a person.`}
    >
      <Region
        query={query}
        what="Leaks"
        skeleton={<SkeletonRows columns={8} rows={4} />}
        isEmpty={(d) => leaks(d.rows).length === 0}
        empty={<EmptyState title="Nothing lost money in this period" />}
      >
        {() => (
          <ScrollX>
            <table className="tbl">
              <thead>
                <tr>
                  <th scope="col">Journey</th>
                  <th scope="col">Ended as</th>
                  <th scope="col" className="r">
                    Transactions
                  </th>
                  <th scope="col" className="r">
                    Provisional
                  </th>
                  <th scope="col" className="r">
                    Cost to serve
                  </th>
                  <th scope="col" className="r">
                    Penalties
                  </th>
                  <th scope="col" style={{ width: "16%" }}>
                    Share of the worst
                  </th>
                  <th scope="col" className="r">
                    Net loss
                  </th>
                </tr>
              </thead>
              <tbody>
                {top.map((l) => (
                  <tr key={`${l.journey}:${l.outcome}`}>
                    <th scope="row">
                      <Link to={to(l)}>{nameOf(l.journey, g.labels)}</Link>
                    </th>
                    <td>
                      <Swatch mark={l.outcome === OPEN ? "m-ctx" : outcomeMark(l.outcome)} />
                      {l.outcome === OPEN ? "Still open" : label(l.outcome, g.labels)}
                    </td>
                    <td className="r fig">
                      <Link to={to(l)}>{count(l.agg.count, loc)}</Link>
                    </td>
                    <td className="r fig">
                      {l.agg.provisional > 0 ? (
                        <Link
                          to={to(l, { status: NEEDS_REVIEW })}
                          aria-label={`${count(l.agg.provisional, loc)} provisional, waiting for the judge or a person`}
                        >
                          {count(l.agg.provisional, loc)}
                        </Link>
                      ) : (
                        count(0, loc)
                      )}
                    </td>
                    <td className="r fig">{cash(l.agg.cost)}</td>
                    <td className="r fig">{cash(-l.agg.penalties)}</td>
                    <td>
                      <Bar
                        thin
                        share={worst ? l.agg.net / worst.agg.net : 0}
                        mark={l.outcome === "looped" ? "m-hi" : "m-r1"}
                      />
                    </td>
                    <td className="r fig">{cash(l.agg.net)}</td>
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
