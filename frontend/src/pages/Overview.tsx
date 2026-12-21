/**
 * Overview (design/Coral-Overview.dc.html): the period's statement down to net
 * return with ROI leading the stat row, how transactions ended, and the trend.
 * The ranked fixes and the anomaly mark arrive with insights in Phase 4.
 */
import type { EChartsOption } from "echarts";
import { Link, useNavigate, useSearchParams } from "react-router";

import type { S } from "../api/client";
import {
  useDataQuality,
  useDimensions,
  useDrivers,
  useInsights,
  useOutcomes,
  useSummary,
  useTimeseries,
  useWeekly,
} from "../api/queries";
import { Chart } from "../components/Chart";
import { Seg } from "../components/controls";
import { Mix, Settled, StatRow, Swatch } from "../components/marks";
import { PageHead } from "../components/PageHead";
import { Panel } from "../components/Panel";
import { Statement } from "../components/Statement";
import { LiveStrip } from "../components/LiveStrip";
import { EmptyState, Region, SkeletonBlock } from "../components/states";
import { UploadEvents } from "../components/UploadEvents";
import {
  bucketLabel,
  dayLabel,
  monthName,
  monthRange,
  previousMonth,
  previousWindow,
  rangeLabel,
} from "../lib/dates";
import {
  amount,
  count,
  money,
  type Money,
  NO_SCALE,
  percent,
  scaleFor,
  unitName,
} from "../lib/format";
import { type Bucket, BUCKETS, useGlobal } from "../lib/global";
import {
  anomalyHeadline,
  comparedWith,
  comparePhrase,
  shareWords,
  clickedIndex,
  headlineMoney,
  isPartial,
  type TrendPoint,
  trendHeadline,
  weekDays,
} from "../lib/headlines";
import { humanise, inline, label, outcomeMark, OUTCOMES } from "../lib/labels";
import { viz } from "../lib/viz";

export function OverviewPage() {
  const g = useGlobal();
  if (!g.period || !g.range) return <NoDataYet />;
  const month = monthName(g.period, g.money.locale);
  // the window the API compares with: the month before, or for a month to date the
  // same days of it ("1 to 15 November")
  const before = previousWindow(g.period, g.range, g.money.locale);
  return <Overview month={month} before={before} range={g.range} />;
}

function Overview({
  month,
  before,
  range,
}: {
  month: string;
  before: string;
  range: { from: string; to: string };
}) {
  const g = useGlobal();
  const [params, setParams] = useSearchParams();
  const basis = useSummary(g.scope()).data?.previous_basis;
  // no comparison when the previous month has no transactions
  const hasBefore = g.period != null && g.months.includes(previousMonth(g.period));

  const setBucket = (b: Bucket) =>
    setParams((prev) => {
      const next = new URLSearchParams(prev);
      if (b === "day") next.delete("bucket");
      else next.set("bucket", b);
      return next;
    });

  return (
    <main className="page">
      <PageHead
        title="Overview"
        sub={`${g.config.label} transactions from ${rangeLabel(range.from, range.to, g.money.locale)}${
          hasBefore ? `, compared with ${comparedWith(before, basis)}` : ""
        }.`}
        tools={
          <Seg
            label="Time bucket"
            options={BUCKETS.map((b) => ({ value: b, label: humanise(b) }))}
            value={g.bucket}
            onChange={setBucket}
          />
        }
      />
      <div className="grid">
        {g.live && <LiveStrip />}
        <StatementPanel month={month} before={before} />
        <FixesPanel month={month} />
        <WeeklyPanel />
        <TrendPanel month={month} key={params.get("bucket") ?? "day"} />
        <OutcomesPanel month={month} />
      </div>
    </main>
  );
}

/** The latest complete week in a paragraph (make summarise-week): written by a free model
 * from the API's figures, every number checked, or the figures' own template. Shown only
 * once it has been written. */
function WeeklyPanel() {
  const g = useGlobal();
  const weekly = useWeekly(g.industry);
  const w = weekly.data;
  if (!w) return null;
  // its own dates, apart from the period on screen: the latest complete week
  const week = rangeLabel(w.week_from, w.week_to, g.money.locale, { year: false });
  const by =
    w.written_by === "model" && w.model
      ? `Written by ${w.model} from the API’s figures; every number in it was checked against them.`
      : `Written from the API’s figures by a template${w.note ? `: ${w.note}` : ""}.`;
  return (
    <Panel id="weekly" title={`The latest complete week: ${week}`} note={by} className="span-12">
      <p className="prose">{w.text}</p>
    </Panel>
  );
}

function NoDataYet() {
  const g = useGlobal();
  return (
    <main className="page">
      <PageHead title="Overview" />
      <section className="panel" aria-labelledby="nodata">
        <h2 id="nodata" className="visually-hidden">
          No data
        </h2>
        <EmptyState
          title="No transactions scored yet"
          action={<UploadEvents locale={g.money.locale} />}
        >
          {`${g.industry} v${g.config.live_version ?? g.config.latest_version} is loaded. Send events to the ingest endpoint or upload a CSV, and the first scores appear here within a minute.`}
        </EmptyState>
      </section>
    </main>
  );
}

function versionsPhrase(industry: string, versions: number[] | undefined): string | null {
  if (!versions?.length) return null;
  const vs = versions.map((v) => `v${v}`);
  const list = vs.length > 1 ? `${vs.slice(0, -1).join(", ")} and ${vs.at(-1)}` : vs[0];
  return `Scored with ${industry} config ${list}`;
}

function StatementPanel({ month, before }: { month: string; before: string }) {
  const g = useGlobal();
  const summary = useSummary(g.scope());
  const drivers = useDrivers(g.scope());
  const dims = useDimensions(g.scope());
  const dq = useDataQuality(g.scope());
  const provenance = dq.data?.cost_by_provenance ?? {};
  const settled = (provenance.estimated ?? 0) === 0 && (provenance.allocated ?? 0) > 0;
  // What the bills settle: the allocated share of cost (as Costs shows it); the rest
  // is measured per transaction, so "reconciled" alone would overclaim.
  const costTotal = Object.values(provenance).reduce((a, v) => a + v, 0);
  const billed = costTotal ? (provenance.allocated ?? 0) / costTotal : 0;
  const billedPct = percent(billed, g.money.locale);

  return (
    <Panel
      id="statement"
      className="span-7"
      title={`${month} statement`}
      note={[
        versionsPhrase(g.industry, dims.data?.config_versions),
        summary.data?.total.open
          ? `${count(summary.data.total.open, g.money.locale)} still open carry their cost so far`
          : null,
      ]
        .filter(Boolean)
        .join(". ")}
      tools={
        dq.data &&
        (settled ? (
          <Settled>
            {billedPct === percent(1, g.money.locale)
              ? "Reconciled to invoices"
              : `Bills reconciled: ${billedPct} of cost; the rest measured per transaction`}
          </Settled>
        ) : (
          <span className="note">Estimated until the bills arrive</span>
        ))
      }
    >
      <Region query={summary} what="The statement" skeleton={<SkeletonBlock lines={6} />}>
        {(s) => <StatementBody s={s} before={before} drivers={drivers.data?.rows ?? []} />}
      </Region>
    </Panel>
  );
}

/** "Cloud compute, LLM output tokens and speech to text": a category's top drivers by amount. */
function topDrivers(rows: S["DriverRow"][], category: string): string | null {
  const names = rows
    .filter((r) => r.category === category && r.amount > 0)
    .slice(0, 3)
    .map((r, i) => {
      const name = r.label ?? humanise(r.driver);
      return i === 0 ? name : inline(name);
    });
  if (!names.length) return null;
  return names.length > 1
    ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`
    : (names[0] ?? null);
}

function StatementBody({
  s,
  before,
  drivers,
}: {
  s: S["SummaryOut"];
  before: string;
  drivers: S["DriverRow"][];
}) {
  const g = useGlobal();
  const t = s.total;
  const scale = scaleFor([t.gains, t.infra, t.labour, t.penalties, t.net], g.money.locale);
  const fmt = (v: number) => money(v, g.money, { scale });
  const top = Math.max(t.gains, t.infra, t.labour, Math.abs(t.penalties), Math.abs(t.net), 1);
  const failed = t.count - t.successes - t.open;
  const share = (v: number) => (t.cost ? percent(v / t.cost, g.money.locale) : null);

  return (
    <>
      <Statement
        lines={[
          {
            key: "value",
            label: "Value created",
            detail: `${count(t.successes, g.money.locale)} successful transactions`,
            figure: fmt(t.gains),
            share: t.gains / top,
            mark: "m-main",
          },
          {
            key: "infra",
            label: "Infra",
            detail:
              topDrivers(drivers, "infra") ??
              (share(t.infra) && `${share(t.infra)} of the cost to serve`),
            figure: fmt(-t.infra),
            share: t.infra / top,
            mark: "m-ctx",
          },
          {
            key: "labour",
            label: "Labour",
            detail:
              topDrivers(drivers, "labour") ??
              (share(t.labour) && `${share(t.labour)} of the cost to serve`),
            figure: fmt(-t.labour),
            share: t.labour / top,
            mark: "m-ctx",
          },
          {
            key: "penalties",
            label: "Penalties",
            detail: `${count(failed, g.money.locale)} transactions that failed`,
            figure: fmt(t.penalties),
            share: Math.abs(t.penalties) / top,
            mark: "m-hi",
          },
        ]}
        total={{
          key: "net",
          label: "Net return",
          detail: comparePhrase(
            t.net,
            s.previous?.count ? s.previous.net : null,
            s.previous_as_booked?.count ? s.previous_as_booked.net : null,
            g.money.locale,
            before,
            s.previous_basis,
          ),
          figure: fmt(t.net),
          share: Math.abs(t.net) / top,
          mark: t.net < 0 ? "m-hi" : "m-main",
        }}
      />
      <StatRow
        items={[
          { label: "ROI", value: percent(t.roi, g.money.locale) || "n/a" },
          { label: "Cost to serve", value: money(t.cost, g.money, { scale }) },
          {
            label: "Cost per success",
            value: money(t.cost_per_success, g.money, { scale: NO_SCALE }) || "n/a",
          },
          {
            label: "Transactions",
            value: <Link to={g.linkTo("/transactions")}>{count(t.count, g.money.locale)}</Link>,
          },
        ]}
      />
    </>
  );
}

/** "A quarter of the 7,076 transactions in the Billing journey repeat a step twice or
 * more; the 7,076 together lost ₹1.84L in November." The API writes the conditions. */
function fixSentence(s: S["ScenarioOut"], month: string, m: Money): string {
  const n = count(s.segment_count, m.locale);
  const result = `${s.segment_net < 0 ? "lost" : "returned"} ${headlineMoney(Math.abs(s.segment_net), m)} in ${month}`;
  if (!s.trigger) return `The ${n} transactions ${s.segment} ${result}.`;
  const share = shareWords(s.trigger_share, m.locale);
  return `${share.charAt(0).toUpperCase()}${share.slice(1)} of the ${n} transactions ${s.segment} ${s.trigger}; the ${n} together ${result}.`;
}

/** Fix these first: the config's scenarios by saving, then the days that broke the pattern. */
function FixesPanel({ month }: { month: string }) {
  const g = useGlobal();
  const insights = useInsights(g.scope());
  const m = g.money;
  const whole = g.range && g.range.to === monthRange(g.period ?? "").to;
  // The heading fits what is shown: fixes with their savings, days that broke the
  // pattern, or both.
  const shown = insights.data;
  const anyFix = shown?.scenarios.some((s) => s.saving > 0) ?? false;
  const anyDay = shown?.anomalies.some((a) => a.metric === "net") ?? false;
  const title = anyFix || !anyDay ? "Fix these first" : "Look into these days";
  const note = !shown
    ? undefined
    : anyFix && anyDay
      ? `Savings re-scored on ${month}’s transactions, then the days when net return broke its pattern`
      : anyFix
        ? `Savings re-scored on ${month}’s transactions`
        : anyDay
          ? `Days in ${month} when net return broke from its usual range`
          : undefined;
  return (
    <Panel id="first" className="span-5" title={title} note={note}>
      <Region
        query={insights}
        what="Fixes"
        skeleton={<SkeletonBlock lines={6} />}
        isEmpty={(i) =>
          !i.scenarios.some((s) => s.saving > 0) && !i.anomalies.some((a) => a.metric === "net")
        }
        empty={<EmptyState title={`Nothing stands out in ${month}`} />}
      >
        {(i) => {
          const fixes = i.scenarios.filter((s) => s.saving > 0).slice(0, 2);
          const days = i.anomalies.filter((a) => a.metric === "net").slice(0, 3 - fixes.length);
          return (
            <ol className="actions">
              {fixes.map((s) => (
                <li key={s.id}>
                  <div className="actions__fig fig">
                    {headlineMoney(s.saving, m)}
                    <small>{whole ? "a month" : "in this period"}</small>
                  </div>
                  <div>
                    <h3>{s.title}</h3>
                    <p>{fixSentence(s, month, m)}</p>
                    {s.segment_filters && (
                      <p className="links">
                        <Link to={g.linkTo("/transactions", s.segment_filters)}>
                          See the {count(s.segment_count, m.locale)} transactions
                        </Link>
                      </p>
                    )}
                  </div>
                </li>
              ))}
              {days.map((a) => (
                <li key={`${a.metric}-${a.day}`}>
                  <div className="actions__fig fig">
                    {a.cause_share != null
                      ? percent(a.cause_share, m.locale, { digits: 1 })
                      : headlineMoney(a.value, m)}
                    <small>
                      {a.cause ? `${inline(label(a.cause, g.labels))} on ` : "on "}
                      {bucketLabel(a.day, m.locale)}
                    </small>
                  </div>
                  <div>
                    <h3>
                      {a.cause
                        ? `Find out why ${inline(label(a.cause, g.labels))} rose on ${dayLabel(a.day, m.locale)}`
                        : `Look into ${dayLabel(a.day, m.locale)}`}
                    </h3>
                    <p>
                      {a.cause && a.cause_baseline != null
                        ? `${label(a.cause, g.labels)} runs at ${percent(a.cause_baseline, m.locale, { digits: 1 })} on a normal day. `
                        : ""}
                      Net return fell to {headlineMoney(a.value, m)} against{" "}
                      {headlineMoney(a.baseline, m)} usually, flagged at a z-score of{" "}
                      {new Intl.NumberFormat(m.locale, { maximumFractionDigits: 1 }).format(
                        Math.abs(a.z),
                      )}
                      .
                    </p>
                    <p className="links">
                      <Link to={g.linkTo("/transactions", { from: a.day, to: a.day })}>
                        See that day
                      </Link>
                    </p>
                  </div>
                </li>
              ))}
            </ol>
          );
        }}
      </Region>
    </Panel>
  );
}

function OutcomesPanel({ month }: { month: string }) {
  const g = useGlobal();
  const outcomes = useOutcomes(g.scope());
  return (
    <Panel
      id="ended"
      className="span-5"
      title={`How ${month}’s transactions ended`}
      note="Net impact is the value or penalty, less the cost to serve"
    >
      <Region
        query={outcomes}
        what="Outcomes"
        skeleton={<SkeletonBlock lines={6} />}
        isEmpty={(o) => o.rows.length === 0 && o.open.count === 0}
      >
        {(o) => {
          // Closed transactions by outcome, then the open ones, which have no outcome yet
          // and carry only their cost so far.
          const rows = [
            ...[...o.rows]
              .sort(
                (a, b) =>
                  OUTCOMES.indexOf(a.outcome as (typeof OUTCOMES)[number]) -
                  OUTCOMES.indexOf(b.outcome as (typeof OUTCOMES)[number]),
              )
              .map((r) => ({
                key: r.outcome,
                name: label(r.outcome, g.labels),
                mark: outcomeMark(r.outcome),
                count: r.count,
                share: r.share,
                net: r.total_net,
                link: { outcome: r.outcome },
              })),
            ...(o.open.count
              ? [
                  {
                    key: "open",
                    name: "Still open",
                    mark: "m-ctx",
                    count: o.open.count,
                    share: o.open.share,
                    net: -o.open.cost,
                    link: { status: "open" },
                  },
                ]
              : []),
          ];
          const scale = scaleFor(
            rows.map((r) => r.net),
            g.money.locale,
          );
          return (
            <>
              <Mix
                label={rows
                  .map((r) => `${r.name} ${percent(r.share, g.money.locale, { digits: 1 })}`)
                  .join(", ")}
                parts={rows.map((r) => ({ key: r.key, mark: r.mark, share: r.share }))}
              />
              <table className="tbl">
                <thead>
                  <tr>
                    <th scope="col" style={{ width: "34%" }}>
                      Outcome
                    </th>
                    <th scope="col" className="r" style={{ width: "24%" }}>
                      Transactions
                    </th>
                    <th scope="col" className="r" style={{ width: "16%" }}>
                      Share
                    </th>
                    <th scope="col" className="r" style={{ width: "26%" }}>
                      Net impact
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.key}>
                      <th scope="row">
                        <Swatch mark={r.mark} />
                        {r.name}
                      </th>
                      <td className="r fig">
                        <Link to={g.linkTo("/transactions", r.link)}>
                          {count(r.count, g.money.locale)}
                        </Link>
                      </td>
                      <td className="r fig">{percent(r.share, g.money.locale, { digits: 1 })}</td>
                      <td className="r fig">{money(r.net, g.money, { scale, sign: true })}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          );
        }}
      </Region>
    </Panel>
  );
}

function TrendPanel({ month }: { month: string }) {
  const g = useGlobal();
  const navigate = useNavigate();
  // Days and weeks within the period; months across all the data, since one month is one point.
  const monthly = g.bucket === "month";
  const series = useTimeseries({
    ...(monthly ? { industry: g.industry } : g.scope()),
    period: g.bucket,
  });
  const range = g.range;
  const points: TrendPoint[] = (series.data?.points ?? []).map((p) => ({
    bucket: p.bucket,
    net: p.totals.net,
    ...(g.bucket === "week" && range
      ? { days: weekDays(p.bucket, range.from, range.to), of: 7 }
      : {}),
  }));
  // Daily: the day the API's anomaly detection flagged. Weekly and monthly: the lowest
  // full bucket, as anomalies are found on days.
  const insights = useInsights(g.scope());
  const anomaly =
    g.bucket === "day" ? insights.data?.anomalies.find((a) => a.metric === "net") : undefined;
  const head =
    g.bucket === "day"
      ? anomalyHeadline(points, anomaly, g.money, (o) => label(o, g.labels))
      : { ...trendHeadline(points, g.money, g.bucket), cause: null };
  const scale = scaleFor(
    points.map((p) => p.net),
    g.money.locale,
  );

  // Each point opens its transactions: a day or week as its own filter, a month as the period.
  const open = (i: number) => {
    const p = points[i];
    if (!p) return;
    if (g.bucket === "day") navigate(g.linkTo("/transactions", { from: p.bucket, to: p.bucket }));
    else if (g.bucket === "week") navigate(g.linkTo("/transactions", { week: p.bucket }));
    else navigate(g.linkTo("/transactions", { period: p.bucket }));
  };

  return (
    <Panel
      id="trend"
      className="span-7"
      title={series.data ? head.title : "Net return over time"}
      note={`${humanise(g.bucket === "day" ? "daily" : `${g.bucket}ly`)} net return in ${unitName(scale, g.money)}. The flat rule is ${monthly ? "the" : `${month}’s`} average${g.bucket === "week" ? " of full weeks; * marks a partial week, left out of the comparison" : ""}. Choose a point to see its transactions.`}
    >
      <Region
        query={series}
        what="The trend"
        skeleton={<SkeletonBlock lines={8} />}
        isEmpty={(s) => s.points.length === 0}
      >
        {() => (
          <>
            <Chart
              height={240}
              label={`${head.title}. ${points.length} points.`}
              option={trendOption(points, head, g.money.locale, scale, (v) => money(v, g.money))}
              onClick={(params) => {
                const i = clickedIndex(params, head.low);
                if (i !== null) open(i);
              }}
            />
            <table className="visually-hidden">
              <caption>Net return by {g.bucket}</caption>
              <tbody>
                {points.map((p) => (
                  <tr key={p.bucket}>
                    <th scope="row">{pointLabel(p, g.money.locale)}</th>
                    <td>{money(p.net, g.money, { scale })}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        )}
      </Region>
    </Panel>
  );
}

/** "2 Nov", or "30 Nov, 1 of 7 days" for a partial week. */
function pointLabel(p: TrendPoint, locale: string): string {
  const name = bucketLabel(p.bucket, locale);
  return isPartial(p) ? `${name}, ${p.days} of ${p.of} days` : name;
}

function trendOption(
  points: TrendPoint[],
  head: { low: number | null; average: number | null; cause: string | null },
  locale: string,
  scale: ReturnType<typeof scaleFor>,
  fmt: (v: number) => string,
): EChartsOption {
  const v = viz();
  const text = { color: v.label, fontFamily: v.font, fontSize: 13 };
  const low = head.low !== null ? points[head.low] : undefined;
  // Whole units on the axis, unless the largest figure is under 10 of them.
  const top = Math.max(...points.map((p) => Math.abs(p.net)), 0) / scale.divisor;
  const axisDigits = top < 10 ? 1 : 0;
  return {
    animation: false,
    grid: { left: 8, right: 24, top: 28, bottom: 8, containLabel: true },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "line", lineStyle: { color: v.base } },
      backgroundColor: v.halo,
      borderColor: v.grid,
      textStyle: { color: v.ink, fontFamily: v.font },
      formatter: (items) => {
        const first = Array.isArray(items) ? items[0] : items;
        const p = first ? points[first.dataIndex] : undefined;
        return p ? `${pointLabel(p, locale)}<br/>Net return ${fmt(p.net)}` : "";
      },
    },
    xAxis: {
      type: "category",
      data: points.map((p) =>
        isPartial(p) ? `${bucketLabel(p.bucket, locale)}*` : bucketLabel(p.bucket, locale),
      ),
      boundaryGap: false,
      axisLine: { lineStyle: { color: v.base } },
      axisTick: { show: false },
      axisLabel: { ...text, hideOverlap: true },
    },
    yAxis: {
      type: "value",
      splitLine: { lineStyle: { color: v.grid, type: "solid" } },
      axisLabel: {
        ...text,
        formatter: (n: number) => amount(n, locale, scale, { digits: axisDigits }),
      },
    },
    series: [
      {
        type: "line",
        name: "Net return",
        // A partial week is drawn as a hollow point, so it reads as not like the others.
        data: points.map((p) =>
          isPartial(p)
            ? { value: p.net, symbol: "emptyCircle", symbolSize: 8, itemStyle: { color: v.ctx } }
            : p.net,
        ),
        symbol: "none",
        showAllSymbol: true,
        symbolSize: 10,
        lineStyle: { color: v.main, width: 2 },
        itemStyle: { color: v.main },
        markLine:
          head.average === null
            ? undefined
            : {
                silent: true,
                symbol: "none",
                lineStyle: { color: v.ctx, type: "solid", width: 1 },
                label: {
                  ...text,
                  position: "insideEndTop",
                  textBorderColor: v.halo,
                  textBorderWidth: 4,
                  formatter: `average ${amount(head.average, locale, scale, { digits: 1 })}`,
                },
                data: [{ yAxis: head.average }],
              },
        markPoint: low
          ? {
              symbol: "circle",
              symbolSize: 10,
              itemStyle: { color: v.halo, borderColor: v.hi, borderWidth: 2.5 },
              label: {
                show: true,
                position: "right",
                color: v.ink,
                fontFamily: v.font,
                fontWeight: 600,
                fontSize: 13,
                textBorderColor: v.halo,
                textBorderWidth: 4,
                formatter: [
                  `${amount(low.net, locale, scale, { digits: 1 })} on ${bucketLabel(low.bucket, locale)}`,
                  ...(head.cause ? [head.cause] : []),
                ].join("\n"),
              },
              data: [{ name: "lowest", coord: [head.low ?? 0, low.net] }],
            }
          : undefined,
      },
    ],
    textStyle: { fontFamily: v.font },
  };
}
