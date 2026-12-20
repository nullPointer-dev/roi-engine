/**
 * The pivot's dimensions and metrics, and the titles built from its cells. The
 * dimension list is the engine's (SPEC section 10); the values in each come from
 * the data via the API, never from here.
 */
import type { S } from "../api/client";
import { bucketLabel } from "./dates";
import { label, type Labels, modeLabel, NOT_SET } from "./labels";

export const DIMENSIONS = [
  { key: "journey", name: "Journey", plural: "journeys", filter: "journey" },
  { key: "channel", name: "Channel", plural: "channels", filter: "channel" },
  { key: "team", name: "Owner team", plural: "teams", filter: "team" },
  { key: "week", name: "Week", plural: "weeks", filter: "week" },
  {
    key: "transaction_type",
    name: "Transaction type",
    plural: "types",
    filter: "transaction_type",
  },
  { key: "handling_mode", name: "Handled by", plural: "handling modes", filter: "handling_mode" },
  { key: "modality", name: "Modality", plural: "modalities", filter: "modality" },
] as const;
export type Dim = (typeof DIMENSIONS)[number]["key"];

export function dim(key: string): (typeof DIMENSIONS)[number] {
  return DIMENSIONS.find((d) => d.key === key) ?? DIMENSIONS[0];
}

/** The API groups weeks as its time period. */
export function groupKey(d: Dim): string {
  return d === "week" ? "period" : d;
}

export const METRICS = [
  { key: "net_per_transaction", name: "Net per transaction", diverging: true },
  { key: "roi", name: "ROI", diverging: true },
  { key: "net", name: "Net total", diverging: true },
  { key: "cost_per_success", name: "Cost per success", diverging: false },
] as const;
export type Metric = (typeof METRICS)[number]["key"];

export function metricOf(t: S["TotalsOut"], m: Metric): number | null {
  return t[m];
}

export function valueLabel(d: Dim, value: string | null, labels: Labels, locale: string): string {
  if (d === "handling_mode") return modeLabel(value, labels);
  if (value == null) return NOT_SET;
  if (d === "week") return `Week of ${bucketLabel(value, locale)}`;
  return label(value, labels);
}

/** Heat class: seven steps around zero; within 5% of the largest figure counts as even. */
export function heat(value: number | null, max: number): string {
  if (value == null || max <= 0) return "";
  const r = value / max;
  if (Math.abs(r) < 0.05) return "h-z";
  const step = Math.abs(r) > 2 / 3 ? 3 : Math.abs(r) > 1 / 3 ? 2 : 1;
  return `h-${r < 0 ? "n" : "p"}${step}`;
}

export type Cell = { row: string | null; col: string | null; value: number | null };

/**
 * The pivot's title. Losses argue: a row that loses on every column is named first,
 * then the single worst cell. Cost per success names the most expensive cell.
 */
export function pivotHeadline(
  cells: Cell[],
  rows: Dim,
  cols: Dim,
  metric: Metric,
  name: (d: Dim, v: string | null) => string,
  fmt: (v: number) => string,
): string {
  const valued = cells.filter((c): c is Cell & { value: number } => c.value != null);
  if (valued.length === 0) return "Nothing to compare in this period";
  const plural = dim(cols).plural;
  if (metric === "cost_per_success") {
    const top = valued.reduce((a, b) => (b.value > a.value ? b : a));
    return `${name(rows, top.row)} on ${name(cols, top.col)} costs the most per success, ${fmt(top.value)}`;
  }
  const byRow = new Map<string | null, number[]>();
  for (const c of valued) byRow.set(c.row, [...(byRow.get(c.row) ?? []), c.value]);
  const colCount = new Set(valued.map((c) => c.col)).size;
  const everywhere = [...byRow.entries()].filter(
    ([, vs]) => vs.length === colCount && colCount > 1 && vs.every((v) => v < 0),
  );
  if (everywhere.length === 1 && everywhere[0]) {
    return `${name(rows, everywhere[0][0])} loses money on every ${dim(cols).name.toLowerCase()}`;
  }
  if (everywhere.length > 1) {
    const names = everywhere.map(([r]) => name(rows, r));
    return `${names.slice(0, -1).join(", ")} and ${names.at(-1)} lose money on every ${dim(cols).name.toLowerCase()}`;
  }
  const worst = valued.reduce((a, b) => (b.value < a.value ? b : a));
  if (worst.value < 0) {
    return `${name(rows, worst.row)} on ${name(cols, worst.col)} loses the most, ${fmt(worst.value)}`;
  }
  const best = valued.reduce((a, b) => (b.value > a.value ? b : a));
  return `Every cell makes money; ${name(rows, best.row)} on ${name(cols, best.col)} makes the most across ${plural}`;
}

/** Canonical outcome nouns for the outcome economics title. */
const NOUN: Record<string, [string, string]> = {
  success: ["a success", "successes"],
  wrong: ["a wrong outcome", "wrong outcomes"],
  looped: ["a loop", "loops"],
  errored: ["an error", "errors"],
  no_answer: ["an unanswered request", "unanswered requests"],
};

export function outcomeHeadline(
  rows: S["OutcomeEconomicsRow"][],
  baseline: string,
  locale: string,
): string {
  const worst = rows
    .filter((r) => r.outcome !== baseline && r.avg_net < 0 && r.net_multiple != null)
    .sort((a, b) => (b.net_multiple ?? 0) - (a.net_multiple ?? 0))[0];
  const base = NOUN[baseline]?.[0] ?? label(baseline);
  if (!worst || worst.net_multiple == null) return `How each outcome compares with ${base}`;
  const [one, many] = NOUN[worst.outcome] ?? [label(worst.outcome), label(worst.outcome)];
  const x = new Intl.NumberFormat(locale, { maximumFractionDigits: 1 }).format(worst.net_multiple);
  const lead = one.charAt(0).toUpperCase() + one.slice(1);
  if (worst.net_multiple <= 1) return `${lead} costs less than ${base}`;
  return `${lead} costs ${x} times ${base}, so fix ${many} first`;
}

/** The query as it stands for these dimensions: a response grouped otherwise is still loading. */
export function fresh<Q extends { data: S["SummaryOut"] | undefined; isPending: boolean }>(
  query: Q,
  groupBy: string[],
): Q {
  const got = query.data?.group_by ?? [];
  const same = got.length === groupBy.length && groupBy.every((d) => got.includes(d));
  return same || !query.data ? query : { ...query, data: undefined, isPending: true };
}
