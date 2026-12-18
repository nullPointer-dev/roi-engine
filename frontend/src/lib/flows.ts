/**
 * Flows: channel to journey to outcome, from GET /roi/flows rows. Pure functions, so the
 * Sankey, its tooltips, the title and the biggest leaks are tested without a canvas.
 *
 * Provisional outcomes (decided, waiting for the judge or a person) count like every
 * other transaction, as on every page; each link says how many of its transactions
 * are provisional.
 */
import type { S } from "../api/client";
import { count, money, type Money, type Scale } from "./format";
import { headlineMoney } from "./headlines";
import { label, NOT_SET, type Labels } from "./labels";

export type Size = "cost" | "net" | "count";
export const SIZES: { value: Size; label: string }[] = [
  { value: "cost", label: "Cost to serve" },
  { value: "net", label: "Net return" },
  { value: "count", label: "Transactions" },
];

export const OPEN = "open";
export const NEEDS_REVIEW = "needs_review";

export type Agg = {
  count: number;
  cost: number;
  net: number;
  penalties: number;
  provisional: number;
};

/** A stage of the flow: 0 is channel to journey, 1 is journey to how it ended. */
export type FlowLink = { stage: 0 | 1; source: string; target: string; agg: Agg };

const zero = (): Agg => ({ count: 0, cost: 0, net: 0, penalties: 0, provisional: 0 });

function add(a: Agg, r: S["FlowRow"]): void {
  a.count += r.totals.count;
  a.cost += r.totals.cost;
  a.net += r.totals.net;
  a.penalties += r.totals.penalties;
  a.provisional += r.provisional;
}

/** A dimension value as a key: "" when the source did not send it. */
export const keyOf = (v: string | null | undefined): string => v ?? "";

/** Channel to journey (summed over outcomes) and journey to outcome (summed over channels). */
export function flowLinks(rows: S["FlowRow"][]): FlowLink[] {
  const first = new Map<string, FlowLink>();
  const second = new Map<string, FlowLink>();
  for (const r of rows) {
    const c = keyOf(r.channel);
    const j = keyOf(r.journey);
    const k1 = `${c}\u0000${j}`;
    const k2 = `${j}\u0000${r.outcome}`;
    if (!first.has(k1)) first.set(k1, { stage: 0, source: c, target: j, agg: zero() });
    if (!second.has(k2)) second.set(k2, { stage: 1, source: j, target: r.outcome, agg: zero() });
    add(first.get(k1)!.agg, r);
    add(second.get(k2)!.agg, r);
  }
  return [...first.values(), ...second.values()];
}

/** How wide a link is drawn: cost, the size of its net return, or its transactions. */
export function sizeOf(a: Agg, by: Size): number {
  if (by === "cost") return a.cost;
  if (by === "net") return Math.abs(a.net);
  return a.count;
}

/** A journey and how it ended, summed over channels, with what it lost. */
export type Leak = { journey: string; outcome: string; agg: Agg };

/** Journey and outcome segments that lose money, the worst first. */
export function leaks(rows: S["FlowRow"][]): Leak[] {
  return flowLinks(rows)
    .filter((l) => l.stage === 1 && l.agg.net < 0)
    .map((l) => ({ journey: l.source, outcome: l.target, agg: l.agg }))
    .sort((a, b) => a.agg.net - b.agg.net);
}

/** A dimension value for people: its config label, or "Not set". */
export function nameOf(v: string, labels: Labels): string {
  return v ? label(v, labels) : NOT_SET;
}

/** How an outcome reads after "into": loops, wrong answers, errors, no answer. */
export function intoPhrase(outcome: string, labels: Labels): string {
  const phrases: Record<string, string> = {
    looped: "loops",
    wrong: "wrong answers",
    errored: "errors",
    no_answer: "no answer",
  };
  return phrases[outcome] ?? label(outcome, labels).toLowerCase();
}

/**
 * The title, from the data: in cost or transaction mode, the journey that sends the
 * most into an outcome other than success; in net mode, the segment that loses most.
 */
export function flowTitle(links: FlowLink[], by: Size, m: Money, labels: Labels): string {
  const ended = links.filter((l) => l.stage === 1 && l.target !== "success" && l.target !== OPEN);
  if (by === "net") {
    const worst = [...ended].sort((a, b) => a.agg.net - b.agg.net)[0];
    if (!worst || worst.agg.net >= 0) return "Every journey makes money, however it ends";
    return `${nameOf(worst.source, labels)} ending in ${intoPhrase(worst.target, labels)} loses ${headlineMoney(-worst.agg.net, m)} net`;
  }
  const top = [...ended].sort((a, b) => sizeOf(b.agg, by) - sizeOf(a.agg, by))[0];
  if (!top || sizeOf(top.agg, by) <= 0) return "Every transaction ends in success";
  const what =
    by === "cost"
      ? `${headlineMoney(top.agg.cost, m)} of cost`
      : `${count(top.agg.count, m.locale)} transactions`;
  return `${nameOf(top.source, labels)} sends ${what} straight into ${intoPhrase(top.target, labels)}`;
}

/** A link's figure in the current mode: net return carries its sign. */
export function figure(a: Agg, by: Size, m: Money, scale?: Scale): string {
  if (by === "cost") return money(a.cost, m, { scale });
  if (by === "net") return money(a.net, m, { sign: true, scale });
  return count(a.count, m.locale);
}

/** A link's tooltip: its figure, then how many of its transactions are provisional. */
export function tooltip(
  l: FlowLink,
  by: Size,
  m: Money,
  labels: Labels,
  outcomeName: (o: string) => string,
): string {
  const from = nameOf(l.source, labels);
  const to = l.stage === 0 ? nameOf(l.target, labels) : outcomeName(l.target);
  const n = count(l.agg.count, m.locale);
  const waiting =
    l.agg.provisional > 0
      ? `${count(l.agg.provisional, m.locale)} of ${n} transactions are provisional, waiting for the judge or a person.`
      : `${n} transactions, none waiting for the judge or a person.`;
  return `${from} to ${to}: ${figure(l.agg, by, m)}. ${waiting}`;
}

/** The Transactions filters a link stands for. */
export function linkFilters(l: FlowLink): Record<string, string | undefined> {
  const out: Record<string, string | undefined> = {};
  if (l.stage === 0) {
    if (l.source) out.channel = l.source;
    if (l.target) out.journey = l.target;
  } else {
    if (l.source) out.journey = l.source;
    if (l.target === OPEN) out.status = OPEN;
    else out.outcome = l.target;
  }
  return out;
}
