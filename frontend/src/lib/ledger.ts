/**
 * The Transactions ledger's geometry and wording, kept pure so they can be tested: the
 * "decided by" path, a row's worth/cost/net bar, the receipt's waterfall, the shared
 * scale and the money strip's band labels.
 */

export type Node = "" | "is-done" | "is-dec" | "is-wait";

/** Rule, classifier, judge, person: which ones ran, which one decided, which one waits. */
export function pathFor(method: string, status: string): { nodes: Node[]; label: string } {
  if (status === "needs_review" && method === "judge")
    return { nodes: ["is-done", "is-done", "is-done", "is-wait"], label: "Needs a person" };
  if (status === "needs_review" && method === "ml")
    return { nodes: ["is-done", "is-done", "is-wait", ""], label: "Needs the judge" };
  switch (method) {
    case "rule":
      return { nodes: ["is-dec", "", "", ""], label: "Rule" };
    case "ml":
      return { nodes: ["is-done", "is-dec", "", ""], label: "Classifier" };
    case "judge":
      return { nodes: ["is-done", "is-done", "is-dec", ""], label: "Judge" };
    case "human":
      return { nodes: ["is-done", "is-done", "is-done", "is-dec"], label: "Person" };
    default:
      return { nodes: ["is-dec", "", "", ""], label: "Fallback" };
  }
}

export type Scale = { lo: number; hi: number };

/** One scale for every row: from below zero (or the smallest value or net) to the largest
 * value, so zero is always on it. */
export function scaleOf(rows: { outcome_value: number; net_value: number }[]): Scale {
  const lo = Math.min(0, ...rows.map((r) => Math.min(r.outcome_value, r.net_value)));
  const hi = Math.max(0, ...rows.map((r) => r.outcome_value));
  return { lo, hi: hi > lo ? hi : lo + 1 };
}

/** A position on the scale, in percent, clamped to its ends. */
export function at(v: number, s: Scale): number {
  const c = Math.max(s.lo, Math.min(s.hi, v));
  return ((c - s.lo) / (s.hi - s.lo)) * 100;
}

/** A row's bar: the value or penalty from zero, the cost from net up to value, the tick at
 * net, the zero line. All in percent of the row's width. */
export function barOf(value: number, net: number, s: Scale) {
  const zero = at(0, s);
  const v = at(value, s);
  const n = at(net, s);
  return {
    zero,
    gCls: value >= 0 ? "is-val" : "is-pen",
    gLeft: Math.min(zero, v),
    gWidth: Math.abs(v - zero),
    cLeft: Math.min(n, v),
    cWidth: Math.abs(v - n),
    tick: n,
  };
}

export type WfLine = { amount: number; provenance: string };
export type WfSeg = { left: number; width: number; from: number; to: number };

/** The waterfall: the value or penalty from zero, then each cost taken off in turn, then
 * net from zero, all on one scale through every running total. The last running total is
 * the net; no width is negative. */
export function waterfall(value: number, lines: WfLine[], net: number) {
  let run = value;
  const steps = lines.map((l) => {
    const from = run;
    run = from - l.amount;
    return { from, to: run, measured: l.provenance === "measured" };
  });
  const points = [0, value, net, ...steps.map((s) => s.to)];
  const lo = Math.min(...points);
  const hi = Math.max(...points);
  const span = hi - lo || 1;
  const pos = (v: number) => ((v - lo) / span) * 100;
  const seg = (a: number, b: number): WfSeg => ({
    left: pos(Math.min(a, b)),
    width: Math.abs(pos(b) - pos(a)),
    from: a,
    to: b,
  });
  return {
    value: seg(0, value),
    costs: steps.map((s) => ({ ...seg(s.from, s.to), measured: s.measured })),
    net: seg(0, net),
    end: run,
  };
}

/** A band of net return in words: "−₹100 to −₹90", "₹0 to +₹10". */
export function bandRange(lo: number, hi: number, fmt: (v: number) => string): string {
  const one = (v: number) => (v === 0 ? fmt(0).replace(/^[+−-]/, "") : fmt(v));
  return `${one(lo)} to ${one(hi)}`;
}

/** A bar's height in px: its share of the biggest band's money, at least 2 px when the
 * band holds any transactions. */
export function barHeight(net: number, count: number, maxAbs: number, full = 108): number {
  if (!count || !maxAbs) return 0;
  return Math.max(2, (Math.abs(net) / maxAbs) * full);
}
