/** Words for a receipt: the evidence behind a rule, and a cost line's units and rate. */
import { MINUS, money, type Money, NO_SCALE } from "./format";
import { humanise } from "./labels";

const SYMBOLS: Record<string, string> = {
  eq: "=",
  neq: "≠",
  gt: ">",
  gte: "≥",
  lt: "<",
  lte: "≤",
  in: "in",
};

function value(v: unknown, locale: string): string {
  if (typeof v === "number") {
    return new Intl.NumberFormat(locale, { maximumFractionDigits: 2 })
      .format(v)
      .replace("-", MINUS);
  }
  if (typeof v === "boolean") return v ? "true" : "false";
  if (Array.isArray(v)) return v.map((x) => value(x, locale)).join(", ");
  return v == null ? "missing" : String(v);
}

export type Evidence = {
  field: string;
  op: string;
  value: unknown;
  actual: unknown;
  held: boolean;
};

/** "loop_score 0.91 ≥ 0.85": the value the transaction had, against the rule's. */
export function evidenceText(e: Evidence, locale: string): string {
  if (e.op === "exists") return e.held ? `${e.field} is present` : `${e.field} is missing`;
  return `${e.field} ${value(e.actual, locale)} ${SYMBOLS[e.op] ?? e.op} ${value(e.value, locale)}`;
}

/** Generic unit words a signal name may carry, and how a receipt writes them. */
const UNITS: [RegExp, string][] = [
  [/^(minutes|mins|min)$/, "min"],
  [/^(hours|hrs|hr)$/, "h"],
  [/^ms$/, "ms"],
  [/^(seconds|secs)$/, "s"],
  [/^(tokens|pages|calls|requests|messages|units|items|kg)$/, ""],
];

/** The unit a signal counts, from a unit word anywhere in its name. */
export function unitOf(signal: string | null | undefined): string {
  if (!signal) return "units";
  for (const part of signal.toLowerCase().split("_")) {
    for (const [re, short] of UNITS) if (re.test(part)) return short || part;
  }
  return humanise(signal).toLowerCase();
}

/**
 * "4.3 min × ₹13.48", or for tiny rates "136,949 tokens at $0.15 per million": the
 * rate in the line's own currency.
 */
export function unitsText(
  units: number,
  rate: number,
  signal: string | null | undefined,
  m: Money,
): string {
  const n = new Intl.NumberFormat(m.locale, { maximumFractionDigits: 1 }).format(units);
  const unit = unitOf(signal);
  if (rate >= 0.01) return `${n} ${unit} × ${money(rate, m, { scale: NO_SCALE })}`;
  for (const [per, name] of [
    [1_000, "thousand"],
    [1_000_000, "million"],
  ] as const) {
    if (rate * per >= 0.01) {
      return `${n} ${unit} at ${money(rate * per, m, { scale: NO_SCALE })} per ${name}`;
    }
  }
  return `${n} ${unit}`;
}
