/**
 * The Config page's price board: a config's value rules laid out as what each
 * ending is worth. Success-like prices that name a transaction type sit in a grid
 * (types by success column); everything else (failures, any-type prices, prices
 * narrowed to a channel) is a chip under it. A draft maps rule ids to new constants.
 */
import type { S } from "../api/client";
import { humanise, inline, label, type Labels } from "./labels";

export type PriceRule = S["ValueRuleUsage"];
export type Draft = Record<string, number>;

export type Chip = {
  id: string;
  rule: PriceRule;
  /** The draft bar's name for it: "Looped, any type", "Type a, success". */
  name: string;
  /** The chip's own label among the failures: "Looped on voice". */
  short: string;
  /** The constant in force (the draft's, if changed), or null for a formula. */
  value: number | null;
  live: number | null;
  /** A formula in words: "4.4% of order". */
  formula: string | null;
  changed: boolean;
  /** What it added up to in the period, with the draft value for a constant. */
  total: number;
  /** |total| over the largest |total| on the board, 0 to 1. */
  frac: number;
};

export type Board = {
  columns: { outcome: string; label: string }[];
  rows: { type: string; label: string; cells: (Chip | null)[] }[];
  others: Chip[];
  chips: Chip[];
};

/** "order_value * 0.044" reads "4.4% of order"; any other formula is shown as written. */
export function formulaWords(formula: string, labels: Labels = {}): string {
  const m =
    /^\s*([a-z_]\w*)\s*\*\s*([0-9.]+)\s*$/i.exec(formula) ??
    /^\s*([0-9.]+)\s*\*\s*([a-z_]\w*)\s*$/i.exec(formula);
  if (!m) return formula;
  const [field, factor] = /^[0-9.]/.test(m[1]!) ? [m[2]!, m[1]!] : [m[1]!, m[2]!];
  const pct = Math.round(Number(factor) * 100 * 100) / 100;
  const noun = labels[field] ?? humanise(field.replace(/_(value|amount|total)$/, ""));
  return `${pct}% of ${inline(noun).toLowerCase()}`;
}

function narrowing(r: Pick<PriceRule, "channel" | "journey" | "modality">, labels: Labels): string {
  let s = "";
  if (r.channel) s += ` on ${inline(label(r.channel, labels))}`;
  if (r.journey) s += ` in ${inline(label(r.journey, labels))}`;
  if (r.modality) s += ` by ${inline(label(r.modality, labels))}`;
  return s;
}

/** A value rule's name: "Looped on voice, any type", or "Type a, success". */
export function ruleName(r: PriceRule, labels: Labels = {}): string {
  const what = `${label(r.outcome, labels)}${narrowing(r, labels)}`;
  return r.type === "*" ? `${what}, any type` : `${label(r.type, labels)}, ${inline(what)}`;
}

/** A value rule's chip label: "Looped on voice", or "Type a, success". */
export function shortName(
  r: Pick<PriceRule, "type" | "outcome" | "channel" | "journey" | "modality">,
  labels: Labels = {},
): string {
  const what = `${label(r.outcome, labels)}${narrowing(r, labels)}`;
  return r.type === "*" ? what : `${label(r.type, labels)}, ${inline(what)}`;
}

/**
 * Lay out the rules. `outcomes` is the config's outcome list (custom labels carry
 * their canonical outcome); `types` its transaction types, in order.
 */
export function priceBoard(
  rules: PriceRule[],
  types: string[],
  outcomes: { label: string; outcome: string; custom: boolean }[],
  labels: Labels = {},
  draft: Draft = {},
): Board {
  const chips: Chip[] = rules.map((r) => {
    const live = r.constant ? Number(r.value) : null;
    const value = live == null ? null : (draft[r.id] ?? live);
    return {
      id: r.id,
      rule: r,
      name: ruleName(r, labels),
      short: shortName(r, labels),
      value,
      live,
      formula: r.constant ? null : formulaWords(String(r.value), labels),
      changed: live != null && value !== live,
      total: value == null ? r.total : value * r.count,
      frac: 0,
    };
  });
  const top = Math.max(0, ...chips.map((c) => Math.abs(c.total)));
  for (const c of chips) c.frac = top ? Math.min(1, Math.abs(c.total) / top) : 0;

  const columns = [
    { outcome: "success", label: label("success", labels) },
    ...outcomes
      .filter((o) => o.custom && o.outcome === "success")
      .map((o) => ({ outcome: o.label, label: label(o.label, labels) })),
  ];
  const cols = new Set(columns.map((c) => c.outcome));
  const cell = new Map<string, Chip>();
  for (const c of chips) {
    const r = c.rule;
    const key = `${r.type}|${r.outcome}`;
    if (
      r.type !== "*" &&
      types.includes(r.type) &&
      cols.has(r.outcome) &&
      !r.channel &&
      !r.journey &&
      !r.modality &&
      !cell.has(key)
    )
      cell.set(key, c);
  }
  const used = new Set([...cell.values()].map((c) => c.id));
  const rows = types
    .map((t) => ({
      type: t,
      label: label(t, labels),
      cells: columns.map((col) => cell.get(`${t}|${col.outcome}`) ?? null),
    }))
    .filter((row) => row.cells.some(Boolean));
  // a column nobody priced is left out
  const keep = columns.map((_, i) => rows.some((row) => row.cells[i] != null));
  return {
    columns: columns.filter((_, i) => keep[i]),
    rows: rows.map((row) => ({ ...row, cells: row.cells.filter((_, i) => keep[i]) })),
    others: chips.filter((c) => !used.has(c.id)),
    chips,
  };
}

/** The slider's ends and step for a constant: x2.5 to x0.5 for a penalty, x0.5 to x2 for a value. */
export function sliderRange(live: number): { min: number; max: number; step: number } | null {
  if (!live) return null;
  const step = Math.abs(live) >= 20 ? 5 : Math.abs(live) >= 2 ? 0.5 : 0.05;
  const snap = (v: number) => Math.round(Math.round(v / step) * step * 100) / 100;
  return live < 0
    ? { min: snap(live * 2.5), max: snap(live * 0.5), step }
    : { min: snap(live * 0.5), max: snap(live * 2), step };
}
