/**
 * The Config page's words for a config's parts: the files it is built on, its cost
 * drivers and their rates, and its price changes between versions. Everything comes
 * from the resolved config; names are humanised, never looked up from a fixed list.
 */
import type { S } from "../api/client";
import { money, NO_SCALE, scaleFor, type Money } from "./format";
import { humanise, inline, label, type Labels } from "./labels";
import { formulaWords, shortName } from "./prices";

/** A word with no vowel is an initialism: "llm" reads "LLM", "l1" reads "L1". */
function word(w: string): string {
  return /^[^aeiouy]+$/i.test(w) && /[a-z]/i.test(w) ? w.toUpperCase() : w;
}

function words(name: string): string {
  return name
    .split(/[_\s]+/)
    .filter(Boolean)
    .map(word)
    .join(" ");
}

/** "_shared/llm_pricing@v7" reads "shared LLM pricing v7"; "_modalities/chat@v2" reads "chat v2". */
export function libWords(ref: string): string {
  const [path = ref, version] = ref.split("@");
  const [kind, name = kind ?? ""] = path.replace(/^_/, "").split("/");
  const shown = kind === "shared" ? `shared ${words(name)}` : words(name);
  return version ? `${shown} ${version}` : shown;
}

/** "A", "A and B", "A, B and C". */
export function listWords(items: string[]): string {
  if (items.length < 2) return items.join("");
  return `${items.slice(0, -1).join(", ")} and ${items.at(-1)}`;
}

type SignalLabel = string | { noun?: string | null; verb?: string | null };

/** A driver signal in words: its config label, else "compute_ms" reads "compute time". */
export function signalWords(
  signal: string,
  signalLabels: Record<string, SignalLabel> = {},
): string {
  const own = signalLabels[signal];
  if (typeof own === "string") return own;
  if (own?.noun) return own.noun;
  const base = signal.replace(/_ms$/, "_time").replace(/_s$/, "_time");
  const text = words(base);
  return /[A-Z]/.test(text.split(" ")[0] ?? "") ? text : text.toLowerCase();
}

/** A compact amount for a rate or a bill: "₹71K", "₹3.40L", "$0.024". */
export function compactMoney(v: number, m: Money): string {
  if (Math.abs(v) < 1) {
    return new Intl.NumberFormat(m.locale, {
      style: "currency",
      currency: m.currency,
      minimumFractionDigits: 2,
      maximumFractionDigits: 4,
    }).format(v);
  }
  const scale = scaleFor([v], m.locale, 1000);
  const whole = Number.isInteger(v / scale.divisor);
  return money(v, m, { scale, compact: whole });
}

function unitWords(per: number | null | undefined, signal: string | null | undefined): string {
  if (per && per >= 1_000_000) return "a million";
  if (per && per >= 1000) return "a thousand";
  const s = signal ?? "";
  if (/minutes?$/.test(s)) return "a minute";
  if (/_ms$/.test(s)) return "a millisecond";
  if (/(_s|_seconds?)$/.test(s)) return "a second";
  if (/hours?$/.test(s)) return "an hour";
  return "a unit";
}

type Driver = {
  name: string;
  label?: string | null;
  category?: string | null;
  type?: string | null;
  signal?: string | null;
  rate?: number | null;
  per?: number | null;
  amount?: number | null;
  currency?: string | null;
  pool?: string | null;
};

type Pool = {
  name: string;
  label?: string | null;
  method?: string | null;
  driver_signal?: string | null;
  estimate_monthly?: number | null;
  currency?: string | null;
};

export type DriverRow = {
  name: string;
  label: string;
  rate: string;
  detail: string;
  kind: "m" | "a" | "f";
  inherited: boolean;
};

type Resolved = {
  cost_drivers?: Driver[];
  cost_pools?: Pool[];
  signal_labels?: Record<string, SignalLabel>;
  classification?: {
    ml?: {
      judge?: {
        models?: string[];
        price_in?: number | null;
        price_out?: number | null;
        currency?: string | null;
      } | null;
    } | null;
  };
};

/** The cost drivers in words, plus the LLM judge when the config has one. */
export function driverRows(
  resolved: Resolved,
  m: Money,
  inherited: string[] = [],
  labels: Labels = {},
): DriverRow[] {
  const pools = new Map((resolved.cost_pools ?? []).map((p) => [p.name, p]));
  const rows: DriverRow[] = (resolved.cost_drivers ?? []).map((d) => {
    const category = humanise(d.category ?? "");
    const own = { ...m, currency: d.currency ?? m.currency };
    const base = {
      name: d.name,
      label: d.label ?? label(d.name, labels),
      inherited: inherited.includes(d.name),
    };
    if (d.type === "allocated") {
      const pool = d.pool ? pools.get(d.pool) : undefined;
      const bill = pool?.estimate_monthly;
      const from = inline(pool?.label ?? label(d.pool ?? "", labels));
      const how =
        pool?.method === "equal_split"
          ? `split evenly from the ${from}`
          : pool?.method === "weighted"
            ? `split from the ${from} by weight`
            : pool?.driver_signal
              ? `split from the ${from} by ${signalWords(pool.driver_signal, resolved.signal_labels)}`
              : `split from the ${from}`;
      return {
        ...base,
        rate: bill
          ? `${compactMoney(bill, { ...m, currency: pool?.currency ?? m.currency })} a month`
          : "",
        detail: `${category}, ${how}`,
        kind: "a" as const,
      };
    }
    const amount = d.type === "fixed" ? (d.amount ?? d.rate) : d.rate;
    const rate =
      amount == null
        ? d.type === "rate_by_key"
          ? "by key"
          : ""
        : d.type === "fixed"
          ? `${compactMoney(amount, own)} a transaction`
          : `${compactMoney(amount, own)} ${unitWords(d.per, d.signal)}`;
    return {
      ...base,
      rate,
      detail: `${category}, measured per transaction`,
      kind: amount === 0 ? ("f" as const) : ("m" as const),
    };
  });
  const judge = resolved.classification?.ml?.judge;
  if (judge) {
    const free = !judge.price_in && !judge.price_out;
    const n = judge.models?.length ?? 0;
    const count = ["No", "One", "Two", "Three", "Four", "Five", "Six"][n] ?? String(n);
    rows.push({
      name: "judge",
      label: "The LLM judge",
      rate: free
        ? money(0, m, { scale: NO_SCALE, compact: true })
        : `${compactMoney(judge.price_in ?? 0, { ...m, currency: judge.currency ?? m.currency })} a million in`,
      detail: `${count} ${free ? "free " : ""}${n === 1 ? "model reads" : "models read"} the unsure replies`,
      kind: free ? "f" : "m",
      inherited: false,
    });
  }
  return rows;
}

/** One price change in words: "Looped −₹70 → −₹90", "Looped on voice, new: −₹130". */
export function changeWords(c: S["PriceChangeOut"], m: Money, labels: Labels = {}): string {
  if (c.kind === "pricing") return `${libWords(c.what)} ${c.old ?? "none"} → ${c.new ?? "none"}`;
  const price = (v: number | string | null | undefined, bill = false) =>
    v == null
      ? ""
      : typeof v === "string"
        ? formulaWords(v, labels)
        : bill
          ? compactMoney(v, m)
          : money(v, m, { scale: NO_SCALE, sign: true, compact: Number.isInteger(v) });
  let name: string;
  if (c.kind === "value_rule") {
    const r = (c.rule ?? {}) as {
      type?: string | null;
      outcome?: string;
      channel?: string | null;
      journey?: string | null;
      modality?: string | null;
    };
    name = shortName(
      {
        type: r.type ?? "*",
        outcome: r.outcome ?? c.what,
        channel: r.channel ?? null,
        journey: r.journey ?? null,
        modality: r.modality ?? null,
      },
      labels,
    );
  } else {
    name = c.label ?? label(c.what, labels);
  }
  const bill = c.kind === "pool";
  const tail = bill ? " a month" : "";
  if (c.old == null) return `${name}, new: ${price(c.new, bill)}${tail}`;
  if (c.new == null) return `${name}, removed`;
  if (c.kind === "driver") return `${name} ${c.old} → ${c.new}`;
  return `${name} ${price(c.old, bill)} → ${price(c.new, bill)}${tail}`;
}
