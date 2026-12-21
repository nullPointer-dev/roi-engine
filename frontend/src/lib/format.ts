/**
 * Number formatting. Everything takes the reporting currency and locale from the
 * industry's config, so en-IN shows lakh and en-US shows thousands with no code
 * change. Negatives use the minus sign (U+2212), never a hyphen and never red.
 *
 * Naming rule: ROI is always a percentage (net return / cost to serve). Currency
 * amounts are "net return", "value", "cost": never ROI.
 */

export const MINUS = "−";

export type Money = { currency: string; locale: string };

/** A shared unit for a set of figures, e.g. lakh for a statement in INR. */
export type Scale = { divisor: number; suffix: string };

export const NO_SCALE: Scale = { divisor: 1, suffix: "" };

function withMinus(parts: Intl.NumberFormatPart[]): string {
  return parts.map((p) => (p.type === "minusSign" ? MINUS : p.value)).join("");
}

/** Below this, a panel's figures read in plain units: "$3,704.12", not "$3.70K". */
export const COMPACT_FROM = 100_000;

/**
 * The compact unit the locale would use for the largest figure: L or Cr for en-IN,
 * K, M or B for en-US. Below `from` (100,000 for a panel) there is no unit, so small
 * figures never read as fractions of a unit ("−$0.11K").
 */
export function scaleFor(
  values: Iterable<number | null | undefined>,
  locale: string,
  from: number = COMPACT_FROM,
): Scale {
  let max = 0;
  for (const v of values) if (v != null && Number.isFinite(v)) max = Math.max(max, Math.abs(v));
  if (max < Math.max(from, 1000)) return NO_SCALE;
  const parts = new Intl.NumberFormat(locale, {
    notation: "compact",
    maximumFractionDigits: 6,
  }).formatToParts(max);
  const suffix = parts
    .filter((p) => p.type === "compact")
    .map((p) => p.value)
    .join("");
  const shown = Number(
    parts
      .filter((p) => p.type === "integer" || p.type === "fraction" || p.type === "decimal")
      .map((p) => (p.type === "decimal" ? "." : p.value))
      .join(""),
  );
  if (!suffix || !shown) return NO_SCALE;
  const divisor = 10 ** Math.round(Math.log10(max / shown));
  return { divisor, suffix };
}

type MoneyOptions = {
  /** Show + on gains (tables of net figures). */
  sign?: boolean;
  /** A shared unit; by default each figure picks its own. */
  scale?: Scale;
  /** Fraction digits; defaults to 2. */
  digits?: number;
  /** For titles: drop trailing zeros ("₹9.6K"). */
  compact?: boolean;
};

/** A currency amount: "₹18.91L", "−₹158.48", "+$1.00". */
export function money(value: number | null | undefined, m: Money, opts: MoneyOptions = {}): string {
  if (value == null || !Number.isFinite(value)) return "";
  const scale = opts.scale ?? scaleFor([value], m.locale);
  const digits = opts.digits ?? 2;
  // Two decimals throughout, so figures in a panel line up ("₹1.60L" beside "₹1.54L");
  // only titles drop trailing zeros (`compact`).
  const minimum = opts.compact ? 0 : digits;
  const fmt = new Intl.NumberFormat(m.locale, {
    style: "currency",
    currency: m.currency,
    minimumFractionDigits: minimum,
    maximumFractionDigits: digits,
    signDisplay: opts.sign ? "exceptZero" : "auto",
  });
  const parts = fmt.formatToParts(value / scale.divisor);
  if (scale.suffix) {
    // The unit goes straight after the last digit: "₹18.91L", "$1.89M".
    let last = -1;
    parts.forEach((p, i) => {
      if (p.type === "integer" || p.type === "fraction") last = i;
    });
    parts.splice(last + 1, 0, { type: "literal", value: scale.suffix });
  }
  return withMinus(parts);
}

/** A bare number in a shared unit, for tables whose head states the unit ("in ₹ lakh"). */
export function amount(
  value: number | null | undefined,
  locale: string,
  scale: Scale,
  opts: { sign?: boolean; digits?: number } = {},
): string {
  if (value == null || !Number.isFinite(value)) return "";
  const digits = opts.digits ?? 2;
  return withMinus(
    new Intl.NumberFormat(locale, {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
      signDisplay: opts.sign ? "exceptZero" : "auto",
    }).formatToParts(value / scale.divisor),
  );
}

/** ROI or another ratio as a percentage: 1.06 -> "106%", -4.12 -> "−412%". */
export function percent(
  ratio: number | null | undefined,
  locale: string,
  opts: { sign?: boolean; digits?: number } = {},
): string {
  if (ratio == null || !Number.isFinite(ratio)) return "";
  return withMinus(
    new Intl.NumberFormat(locale, {
      style: "percent",
      minimumFractionDigits: opts.digits ?? 0,
      maximumFractionDigits: opts.digits ?? 0,
      signDisplay: opts.sign ? "exceptZero" : "auto",
    }).formatToParts(ratio),
  );
}

/** A share or an accuracy to one decimal: 98.8%. "100%" only when it is exactly n of n
 * (0.9984 is never rounded up to 100%: it reads ">99.9%"), and "0%" only when none. */
export function proportion(ratio: number | null | undefined, locale: string): string {
  if (ratio == null || !Number.isFinite(ratio)) return "";
  if (ratio >= 1) return percent(1, locale);
  if (ratio <= 0) return percent(0, locale);
  if (ratio >= 0.9995) return `>${percent(0.999, locale, { digits: 1 })}`;
  if (ratio < 0.0005) return `<${percent(0.001, locale, { digits: 1 })}`;
  return percent(ratio, locale, { digits: 1 });
}

/** A count: 48,210 (en-US) or 48,21,000 (en-IN). */
export function count(value: number | null | undefined, locale: string): string {
  if (value == null || !Number.isFinite(value)) return "";
  return withMinus(new Intl.NumberFormat(locale).formatToParts(value));
}

/** A multiple of a baseline: 3.2 -> "3.2×". */
export function times(value: number | null | undefined, locale: string): string {
  if (value == null || !Number.isFinite(value)) return "";
  return (
    withMinus(
      new Intl.NumberFormat(locale, {
        minimumFractionDigits: 1,
        maximumFractionDigits: 1,
      }).formatToParts(value),
    ) + "×"
  );
}

/** The unit's name for a note under a table: "₹ lakh", "$ thousands". */
export function unitName(scale: Scale, m: Money): string {
  const symbol =
    new Intl.NumberFormat(m.locale, { style: "currency", currency: m.currency })
      .formatToParts(0)
      .find((p) => p.type === "currency")?.value ?? m.currency;
  const names: Record<string, string> = {
    K: "thousands",
    L: "lakh",
    Cr: "crore",
    M: "millions",
    B: "billions",
  };
  return scale.suffix ? `${symbol} ${names[scale.suffix] ?? scale.suffix}` : symbol;
}
