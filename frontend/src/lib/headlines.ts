/**
 * Panel titles state the insight, not the metric. Each title is built from the data,
 * so it is true for whichever industry and period is on screen.
 */
import { bucketLabel, dayLabel } from "./dates";
import { money, NO_SCALE, percent, scaleFor, type Money } from "./format";

/** "Down 12.4% on October", or null when there is nothing to compare with. */
export function changePhrase(
  now: number,
  before: number | null | undefined,
  locale: string,
  against: string,
): string | null {
  if (before == null || before === 0) return null;
  const change = (now - before) / Math.abs(before);
  if (Math.abs(change) < 0.0005) return `Level with ${against}`;
  return `${change < 0 ? "Down" : "Up"} ${percent(Math.abs(change), locale, { digits: 1 })} on ${against}`;
}

const FRACTIONS: [number, string][] = [
  [1 / 10, "a tenth"],
  [1 / 5, "a fifth"],
  [1 / 4, "a quarter"],
  [1 / 3, "a third"],
  [2 / 5, "two fifths"],
  [1 / 2, "half"],
  [3 / 5, "three fifths"],
  [2 / 3, "two thirds"],
  [3 / 4, "three quarters"],
  [4 / 5, "four fifths"],
  [9 / 10, "nine tenths"],
];

/** A share in words when it is within 0.75 points of a simple fraction ("a quarter"), else a percentage. */
export function shareWords(share: number, locale: string): string {
  for (const [f, words] of FRACTIONS) if (Math.abs(share - f) <= 0.0075) return words;
  return percent(share, locale);
}

/** How the previous window was priced for the comparison (from the summary). */
export type PreviousBasis = { version: number | null; repriced: boolean } | null | undefined;

/** "October", or "October at v5 prices" when October was re-priced at the current version. */
export function comparedWith(before: string, basis: PreviousBasis): string {
  return basis?.repriced && basis.version != null
    ? `${before} at v${basis.version} prices`
    : before;
}

/** The change on the previous window like for like, then as booked when that differs:
 * "Down 2.2% on October at v5 prices; up 473.0% as booked". */
export function comparePhrase(
  now: number,
  like: number | null | undefined,
  booked: number | null | undefined,
  locale: string,
  before: string,
  basis: PreviousBasis,
): string | null {
  const main = changePhrase(now, like, locale, comparedWith(before, basis));
  if (!main || !basis?.repriced) return main;
  const asBooked = changePhrase(now, booked, locale, "");
  if (!asBooked) return main;
  const words = asBooked.replace(/ (on|with) $/, "");
  return `${main}; ${words.charAt(0).toLowerCase()}${words.slice(1)} as booked`;
}

/** A bucket on the trend. `days` and `of` mark a partial week at the period's edges. */
export type TrendPoint = { bucket: string; net: number; days?: number; of?: number };

export function isPartial(p: TrendPoint): boolean {
  return p.days !== undefined && p.of !== undefined && p.days < p.of;
}

/** Days of a week (starting Monday `bucket`) that fall inside [from, to]. */
export function weekDays(bucket: string, from: string, to: string): number {
  const day = 86_400_000;
  const start = Date.parse(`${bucket}T00:00:00Z`);
  const lo = Math.max(start, Date.parse(`${from}T00:00:00Z`));
  const hi = Math.min(start + 6 * day, Date.parse(`${to}T00:00:00Z`));
  return hi < lo ? 0 : Math.round((hi - lo) / day) + 1;
}

/**
 * The trend's title. When one bucket sits far below the rest it is named (the
 * point a reader should look at); otherwise the title gives the average.
 */
export function trendHeadline(
  points: TrendPoint[],
  m: Money,
  bucket: "day" | "week" | "month",
): { title: string; low: number | null; average: number | null } {
  if (points.length === 0)
    return { title: "No net return in this period", low: null, average: null };
  // A partial week is not comparable with full ones: it never sets the average or the low.
  const full = points.filter((p) => !isPartial(p));
  const compared = full.length ? full : points;
  const average = compared.reduce((s, p) => s + p.net, 0) / compared.length;
  let low = -1;
  points.forEach((p, i) => {
    if (compared.includes(p) && (low < 0 || p.net < (points[low]?.net ?? Infinity))) low = i;
  });
  const lowest = points[low];
  const nets = compared.map((p) => p.net);
  const spread = Math.max(...nets) - Math.min(...nets);
  const stands =
    lowest && compared.length >= 3 && average - lowest.net > 0.4 * Math.abs(average) && spread > 0;
  if (lowest && stands) {
    const when =
      bucket === "day"
        ? dayLabel(lowest.bucket, m.locale)
        : `the ${bucket} of ${bucketLabel(lowest.bucket, m.locale)}`;
    const verb = lowest.net < 0 ? "turned negative, to" : "fell to";
    return { title: `Net return ${verb} ${headlineMoney(lowest.net, m)} on ${when}`, low, average };
  }
  return {
    title: `Net return averaged ${headlineMoney(average, m)} a ${bucket}`,
    low: null,
    average,
  };
}

/**
 * Money in a title, short: its own compact unit from a thousand ("₹9.6K", "₹1.12L"),
 * whole units from a hundred ("−₹658"), exact below that.
 */
export function headlineMoney(value: number, m: Money): string {
  const abs = Math.abs(value);
  if (abs >= 1000) {
    return money(value, m, { scale: scaleFor([value], m.locale, 1000), compact: true });
  }
  return money(value, m, abs >= 100 ? { digits: 0, scale: NO_SCALE } : { scale: NO_SCALE });
}

/**
 * The series index a click on the trend means. A click on the marked point reports
 * the mark's own index (always 0), so it maps to the marked bucket instead.
 */
export function clickedIndex(
  params: { componentType?: string; dataIndex: number },
  marked: number | null,
): number | null {
  if (params.componentType === "markPoint") return marked;
  return params.dataIndex;
}

export type NetAnomaly = {
  day: string;
  value: number;
  cause: string | null;
  cause_share: number | null;
};

/**
 * The daily trend's title from the API's anomaly detection: the day net return broke
 * its trailing pattern, with what rose that day; otherwise the average.
 */
export function anomalyHeadline(
  points: TrendPoint[],
  anomaly: NetAnomaly | undefined,
  m: Money,
  causeName: (outcome: string) => string,
): { title: string; low: number | null; average: number | null; cause: string | null } {
  const base = trendHeadline(points, m, "day");
  const average = points.length ? points.reduce((s, p) => s + p.net, 0) / points.length : null;
  const i = anomaly ? points.findIndex((p) => p.bucket === anomaly.day) : -1;
  if (!anomaly || i < 0) {
    return {
      title: points.length
        ? `Net return averaged ${headlineMoney(average ?? 0, m)} a day`
        : base.title,
      low: null,
      average,
      cause: null,
    };
  }
  const verb = anomaly.value < 0 ? "turned negative, to" : "fell to";
  const cause =
    anomaly.cause && anomaly.cause_share != null
      ? `${causeName(anomaly.cause).toLowerCase()} rose to ${percent(anomaly.cause_share, m.locale, { digits: 1 })}`
      : null;
  return {
    title: `Net return ${verb} ${headlineMoney(anomaly.value, m)} on ${dayLabel(anomaly.day, m.locale)}`,
    low: i,
    average,
    cause,
  };
}
