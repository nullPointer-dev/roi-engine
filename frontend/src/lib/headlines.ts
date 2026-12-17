/**
 * Panel titles state the insight, not the metric. Each title is built from the data,
 * so it is true for whichever industry and period is on screen.
 */
import { bucketLabel, dayLabel } from "./dates";
import { money, percent, type Money } from "./format";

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

export type TrendPoint = { bucket: string; net: number };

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
  const average = points.reduce((s, p) => s + p.net, 0) / points.length;
  let low = 0;
  points.forEach((p, i) => {
    if (p.net < (points[low]?.net ?? Infinity)) low = i;
  });
  const lowest = points[low];
  const spread = Math.max(...points.map((p) => p.net)) - Math.min(...points.map((p) => p.net));
  const stands =
    lowest && points.length >= 3 && average - lowest.net > 0.4 * Math.abs(average) && spread > 0;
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

/** Money in a title: whole units once a figure passes 100, so "−₹658", not "−₹658.45". */
export function headlineMoney(value: number, m: Money): string {
  return money(value, m, Math.abs(value) >= 100 ? { digits: Math.abs(value) >= 1000 ? 2 : 0 } : {});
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
