/** Periods and dates, in the industry's locale and timezone. */

/** "2026-11" -> the first and last day, as the API's from and to. */
export function monthRange(month: string): { from: string; to: string } {
  const [y, m] = month.split("-").map(Number) as [number, number];
  const last = new Date(Date.UTC(y, m, 0)).getUTCDate();
  return { from: `${month}-01`, to: `${month}-${String(last).padStart(2, "0")}` };
}

function utcDate(day: string): Date {
  return new Date(`${day.length === 7 ? `${day}-01` : day}T00:00:00Z`);
}

/** "2026-11" -> "November 2026". */
export function monthLabel(month: string, locale: string): string {
  return new Intl.DateTimeFormat(locale, {
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  }).format(utcDate(month));
}

/** "2026-11" -> "November". */
export function monthName(month: string, locale: string): string {
  return new Intl.DateTimeFormat(locale, { month: "long", timeZone: "UTC" }).format(utcDate(month));
}

/** "2026-10" for "2026-11". */
export function previousMonth(month: string): string {
  const [y, m] = month.split("-").map(Number) as [number, number];
  const d = new Date(Date.UTC(y, m - 2, 1));
  return `${d.getUTCFullYear()}-${String(d.getUTCMonth() + 1).padStart(2, "0")}`;
}

/** "2026-11-22" -> "22 Nov". A month bucket gives "Nov 2026". */
export function bucketLabel(bucket: string, locale: string): string {
  if (bucket.length === 7) {
    return new Intl.DateTimeFormat(locale, {
      month: "short",
      year: "numeric",
      timeZone: "UTC",
    }).format(utcDate(bucket));
  }
  return new Intl.DateTimeFormat(locale, {
    day: "numeric",
    month: "short",
    timeZone: "UTC",
  }).format(utcDate(bucket));
}

/** "2026-11-22" -> "22 November". */
export function dayLabel(day: string, locale: string): string {
  return new Intl.DateTimeFormat(locale, { day: "numeric", month: "long", timeZone: "UTC" }).format(
    utcDate(day),
  );
}

/**
 * "1 to 30 November 2026" in en-IN, "November 1 to 30, 2026" in en-US: the start day
 * goes next to the end date's own day, so the locale's order holds.
 */
export function rangeLabel(
  from: string,
  to: string,
  locale: string,
  opts: { year?: boolean } = {},
): string {
  const a = utcDate(from);
  const b = utcDate(to);
  const full = new Intl.DateTimeFormat(locale, {
    day: "numeric",
    month: "long",
    year: opts.year === false ? undefined : "numeric",
    timeZone: "UTC",
  });
  if (from.slice(0, 7) !== to.slice(0, 7)) {
    const start = new Intl.DateTimeFormat(locale, {
      day: "numeric",
      month: "long",
      timeZone: "UTC",
    }).format(a);
    return `${start} to ${full.format(b)}`;
  }
  const startDay = String(a.getUTCDate());
  return full
    .formatToParts(b)
    .map((p) => (p.type === "day" ? `${startDay} to ${p.value}` : p.value))
    .join("");
}

/**
 * The window a period is compared with, as the API picks it: the month before
 * ("October"), or for a month to date the same days of the month before ("1 to 15
 * November"), never a whole month it is not compared with.
 */
export function previousWindow(
  period: string,
  range: { from: string; to: string } | null,
  locale: string,
): string {
  const before = previousMonth(period);
  const month = monthRange(period);
  if (!range || range.from !== month.from || range.to >= month.to) {
    return monthName(before, locale);
  }
  const last = monthRange(before).to;
  const day = String(Number(range.to.slice(8, 10))).padStart(2, "0");
  const end = `${before}-${day}` < last ? `${before}-${day}` : last;
  if (end === last) return monthName(before, locale);
  return rangeLabel(`${before}-01`, end, locale, { year: false });
}

/** An instant in the industry's timezone: "30 November 2026 at 18:42". */
export function instantLabel(iso: string, locale: string, timeZone: string): string {
  const d = new Date(iso);
  const day = new Intl.DateTimeFormat(locale, {
    day: "numeric",
    month: "long",
    year: "numeric",
    timeZone,
  }).format(d);
  const time = new Intl.DateTimeFormat(locale, {
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
    timeZone,
  }).format(d);
  return `${day} at ${time}`;
}

/** A real calendar day as YYYY-MM-DD: "2026-13-45" and "soon" are not. */
export function isDay(value: string): boolean {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
  const d = new Date(`${value}T00:00:00Z`);
  return !Number.isNaN(d.getTime()) && d.toISOString().slice(0, 10) === value;
}
