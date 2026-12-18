/**
 * The global filters (industry, period, time bucket), kept in the URL so every
 * view is shareable. Everything industry-specific (currency, locale, labels,
 * timezone) comes from the industry's live config via GET /configs.
 */
import { createContext, useContext } from "react";

import type { S } from "../api/client";
import type { Money } from "./format";
import type { Labels } from "./labels";

export type Bucket = "day" | "week" | "month";
export const BUCKETS: Bucket[] = ["day", "week", "month"];

/** Query parameters that belong to the whole app; everything else is a page's own. */
export const GLOBAL_PARAMS = ["industry", "period", "bucket", "live"] as const;

export type Global = {
  industries: S["ConfigSummary"][];
  industry: string;
  config: S["ConfigSummary"];
  money: Money;
  labels: Labels;
  timezone: string;
  /** YYYY-MM, or null while the industry has no scored transactions. */
  period: string | null;
  months: string[];
  /** The API's date filters for the period; a month to date ends on its last day of data. */
  range: { from: string; to: string } | null;
  /** The latest day with transactions. */
  lastDay: string | null;
  bucket: Bucket;
  /** Live mode is on (live=1 in the URL): the industry's simulator streams to this tab. */
  live: boolean;
  /** A link to a page that keeps the global filters and adds `extra`. */
  linkTo: (path: string, extra?: Record<string, string | null | undefined>) => string;
  /** The API's filters for the industry and period, plus `extra`. */
  scope: (extra?: Record<string, string | null | undefined>) => Record<string, string>;
};

export const GlobalContext = createContext<Global | null>(null);

export function useGlobal(): Global {
  const g = useContext(GlobalContext);
  if (!g) throw new Error("useGlobal outside the shell");
  return g;
}

export function compact(params: Record<string, string | null | undefined>): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(params)) if (v != null && v !== "") out[k] = v;
  return out;
}
