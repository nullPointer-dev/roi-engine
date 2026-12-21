/**
 * The shell: one top bar with the wordmark, the tabs, and the industry and period
 * selects. It resolves the global filters from the URL (filling in defaults so the
 * URL is always shareable) and hands them to every page.
 */
import { useEffect, useMemo } from "react";
import { Link, NavLink, Outlet, useSearchParams } from "react-router";

import { useConfigs, useDataQuality, useDimensions, useReconciliation } from "../api/queries";
import { count } from "../lib/format";
import { monthLabel, monthName, monthRange } from "../lib/dates";
import {
  BUCKETS,
  compact,
  GLOBAL_PARAMS,
  GlobalContext,
  type Bucket,
  type Global,
} from "../lib/global";
import { LiveContext, useLiveStream } from "../lib/live";
import { TABS } from "../lib/tabs";
import { SelectField } from "./controls";
import { ScrollX } from "./ScrollX";
import { ResetNote } from "./ServerGate";
import { EmptyState, ErrorState, SkeletonBlock } from "./states";

function useResolvedGlobal(): {
  global: Global | null;
  state: "loading" | "error" | "none" | "ready";
  error: unknown;
  retry: () => void;
} {
  const [params, setParams] = useSearchParams();
  const configs = useConfigs();
  const industries = useMemo(() => (configs.data ?? []).filter((c) => c.published), [configs.data]);
  const asked = params.get("industry");
  const config = industries.find((c) => c.industry === asked) ?? industries[0];
  const industry = config?.industry;
  const dims = useDimensions({ industry }, Boolean(industry));
  const recon = useReconciliation(industry);

  const months = useMemo(() => dims.data?.months ?? [], [dims.data]);
  // Default to the latest month that has its bills (the story is told on settled
  // numbers), else the latest month with data.
  const billed = (recon.data?.periods ?? [])
    .filter((p) => p.actual > 0 && months.includes(p.period))
    .map((p) => p.period);
  const askedPeriod = params.get("period");
  const period =
    askedPeriod && months.includes(askedPeriod) ? askedPeriod : (billed.at(-1) ?? months.at(-1));
  const live = params.get("live") === "1";
  const askedBucket = params.get("bucket") as Bucket | null;
  const bucket: Bucket = askedBucket && BUCKETS.includes(askedBucket) ? askedBucket : "day";
  const resolved = Boolean(config) && dims.isSuccess && (recon.isSuccess || recon.isError);

  // Write the defaults into the URL, so what is on screen is what a shared link shows.
  useEffect(() => {
    if (!resolved || !industry) return;
    const wantPeriod = period ?? null;
    if (asked !== industry || (askedPeriod ?? null) !== wantPeriod) {
      setParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          next.set("industry", industry);
          if (wantPeriod) next.set("period", wantPeriod);
          else next.delete("period");
          return next;
        },
        { replace: true },
      );
    }
  }, [resolved, industry, period, asked, askedPeriod, setParams]);

  const global = useMemo<Global | null>(() => {
    if (!config || !industry || !resolved) return null;
    // The latest month may end before its last day: then it is a month to date. The
    // first month may start after its first day: then it starts where the data does.
    const lastDay = dims.data?.last_day ?? null;
    const firstDay = dims.data?.first_day ?? null;
    const full = period ? monthRange(period) : null;
    const range = full
      ? {
          from: firstDay && firstDay > full.from && firstDay <= full.to ? firstDay : full.from,
          to: lastDay && lastDay < full.to && lastDay >= full.from ? lastDay : full.to,
        }
      : null;
    const keep = compact({
      industry,
      period,
      bucket: bucket === "day" ? null : bucket,
      live: live ? "1" : null,
    });
    return {
      industries,
      industry,
      config,
      money: { currency: config.currency ?? "USD", locale: config.locale ?? "en-US" },
      labels: config.labels,
      timezone: config.timezone ?? "UTC",
      period: period ?? null,
      months,
      range,
      lastDay,
      bucket,
      live,
      linkTo: (path, extra = {}) => {
        const q = new URLSearchParams({ ...keep, ...compact(extra) }).toString();
        return q ? `${path}?${q}` : path;
      },
      scope: (extra = {}) => compact({ industry, ...(range ?? {}), ...extra }),
    };
  }, [config, industry, resolved, period, industries, months, bucket, live, dims.data]);

  if (configs.isError)
    return { global, state: "error", error: configs.error, retry: () => void configs.refetch() };
  if (dims.isError)
    return { global, state: "error", error: dims.error, retry: () => void dims.refetch() };
  if (configs.isSuccess && industries.length === 0) {
    return { global, state: "none", error: null, retry: () => undefined };
  }
  return { global, state: global ? "ready" : "loading", error: null, retry: () => undefined };
}

/** How many decisions wait for a person in the period, on the Review tab. */
function ReviewCount({ global }: { global: Global }) {
  const dq = useDataQuality(global.scope());
  if (!dq.data?.needs_review) return null;
  return (
    <span className="count" aria-label={`${dq.data.needs_review} waiting`}>
      {count(dq.data.needs_review, global.money.locale)}
    </span>
  );
}

function TopBar({ global }: { global: Global | null }) {
  const [, setParams] = useSearchParams();
  const link = (path: string) => (global ? global.linkTo(path) : path);

  const setGlobal = (key: (typeof GLOBAL_PARAMS)[number], value: string) =>
    setParams((prev) => {
      // A new industry has its own journeys, teams and months: drop every other filter
      // (Live mode stays as it was).
      const next = key === "industry" ? new URLSearchParams() : new URLSearchParams(prev);
      if (key === "industry" && prev.get("live") === "1") next.set("live", "1");
      if (value) next.set(key, value);
      else next.delete(key);
      return next;
    });

  return (
    <header className="topbar">
      <div className="topbar__in">
        <Link className="brand" to={link("/")} aria-label="ROI Engine, overview">
          ROI Engine
        </Link>
        <ScrollX as="nav" className="tabs" aria-label="Sections">
          {TABS.map((t) => (
            <NavLink key={t.path} className="tab" to={link(t.path)} end={t.path === "/"}>
              {t.label}
              {t.path === "/review" && global && <ReviewCount global={global} />}
            </NavLink>
          ))}
        </ScrollX>
        <div className="tools">
          {global && (
            <>
              <SelectField
                label="Industry"
                hideLabel
                name="industry"
                value={global.industry}
                options={global.industries.map((c) => ({ value: c.industry, label: c.label }))}
                onChange={(v) => setGlobal("industry", v)}
              />
              <SelectField
                label="Period"
                hideLabel
                name="period"
                value={global.period ?? ""}
                disabled={global.months.length === 0}
                options={
                  global.months.length
                    ? [...global.months].reverse().map((m) => ({
                        value: m,
                        label:
                          global.lastDay &&
                          global.lastDay < monthRange(m).to &&
                          global.lastDay >= `${m}-01`
                            ? `${monthName(m, global.money.locale)} to date`
                            : monthLabel(m, global.money.locale),
                      }))
                    : [{ value: "", label: "No data yet" }]
                }
                onChange={(v) => setGlobal("period", v)}
              />
              <button
                className="btn"
                type="button"
                aria-pressed={global.live}
                onClick={() => setGlobal("live", global.live ? "" : "1")}
              >
                Live
              </button>
            </>
          )}
        </div>
      </div>
    </header>
  );
}

/** The industry's live stream while Live is on, for every tab (Overview shows it). */
function LiveStream({
  industry,
  on,
  children,
}: {
  industry: string;
  on: boolean;
  children: React.ReactNode;
}) {
  const state = useLiveStream(industry, on);
  return <LiveContext.Provider value={state}>{children}</LiveContext.Provider>;
}

export function Shell() {
  const { global, state, error, retry } = useResolvedGlobal();
  return (
    <div className="app t-coral">
      <TopBar global={global} />
      <ResetNote />
      {state === "ready" && global ? (
        <GlobalContext.Provider value={global}>
          <LiveStream industry={global.industry} on={global.live}>
            <Outlet />
          </LiveStream>
        </GlobalContext.Provider>
      ) : (
        <main className="page">
          <section className="panel" aria-label="Loading">
            {state === "loading" && <SkeletonBlock lines={6} />}
            {state === "error" && <ErrorState what="Industries" error={error} onRetry={retry} />}
            {state === "none" && (
              <EmptyState title="No industries configured yet">
                Publish an industry config (for example with <code>roi config load</code>) and it
                appears here without a restart.
              </EmptyState>
            )}
          </section>
        </main>
      )}
    </div>
  );
}
