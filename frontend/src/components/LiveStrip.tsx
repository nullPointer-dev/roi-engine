/**
 * Overview's live strip, while Live mode is on: this session's live transactions (how
 * many, their net return and ROI) and the latest few with receipt links. Live
 * transactions are dated now, so the strip says which period they count in, and the
 * page's figures refetch at most every 5 s while they arrive.
 */
import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { Link } from "react-router";

import { dayLabel, monthName } from "../lib/dates";
import { count, money, percent } from "../lib/format";
import { useGlobal } from "../lib/global";
import { label, outcomeMark } from "../lib/labels";
import { liveRoi, monthIn, useLive } from "../lib/live";
import { StatRow, Swatch } from "./marks";
import { Panel } from "./Panel";

/** At most one refetch of the page's figures per this many milliseconds. */
export const REFETCH_MS = 5000;

/** Queries whose figures live transactions change. */
const LIVE_KEYS = new Set([
  "summary",
  "timeseries",
  "outcomes",
  "insights",
  "drivers",
  "data-quality",
  "dimensions",
  "handling-modes",
  "flows",
  "transactions",
]);

/** Refetch the figures when live transactions arrive, at most every REFETCH_MS. */
function useThrottledRefetch(arrived: number) {
  const client = useQueryClient();
  const last = useRef(0);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => {
    if (arrived === 0) return;
    const refetch = () => {
      last.current = Date.now();
      timer.current = null;
      void client.invalidateQueries({
        predicate: (q) => LIVE_KEYS.has(String(q.queryKey[0])),
      });
    };
    const wait = REFETCH_MS - (Date.now() - last.current);
    if (wait <= 0) refetch();
    else if (!timer.current) timer.current = setTimeout(refetch, wait);
  }, [arrived, client]);
  useEffect(
    () => () => {
      if (timer.current) clearTimeout(timer.current);
    },
    [],
  );
}

export function LiveStrip() {
  const g = useGlobal();
  const live = useLive();
  const loc = g.money.locale;
  useThrottledRefetch(live.count);
  // with the demo clock, the server stamps them on the seeded window's last day
  const today = live.demoDay ? live.demoDay.slice(0, 7) : monthIn(g.timezone);
  const shown = g.period === today;
  const where = live.demoDay
    ? `Live transactions are stamped on ${dayLabel(live.demoDay, loc)} at the current time of day (the demo clock), so they count in ${monthName(today, loc)}`
    : `Live transactions are dated now, so they count in ${monthName(today, loc)}`;
  const status =
    live.status === "open"
      ? "Connected."
      : live.status === "retrying"
        ? "Reconnecting."
        : "Connecting.";
  const title =
    live.count === 0
      ? `Live: waiting for ${g.config.label}’s first transaction`
      : `Live: ${count(live.count, loc)} transactions this session, ${money(live.net, g.money, { sign: true })} net return`;
  return (
    <Panel
      id="live"
      className="span-12"
      title={title}
      note={
        <>
          {`${status} ${where}${shown ? ", the period shown here" : ""}. `}
          {!shown && g.months.includes(today) && (
            <Link to={g.linkTo("/", { period: today })}>Show {monthName(today, loc)}</Link>
          )}
        </>
      }
    >
      <StatRow
        items={[
          { label: "ROI", value: percent(liveRoi(live), loc) || "n/a" },
          { label: "Net return", value: money(live.net, g.money, { sign: true }) },
          { label: "Cost to serve", value: money(live.cost, g.money) },
          { label: "Transactions", value: count(live.count, loc) },
        ]}
      />
      {live.latest.length > 0 && (
        <ul className="live-list" aria-label="Latest live transactions">
          {live.latest.map((t) => (
            <li key={t.transaction_id}>
              <Link to={g.linkTo("/transactions", { period: today, txn: t.transaction_id })}>
                <Swatch mark={t.status === "open" ? "m-ctx" : outcomeMark(t.outcome)} />
                {t.status === "open" ? "Still open" : label(t.custom_label ?? t.outcome, g.labels)}
                {t.status === "needs_review"
                  ? ", waiting for the judge or a person"
                  : t.method === "judge"
                    ? ", decided by the judge"
                    : ""}
              </Link>
              <span className="fig">{money(t.net_value, g.money, { sign: true })}</span>
            </li>
          ))}
        </ul>
      )}
    </Panel>
  );
}
