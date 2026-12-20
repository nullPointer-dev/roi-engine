/**
 * Live mode: the industry's simulated transactions as the API scores them, over
 * server-sent events. The stream opens on STREAM_BASE: the API's own URL on the deploy
 * (a static site's rewrite may buffer or cut a long response), same-origin /api behind
 * nginx. EventSource reconnects on its own after a drop (the server asks for 3 s).
 */
import { createContext, useContext, useEffect, useReducer } from "react";

import { STREAM_BASE } from "../api/client";

export type LiveTxn = {
  transaction_id: string;
  industry: string;
  ts: string;
  outcome: string;
  custom_label: string | null;
  status: string;
  method: string;
  cost_to_serve: number;
  net_value: number;
  roi: number | null;
  currency: string;
};

export type LiveStatus = "off" | "connecting" | "open" | "retrying";

export type LiveState = {
  status: LiveStatus;
  /** This session's live transactions for the industry: their count and sums. */
  count: number;
  cost: number;
  net: number;
  /** Newest first, at most LATEST. */
  latest: LiveTxn[];
  /** Every session transaction's cost and net, so an update (the judge decided it)
   * corrects the sums. */
  seen: Record<string, { cost: number; net: number }>;
  /** The demo clock's day (YYYY-MM-DD) when the server stamps live transactions on it. */
  demoDay: string | null;
};

export const LATEST = 5;

export const OFF: LiveState = {
  status: "off",
  count: 0,
  cost: 0,
  net: 0,
  latest: [],
  seen: {},
  demoDay: null,
};

type Action =
  | { type: "status"; status: LiveStatus }
  | { type: "txn"; txn: LiveTxn }
  | { type: "update"; txn: LiveTxn }
  | { type: "hello"; demoDay: string | null }
  | { type: "reset"; status: LiveStatus };

export function reduce(state: LiveState, a: Action): LiveState {
  if (a.type === "reset") return { ...OFF, status: a.status };
  if (a.type === "hello") return { ...state, demoDay: a.demoDay };
  if (a.type === "status")
    return state.status === a.status ? state : { ...state, status: a.status };
  const id = a.txn.transaction_id;
  const was = state.seen[id];
  if (a.type === "update") {
    // only this session's transactions; the judge's cost line and verdict change them
    if (!was) return state;
    return {
      ...state,
      cost: state.cost - was.cost + a.txn.cost_to_serve,
      net: state.net - was.net + a.txn.net_value,
      latest: state.latest.map((t) => (t.transaction_id === id ? a.txn : t)),
      seen: { ...state.seen, [id]: { cost: a.txn.cost_to_serve, net: a.txn.net_value } },
    };
  }
  if (was) return state;
  return {
    status: "open",
    count: state.count + 1,
    cost: state.cost + a.txn.cost_to_serve,
    net: state.net + a.txn.net_value,
    latest: [a.txn, ...state.latest].slice(0, LATEST),
    seen: { ...state.seen, [id]: { cost: a.txn.cost_to_serve, net: a.txn.net_value } },
    demoDay: state.demoDay,
  };
}

/** ROI of the session's live transactions: net return over cost to serve. */
export function liveRoi(s: LiveState): number | null {
  return s.cost > 0 ? s.net / s.cost : null;
}

export function streamUrl(industry: string): string {
  return `${STREAM_BASE}/stream?industry=${encodeURIComponent(industry)}`;
}

/** The stream for `industry` while `on`; a new industry starts a new session. */
export function useLiveStream(industry: string, on: boolean): LiveState {
  const [state, dispatch] = useReducer(reduce, OFF);
  useEffect(() => {
    dispatch({ type: "reset", status: on ? "connecting" : "off" });
    if (!on || typeof EventSource === "undefined") return;
    const source = new EventSource(streamUrl(industry));
    source.onopen = () => dispatch({ type: "status", status: "open" });
    source.onerror = () => dispatch({ type: "status", status: "retrying" });
    source.addEventListener("transaction", (e) => {
      dispatch({ type: "txn", txn: JSON.parse((e as MessageEvent<string>).data) as LiveTxn });
    });
    source.addEventListener("hello", (e) => {
      const hello = JSON.parse((e as MessageEvent<string>).data) as { demo_day?: string | null };
      dispatch({ type: "hello", demoDay: hello.demo_day ?? null });
    });
    source.addEventListener("update", (e) => {
      dispatch({ type: "update", txn: JSON.parse((e as MessageEvent<string>).data) as LiveTxn });
    });
    return () => source.close();
  }, [industry, on]);
  return state;
}

export const LiveContext = createContext<LiveState>(OFF);

export function useLive(): LiveState {
  return useContext(LiveContext);
}

/** YYYY-MM of `now` in a timezone: the month live transactions are dated in. */
export function monthIn(timeZone: string, now: Date = new Date()): string {
  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone,
    year: "numeric",
    month: "2-digit",
  }).formatToParts(now);
  const get = (t: string) => parts.find((p) => p.type === t)?.value ?? "";
  return `${get("year")}-${get("month")}`;
}
