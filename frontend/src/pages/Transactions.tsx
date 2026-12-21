/**
 * Transactions (design/Coral-Transactions-v2.dc.html, design/ledger.css): a full-width
 * ledger of every scored transaction, filtered like every aggregate (so any figure drills
 * down here), each receipt opening in place under its row. Filters, the order and the
 * open transaction live in the URL.
 */
import { useCallback, useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router";

import type { S } from "../api/client";
import { useBands, useDimensions, useReceipt, useTransactions } from "../api/queries";
import { Seg, SelectField } from "../components/controls";
import { Swatch } from "../components/marks";
import { PageHead } from "../components/PageHead";
import { ReceiptInPlace } from "../components/Receipt";
import { EmptyState, Region, SkeletonRows } from "../components/states";
import { dayLabel, isDay, monthName } from "../lib/dates";
import { count, money, NO_SCALE, percent } from "../lib/format";
import { compact, useGlobal } from "../lib/global";
import { label, OUTCOMES, outcomeMark } from "../lib/labels";
import { bandRange, barOf, pathFor, scaleOf, type Scale } from "../lib/ledger";
import { MoneyStrip } from "../components/MoneyStrip";

const PAGE = 20;
/** The ledger's orders, by the list API's sort keys. */
const SORTS = [
  { value: "-ts", label: "Newest", title: "Newest first" },
  { value: "net", label: "Biggest losses", title: "Biggest losses first" },
  { value: "-net", label: "Biggest returns", title: "Biggest returns first" },
] as const;
type Sort = (typeof SORTS)[number]["value"];

/** One transaction's figures are shown exactly, never in a compact unit. */
const exact = { scale: NO_SCALE };

/** Filters on the bar. */
const BAR = ["journey", "channel", "team", "outcome"] as const;
/** Filters that arrive by drill-down from Compare or Overview, stated under the heading. */
const EXTRA = [
  "transaction_type",
  "handling_mode",
  "modality",
  "primary_team",
  "week",
  "from",
  "to",
  "status",
  "method",
  "custom_label",
] as const;
const EXTRA_NAMES: Record<(typeof EXTRA)[number], string> = {
  transaction_type: "type",
  handling_mode: "handled by",
  modality: "modality",
  primary_team: "primary team",
  week: "week of",
  from: "from",
  to: "to",
  status: "status",
  method: "decided by",
  custom_label: "label",
};
const NEEDS_REVIEW = "needs_review";
const DATE_PARAMS = ["from", "to", "week"] as const;
const OPEN = "open";
/** Statuses offered in the "Ended as" select next to the outcomes. */
const STATUS_CHOICES: Record<string, string> = {
  [OPEN]: "Still open",
  [NEEDS_REVIEW]: "Needs review",
};

/** "to 22 November" for one day, "from 22 to 25 November" style for a range. */
function datePhrase(from: string, to: string, locale: string): string {
  if (from && to && from === to) return `to ${dayLabel(from, locale)}`;
  if (from && to) return `from ${dayLabel(from, locale)} to ${dayLabel(to, locale)}`;
  if (from) return `from ${dayLabel(from, locale)}`;
  if (to) return `up to ${dayLabel(to, locale)}`;
  return "";
}

/** "Also filtered by type A, to 22 November." from the filters and the dates. */
function alsoFiltered(parts: string[], dates: string): string {
  const by = parts.length ? ` by ${parts.join(", ")}` : "";
  const when = dates ? `${parts.length ? "," : ""} ${dates}` : "";
  return `Also filtered${by}${when}.`;
}

export function TransactionsPage() {
  const g = useGlobal();
  const [params, setParams] = useSearchParams();
  // Dates in the URL are checked like industry and period: a malformed one is dropped.
  const bad = DATE_PARAMS.filter((k) => params.has(k) && !isDay(params.get(k) ?? "")).join(",");
  const get = (k: string) => {
    const v = params.get(k) ?? "";
    return (DATE_PARAMS as readonly string[]).includes(k) && !isDay(v) ? "" : v;
  };
  useEffect(() => {
    if (!bad) return;
    setParams(
      (prev) => {
        const next = new URLSearchParams(prev);
        bad.split(",").forEach((k) => next.delete(k));
        return next;
      },
      { replace: true },
    );
  }, [bad, setParams]);

  // "Needs review" sits in the outcome select but filters on status.
  const outcome = get("outcome");
  const status = get("status");
  const filters = compact({
    ...Object.fromEntries(BAR.map((k) => [k, get(k)])),
    ...Object.fromEntries(EXTRA.map((k) => [k, get(k)])),
    q: get("q"),
    net_min: get("net_min"),
    net_max: get("net_max"),
  });
  const scope = g.scope(filters);
  // the strip: the same filters, less its own band and the search
  const stripScope = g.scope(
    compact({
      ...Object.fromEntries(BAR.map((k) => [k, get(k)])),
      ...Object.fromEntries(EXTRA.map((k) => [k, get(k)])),
    }),
  );
  const strip = useBands(stripScope);
  const band =
    get("net_min") !== "" && get("net_max") !== ""
      ? { lo: Number(get("net_min")), hi: Number(get("net_max")) }
      : null;
  const pickBand = (b: S["BandOut"] | null) =>
    setParams((prev) => {
      const next = new URLSearchParams(prev);
      next.delete("txn");
      if (b) {
        next.set("net_min", String(b.lo));
        next.set("net_max", String(b.hi));
      } else {
        next.delete("net_min");
        next.delete("net_max");
      }
      return next;
    });
  const sort: Sort = SORTS.find((o) => o.value === get("sort"))?.value ?? "-ts";
  const filterKey = JSON.stringify({ ...scope, sort });

  // Pages are an offset cursor; keep the cursors we have seen so Previous works.
  const [cursors, setCursors] = useState<(string | null)[]>([null]);
  const [page, setPage] = useState(0);
  const [prevKey, setPrevKey] = useState(filterKey);
  // After the filters or the search change, the selection is checked against the new
  // results once they arrive (a deep link's selection, on first load, is kept).
  const [recheck, setRecheck] = useState(false);
  if (prevKey !== filterKey) {
    setPrevKey(filterKey);
    setCursors([null]);
    setPage(0);
    setRecheck(true);
  }
  const list = useTransactions({
    ...scope,
    sort,
    limit: PAGE,
    cursor: cursors[page] ?? undefined,
  });
  const dims = useDimensions(g.scope());

  const selected = get("txn");
  // Only results for the current filters count: while they load, the previous list is
  // still on screen, and its rows must not be selected.
  const settled = list.data && !list.isPlaceholderData ? list.data.items : null;
  // A selection the new results leave out moves to their first row, or to none.
  const [fix, setFix] = useState<{ to: string | null } | null>(null);
  if (recheck && settled) {
    setRecheck(false);
    if (selected && !settled.some((r) => r.transaction_id === selected)) {
      setFix({ to: null }); // the new results leave it out: close the receipt
    }
  }
  useEffect(() => {
    if (!fix) return;
    setParams(
      (prev) => {
        const next = new URLSearchParams(prev);
        if (fix.to) next.set("txn", fix.to);
        else next.delete("txn");
        return next;
      },
      { replace: true },
    );
  }, [fix, setParams]);
  // The receipt opens on a chosen row, or ?txn= in the URL; a Transaction ID search that
  // finds exactly one transaction opens it too. It never opens by itself over the table.
  const only = get("q") && settled?.length === 1 ? settled[0] : undefined;
  useEffect(() => {
    if (!selected && only) {
      setParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          next.set("txn", only.transaction_id);
          return next;
        },
        { replace: true },
      );
    }
  }, [selected, only, setParams]);
  const close = useCallback(() => {
    const was = selected;
    setParams((prev) => {
      const next = new URLSearchParams(prev);
      next.delete("txn");
      return next;
    });
    // focus goes back to the row it came from
    requestAnimationFrame(() =>
      document.querySelector<HTMLElement>(`[data-txn="${CSS.escape(was)}"]`)?.focus(),
    );
  }, [selected, setParams]);
  useEffect(() => {
    if (!selected) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") close();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [selected, close]);
  const toggle = (id: string) =>
    setParams((prev) => {
      const next = new URLSearchParams(prev);
      if (next.get("txn") === id) next.delete("txn");
      else next.set("txn", id);
      return next;
    });
  // A deep link to a transaction this page doesn't list: it is shown pinned first.
  const offPage = Boolean(
    selected && settled && !settled.some((r) => r.transaction_id === selected),
  );
  const pinned = useReceipt(offPage ? selected : null, undefined);
  const toNewest = () =>
    setParams((prev) => {
      const next = new URLSearchParams(prev);
      next.delete("txn");
      next.delete("sort");
      return next;
    });

  const set = (key: string, value: string) =>
    setParams((prev) => {
      const next = new URLSearchParams(prev);
      next.delete("txn");
      if (key === "outcome") {
        next.delete("outcome");
        next.delete("status");
        if (value in STATUS_CHOICES) next.set("status", value);
        else if (value) next.set("outcome", value);
      } else if (value) next.set(key, value);
      else next.delete(key);
      return next;
    });
  const clear = () =>
    setParams(
      new URLSearchParams(
        compact({ industry: g.industry, period: g.period, bucket: params.get("bucket") }),
      ),
    );
  const clearExtra = () =>
    setParams((prev) => {
      const next = new URLSearchParams(prev);
      EXTRA.filter((k) => k !== "status" || !(status in STATUS_CHOICES)).forEach((k) =>
        next.delete(k),
      );
      if (status in STATUS_CHOICES) next.delete("outcome");
      next.delete("txn");
      return next;
    });

  const extras = EXTRA.filter((k) => get(k) && !(k === "status" && status in STATUS_CHOICES));
  // A drill-down can ask for both, e.g. Flows' provisional count: the select shows the
  // status, so the outcome is stated with the other filters.
  const hiddenOutcome = status in STATUS_CHOICES ? outcome : "";
  const d = dims.data;
  const opts = (values: string[] | undefined, any: string) => [
    { value: "", label: any },
    ...(values ?? []).map((v) => ({ value: v, label: label(v, g.labels) })),
  ];
  const outcomeOptions = [
    { value: "", label: "Any outcome" },
    ...OUTCOMES.map((o) => ({ value: o, label: label(o, g.labels) })),
    ...Object.entries(STATUS_CHOICES).map(([value, name]) => ({ value, label: name })),
  ];

  const title = SORTS.find((o) => o.value === sort)?.title ?? "Newest first";
  const pin = offPage && pinned.data ? pinned.data : null;
  const open = selected
    ? (settled?.find((r) => r.transaction_id === selected) ?? pin ?? null)
    : null;
  const bands = Array.isArray(strip.data?.bands) && strip.data.bands.length > 0 ? strip.data : null;
  // the rows' bars share the strip's scale: from below zero (p1) to p99
  const rowScale =
    bands && bands.p1 != null && bands.p99 != null
      ? {
          lo: Math.min(0, bands.p1),
          hi:
            Math.max(0, bands.p99) > Math.min(0, bands.p1)
              ? Math.max(0, bands.p99)
              : Math.min(0, bands.p1) + 1,
        }
      : undefined;
  const sm = { currency: bands?.currency ?? g.money.currency, locale: g.money.locale };
  const whole = (v: number) =>
    money(v, sm, { scale: NO_SCALE, sign: true }).replace(/[.,]00(?=\D*$)/, "");
  return (
    <main className="page">
      <PageHead
        title="Transactions"
        sub="Every transaction, scored. Open one and its receipt unfolds in place: where the money went, how the outcome was decided and what was said."
        tools={<Search value={get("q")} onChange={(v) => set("q", v)} />}
      />
      {bands && (
        <MoneyStrip
          data={bands}
          month={g.period ? monthName(g.period, g.money.locale) : "this period"}
          chosen={band}
          needle={open ? { id: open.transaction_id, net: open.net_value } : null}
          onPick={pickBand}
        />
      )}
      <section className="panel" aria-labelledby="lg-h">
        <div className="panel__head">
          <div>
            <h2 id="lg-h">{title}</h2>
            {list.data && (
              <p className="note">
                {`${count(list.data.items.length, g.money.locale)} of ${count(list.data.total, g.money.locale)} ${list.data.total === 1 ? "transaction" : "transactions"}`}
              </p>
            )}
          </div>
          <Seg
            label="Order"
            options={SORTS.map((o) => ({ value: o.value, label: o.label }))}
            value={sort}
            onChange={(v) =>
              setParams((prev) => {
                const next = new URLSearchParams(prev);
                if (v === "-ts") next.delete("sort");
                else next.set("sort", v);
                next.delete("txn");
                return next;
              })
            }
          />
        </div>
        <div className="lg__tools">
          <div className="tools" role="group" aria-label="Filter transactions">
            <SelectField
              label="Journey"
              hideLabel
              value={get("journey")}
              options={opts(d?.journeys, "Any journey")}
              onChange={(v) => set("journey", v)}
            />
            <SelectField
              label="Channel"
              hideLabel
              value={get("channel")}
              options={opts(d?.channels, "Any channel")}
              onChange={(v) => set("channel", v)}
            />
            <SelectField
              label="Owner team"
              hideLabel
              value={get("team")}
              options={opts(d?.teams, "Any team")}
              onChange={(v) => set("team", v)}
            />
            <SelectField
              label="Ended as"
              hideLabel
              value={status in STATUS_CHOICES ? status : outcome}
              options={outcomeOptions}
              onChange={(v) => set("outcome", v)}
            />
            {band && (
              <span className="fchip">
                {`Net ${bandRange(band.lo, band.hi, whole)}`}
                <button
                  type="button"
                  aria-label="Clear the band filter"
                  onClick={() => pickBand(null)}
                >
                  <svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden="true">
                    <path
                      d="M3 3l6 6M9 3l-6 6"
                      stroke="currentColor"
                      strokeWidth="1.5"
                      strokeLinecap="round"
                    />
                  </svg>
                </button>
              </span>
            )}
          </div>
          <p className="lg__key">
            <span>
              <span className="key-g" />
              Value
            </span>
            <span>
              <span className="key-p" />
              Penalty
            </span>
            <span>
              <span className="key-c" />
              Cost to serve
            </span>
            <span>
              <span className="key-t" />
              Net return
            </span>
          </p>
        </div>
        {(extras.length > 0 || hiddenOutcome) && (
          <p className="note">
            {alsoFiltered(
              [
                ...(hiddenOutcome ? [`ended as ${label(hiddenOutcome, g.labels)}`] : []),
                ...extras
                  .filter((k) => k !== "from" && k !== "to")
                  .map((k) => {
                    const v = get(k);
                    const shown = k === "week" ? dayLabel(v, g.money.locale) : label(v, g.labels);
                    return `${EXTRA_NAMES[k]} ${shown}`;
                  }),
              ],
              datePhrase(get("from"), get("to"), g.money.locale),
            )}{" "}
            <button className="rowbtn" type="button" onClick={clearExtra}>
              Clear these
            </button>
          </p>
        )}
        {pin && (
          <div className="lg__banner">
            <p>{`Opened from a link: ${pin.transaction_id} with the transactions just before and after it.`}</p>
            <button className="btn" type="button" onClick={toNewest}>
              Back to newest
            </button>
          </div>
        )}
        <Region
          query={list}
          what="Transactions"
          skeleton={<SkeletonRows columns={9} rows={8} />}
          isEmpty={(p) => p.items.length === 0 && !pin}
          empty={
            <EmptyState
              title="No transactions match these filters"
              action={
                <button className="btn" type="button" onClick={clear}>
                  Clear filters
                </button>
              }
            >
              Nothing in this period matches every filter. Widen the period or clear a filter.
            </EmptyState>
          }
        >
          {(p) => (
            <>
              <Ledger
                rows={pin ? [pin, ...p.items] : p.items}
                scale={rowScale}
                selected={selected}
                onToggle={toggle}
                onClose={close}
              />
              <div className="panel__head">
                <p className="note">
                  Page {count(page + 1, g.money.locale)} of{" "}
                  {count(Math.max(1, Math.ceil(p.total / PAGE)), g.money.locale)}
                </p>
                <div className="tools">
                  <button
                    className="btn"
                    type="button"
                    disabled={page === 0}
                    onClick={() => setPage(page - 1)}
                  >
                    Previous
                  </button>
                  <button
                    className="btn"
                    type="button"
                    disabled={!p.next_cursor}
                    onClick={() => {
                      setCursors((c) => [...c.slice(0, page + 1), p.next_cursor]);
                      setPage(page + 1);
                    }}
                  >
                    Next
                  </button>
                </div>
              </div>
            </>
          )}
        </Region>
      </section>
    </main>
  );
}

function Search({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  const [text, setText] = useState(value);
  const [prev, setPrev] = useState(value);
  if (prev !== value) {
    setPrev(value);
    setText(value);
  }
  useEffect(() => {
    if (text === value) return;
    const t = setTimeout(() => onChange(text.trim()), 300);
    return () => clearTimeout(t);
  }, [text, value, onChange]);
  return (
    <label className="field">
      <span className="visually-hidden">Search transactions</span>
      <input
        className="input"
        type="search"
        name="q"
        placeholder="Transaction ID"
        value={text}
        onChange={(e) => setText(e.target.value)}
      />
    </label>
  );
}

/** The ledger: one full-width list. Each row is a button that opens its receipt in place,
 * under the row in the same slip; one is open at a time. */
function Ledger({
  rows,
  scale: given,
  selected,
  onToggle,
  onClose,
}: {
  rows: S["TransactionRowOut"][];
  scale?: Scale;
  selected: string;
  onToggle: (id: string) => void;
  onClose: () => void;
}) {
  const g = useGlobal();
  const m = g.money;
  const own = useMemo(() => scaleOf(rows), [rows]);
  const scale = given ?? own;
  const time = new Intl.DateTimeFormat(m.locale, {
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
    timeZone: g.timezone,
  });
  return (
    <div>
      <div className="lg__cols" aria-hidden="true">
        <span>Time</span>
        <span>Transaction</span>
        <span>Journey, channel</span>
        <span>Ended as</span>
        <span>Decided by</span>
        <span>Worth, cost and net</span>
        <span className="r">Net</span>
        <span className="r">ROI</span>
        <span />
      </div>
      <ol className="lg__rows">
        {rows.map((r) => {
          const open = r.transaction_id === selected;
          const id = r.transaction_id;
          const path = pathFor(r.method, r.status);
          const bar = barOf(r.outcome_value, r.net_value, scale);
          const ended = r.status === OPEN ? "Still open" : label(r.outcome, g.labels);
          const net = money(r.net_value, m, { ...exact, sign: true });
          const t = time.format(new Date(r.ts));
          const pc = (v: number) => `${v.toFixed(3)}%`;
          return (
            <li key={`${r.tenant}/${id}`} className={open ? "slip is-open" : "slip"}>
              <button
                className="lrow"
                type="button"
                aria-expanded={open}
                aria-controls={`rcpt-${id}`}
                aria-label={`${id}, ${t}, ${label(r.journey, g.labels)} on ${label(r.channel, g.labels)}, ${ended.toLowerCase()}, ${path.label.toLowerCase()}, net ${net}`}
                data-txn={id}
                onClick={() => onToggle(id)}
              >
                <span className="lrow__t">{t}</span>
                <span className="lrow__id">{id}</span>
                <span className="lrow__j">
                  {label(r.journey, g.labels)}
                  <span className="lrow__ch">{label(r.channel, g.labels)}</span>
                </span>
                <span className="lrow__o">
                  <Swatch mark={r.status === OPEN ? "m-ctx" : outcomeMark(r.outcome)} />
                  {ended}
                  {r.custom_label && r.status !== OPEN && (
                    <span className="lrow__sub">{label(r.custom_label, g.labels)}</span>
                  )}
                </span>
                <span className="path">
                  <span className="path__track">
                    {path.nodes.map((n, i) => (
                      <span key={i} className={`path__n ${n}`} />
                    ))}
                  </span>
                  <span className="path__l">{path.label}</span>
                </span>
                <span className="mbar">
                  <span className="mbar__zero" style={{ left: pc(bar.zero) }} />
                  <span
                    className={`mbar__g ${bar.gCls}`}
                    style={{ left: pc(bar.gLeft), width: pc(bar.gWidth) }}
                  />
                  <span
                    className="mbar__c"
                    style={{ left: pc(bar.cLeft), width: pc(bar.cWidth) }}
                  />
                  <span className="mbar__tick" style={{ left: pc(bar.tick) }} />
                </span>
                <span className="lrow__net r">{net}</span>
                <span className="lrow__roi r">
                  {percent(r.roi, m.locale, { sign: true }) || "n/a"}
                </span>
                <svg
                  className="chev"
                  width="16"
                  height="16"
                  viewBox="0 0 16 16"
                  fill="none"
                  aria-hidden="true"
                >
                  <path
                    d="M4 6l4 4 4-4"
                    stroke="currentColor"
                    strokeWidth="1.5"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </button>
              {open && <ReceiptInPlace id={id} tenant={r.tenant} onClose={onClose} />}
            </li>
          );
        })}
      </ol>
    </div>
  );
}
