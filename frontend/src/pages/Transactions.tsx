/**
 * Transactions (design/Coral-Transactions.dc.html): every scored transaction with
 * its ROI, filtered like every aggregate (so any figure drills down here), and the
 * receipt for the chosen one. Filters and the chosen transaction live in the URL.
 */
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type ReactNode,
} from "react";
import { useSearchParams } from "react-router";

import type { S } from "../api/client";
import { useDimensions, useTransactions } from "../api/queries";
import { SelectField } from "../components/controls";
import { Swatch, Tag } from "../components/marks";
import { ScrollX } from "../components/ScrollX";
import { PageHead } from "../components/PageHead";
import { Panel } from "../components/Panel";
import { Receipt } from "../components/Receipt";
import { EmptyState, Region, SkeletonRows } from "../components/states";
import { dayLabel, isDay } from "../lib/dates";
import { count, money, NO_SCALE, percent } from "../lib/format";
import { compact, useGlobal } from "../lib/global";
import { label, methodLabel, OUTCOMES, outcomeMark } from "../lib/labels";

const PAGE = 10;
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
  });
  const scope = g.scope(filters);
  const filterKey = JSON.stringify(scope);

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
  const list = useTransactions({ ...scope, limit: PAGE, cursor: cursors[page] ?? undefined });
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
  const heading = useRef<HTMLHeadingElement>(null);
  const lastOpen = useRef<string | null>(null);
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
    // focus moves to the receipt when it opens, or swaps to another row
    if (selected && selected !== lastOpen.current) heading.current?.focus();
    lastOpen.current = selected || null;
  }, [selected]);
  useEffect(() => {
    if (!selected) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") close();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [selected, close]);
  const chosen = list.data?.items.find((r) => r.transaction_id === selected);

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

  return (
    <main className="page">
      <PageHead
        title="Transactions"
        sub="Every transaction, scored. Choose one to read its receipt: why it ended the way it did, and where each amount went."
      />
      <div className="grid">
        <Panel
          id="list"
          className="span-12"
          title="Newest first"
          note={
            list.data &&
            `${count(list.data.items.length, g.money.locale)} of ${count(list.data.total, g.money.locale)} ${list.data.total === 1 ? "transaction" : "transactions"}`
          }
          tools={<Search value={get("q")} onChange={(v) => set("q", v)} />}
        >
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
          <Region
            query={list}
            what="Transactions"
            skeleton={<SkeletonRows columns={9} rows={PAGE} />}
            isEmpty={(p) => p.items.length === 0}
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
                <Table rows={p.items} selected={selected} onPick={(id) => set("txn", id)} />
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
        </Panel>
        {selected && (
          <Dock>
            <Receipt
              id={chosen ? chosen.transaction_id : selected}
              tenant={chosen?.tenant}
              onClose={close}
              headingRef={heading}
            />
          </Dock>
        )}
      </div>
    </main>
  );
}

/** The receipt's dock: from 1024 px a panel on the right, under the top bar (it follows
 * the bar's bottom edge as the page scrolls) and the full remaining height, with its own
 * scroll; below that, in the page after the table. Not modal: the table stays usable. */
function Dock({ children }: { children: ReactNode }) {
  const [top, setTop] = useState(0);
  useEffect(() => {
    const bar = document.querySelector(".topbar");
    const place = () => setTop(Math.max(0, bar?.getBoundingClientRect().bottom ?? 0));
    place();
    window.addEventListener("scroll", place, { passive: true });
    window.addEventListener("resize", place);
    return () => {
      window.removeEventListener("scroll", place);
      window.removeEventListener("resize", place);
    };
  }, []);
  return (
    <div className="dock-wrap" style={{ "--dock-top": `${top}px` } as CSSProperties}>
      {children}
    </div>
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

function Table({
  rows,
  selected,
  onPick,
}: {
  rows: S["TransactionRowOut"][];
  selected: string;
  onPick: (id: string) => void;
}) {
  const g = useGlobal();
  const m = g.money;
  const heads = useMemo(
    () => [
      ["Transaction", "13%", ""],
      ["Journey", "19%", ""],
      ["Channel", "10%", ""],
      ["Ended as", "15%", ""],
      ["Decided by", "10%", ""],
      ["Cost", "8%", "r"],
      ["Value", "9%", "r"],
      ["Net", "8%", "r"],
      ["ROI", "8%", "r"],
    ],
    [],
  );
  return (
    <ScrollX>
      <table className="tbl" style={{ minWidth: 760 }}>
        <thead>
          <tr>
            {heads.map(([h, w, c]) => (
              <th key={h} scope="col" className={c} style={{ width: w }}>
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const on = r.transaction_id === selected;
            return (
              <tr
                key={`${r.tenant}/${r.transaction_id}`}
                className={on ? "is-selected" : undefined}
              >
                <td>
                  <button
                    className="rowbtn"
                    type="button"
                    aria-pressed={on}
                    data-txn={r.transaction_id}
                    onClick={() => onPick(r.transaction_id)}
                  >
                    {r.transaction_id}
                  </button>
                </td>
                <td>{label(r.journey, g.labels)}</td>
                <td>{label(r.channel, g.labels)}</td>
                <td>
                  <Swatch mark={r.status === OPEN ? "m-ctx" : outcomeMark(r.outcome)} />
                  {r.status === OPEN ? "Still open" : label(r.custom_label ?? r.outcome, g.labels)}
                  {r.status === NEEDS_REVIEW && (
                    <>
                      {" "}
                      <Tag>Review</Tag>
                    </>
                  )}
                </td>
                <td>{methodLabel(r.method)}</td>
                <td className="r fig">{money(r.cost_to_serve, m, exact)}</td>
                <td className="r fig">{money(r.outcome_value, m, { ...exact, sign: true })}</td>
                <td className="r fig">{money(r.net_value, m, { ...exact, sign: true })}</td>
                <td className="r fig">{percent(r.roi, m.locale, { sign: true }) || "n/a"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </ScrollX>
  );
}
