/**
 * The receipt: one transaction set as a statement. Net return and ROI, why it
 * ended the way it did, each cost line with its provenance and owner team, the
 * value rule that priced it, its signals, and the config version and hash.
 */
import type { S } from "../api/client";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import { post } from "../api/client";
import { useJudgeStatus, useReceipt } from "../api/queries";
import { provenance } from "../lib/judge";
import { instantLabel } from "../lib/dates";
import { unitsText } from "../lib/receipt";
import { money, NO_SCALE, percent } from "../lib/format";
import { useGlobal } from "../lib/global";
import {
  describeValueRule,
  humanise,
  inline,
  label,
  type Labels,
  methodPhrase,
  outcomeMark,
} from "../lib/labels";
import { Swatch, Tag } from "./marks";
import { Statement } from "./Statement";
import { EmptyState, Region, SkeletonBlock } from "./states";

const exact = { scale: NO_SCALE };

export function Receipt({ id, tenant }: { id: string | null; tenant: string | undefined }) {
  const receipt = useReceipt(id, tenant);
  // One aside throughout, so assistive tech keeps its place while the receipt loads.
  return (
    <aside className="panel receipt span-4" aria-labelledby="receipt">
      {id && receipt.data ? (
        <Body r={receipt.data} />
      ) : (
        <>
          <div className="panel__head">
            <h2 id="receipt">Receipt</h2>
          </div>
          {id ? (
            <Region query={receipt} what="The receipt" skeleton={<SkeletonBlock lines={10} />}>
              {() => null}
            </Region>
          ) : (
            <EmptyState title="Choose a transaction">
              Its receipt shows why it ended the way it did and where each amount went.
            </EmptyState>
          )}
        </>
      )}
    </aside>
  );
}

function why(r: S["Receipt"]): string {
  const closed =
    r.state === "open"
      ? "It is still open, so this is provisional and is re-scored on every new event."
      : r.closed_by === "idle"
        ? "It closed after going quiet, with no terminal event."
        : "It closed on its terminal event.";
  // "Similarity between turns: 0.91 (at least 0.85 needed). Rule 2 of 6, repeated_question.":
  // the values it had, in words from the API.
  const rule = r.rule;
  let decided = `${r.reason.charAt(0).toUpperCase()}${r.reason.slice(1)}.`;
  if (rule && r.method === "rule") {
    const evidence = rule.evidence ?? [];
    const held = evidence.filter((e) => e.held);
    const facts = (held.length ? held : evidence).map((e) => e.text).filter(Boolean);
    const text = facts.join("; ") || rule.text;
    const place = rule.position && rule.of ? `Rule ${rule.position} of ${rule.of}` : "The rule";
    decided = `${text.charAt(0).toUpperCase()}${text.slice(1)}. ${place}${rule.id ? `, ${rule.id}` : ""}.`;
  }
  return `${decided} ${closed}`;
}

function signalValue(v: unknown, locale: string): string | null {
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "number") {
    return new Intl.NumberFormat(locale, {
      maximumFractionDigits: Number.isInteger(v) ? 0 : 2,
    }).format(v);
  }
  if (typeof v === "string" && v.length <= 40) return v;
  return null; // lists and long text stay out of the receipt
}

function Body({ r }: { r: S["Receipt"] }) {
  const g = useGlobal();
  const open = r.status === "open";
  const m = { currency: r.currency, locale: r.locale };
  const signals = Object.entries(r.signals)
    .map(([k, v]) => [k, signalValue(v, m.locale)] as const)
    .filter((e): e is readonly [string, string] => e[1] !== null);
  const extends_ = r.lineage.slice(0, -1);
  const earlier = r.history.filter((h) => h.seq !== Math.max(...r.history.map((x) => x.seq)));

  return (
    <>
      <div className="panel__head">
        <div>
          <h2 id="receipt">Receipt</h2>
          <p className="receipt__id">{r.transaction_id}</p>
          <p className="note">{instantLabel(r.ts, m.locale, g.timezone)}</p>
        </div>
        <Tag>{humanise(r.status)}</Tag>
      </div>
      <dl className="kv">
        <dt>Type</dt>
        <dd>{label(r.transaction_type, g.labels)}</dd>
        <dt>Journey</dt>
        <dd>{label(r.journey, g.labels)}</dd>
        <dt>Channel</dt>
        <dd>{label(r.channel, g.labels)}</dd>
        <dt>Primary team</dt>
        <dd>{label(r.primary_team, g.labels)}</dd>
        <dt>Handled by</dt>
        <dd>{label(r.handling_mode, g.labels)}</dd>
        <dt>Ended as</dt>
        <dd>
          <Swatch mark={open ? "m-ctx" : outcomeMark(r.outcome)} />
          {open
            ? "Still open"
            : r.custom_label
              ? `${label(r.custom_label, g.labels)}, counted as ${inline(label(r.outcome, g.labels))}`
              : label(r.outcome, g.labels)}
        </dd>
      </dl>
      <div className="receipt__net">
        <div className="receipt__fig">
          <span className="note">Net return</span>
          <span className="netfig fig">{money(r.net_value, m, { ...exact, sign: true })}</span>
        </div>
        <div className="receipt__fig receipt__fig--end">
          <span className="note">ROI</span>
          <span className="netfig fig">{percent(r.roi, m.locale, { sign: true }) || "n/a"}</span>
        </div>
      </div>
      <div>
        <h3>Why it ended this way</h3>
        <p className="prose">{why(r)}</p>
        <p className="note">{decidedBy(r, m.locale, g.labels)}</p>
        {r.judge && <p className="note">{provenance(r.judge, m.locale, g.timezone)}</p>}
        {r.status === "needs_review" && r.method === "ml" && r.judge_available && (
          <AskJudge id={r.transaction_id} tenant={r.tenant} />
        )}
      </div>
      <Statement
        lines={r.cost_lines.map((l, i) => ({
          key: `${l.driver}-${i}`,
          label:
            l.units != null && l.rate != null
              ? `${l.label ?? humanise(l.driver)}, ${unitsText(l.units, l.rate, l.signal, {
                  currency: l.original_currency ?? m.currency,
                  locale: m.locale,
                })}`
              : (l.label ?? humanise(l.driver)),
          detail: `${humanise(l.category)}, ${l.provenance}${l.owner_team ? `, owned by ${label(l.owner_team, g.labels)}` : ""}`,
          figure: money(l.amount, m, exact),
        }))}
        foot={[
          { key: "cost", label: "Cost to serve", figure: money(r.cost_to_serve, m, exact) },
          {
            key: "value",
            label: "Value or penalty",
            detail: open
              ? "None until it closes"
              : r.value_rule
                ? describeValueRule(r.value_rule, g.labels)
                : "No value rule matched",
            figure: money(r.outcome_value, m, { ...exact, sign: true }),
          },
        ]}
      />
      {r.waste > 0 && (
        <p className="callout">Waste: {money(r.waste, m, exact)} spent after the loop began.</p>
      )}
      {r.missing_signals.length > 0 && (
        <p className="callout">Missing signals, counted as zero: {r.missing_signals.join(", ")}.</p>
      )}
      {signals.length > 0 && (
        <div>
          <h3>Signals</h3>
          <dl className="kv">
            {signals.map(([k, v]) => (
              <div key={k} className="contents">
                <dt className="fig">{k}</dt>
                <dd className="fig">{v}</dd>
              </div>
            ))}
          </dl>
        </div>
      )}
      {earlier.length > 0 && (
        <div>
          <h3>Earlier results</h3>
          <dl className="kv">
            {earlier.map((h) => (
              <div key={h.seq} className="contents">
                <dt>
                  {humanise(h.trigger)}: {inline(label(h.outcome, g.labels))}, v{h.config_version}
                </dt>
                <dd className="fig">{money(h.net_value, m, { ...exact, sign: true })}</dd>
              </div>
            ))}
          </dl>
        </div>
      )}
      <p className="note">
        Scored with {r.config_name} config v{r.config_version}, sha {r.config_hash.slice(0, 7)}
        {extends_.length > 0 && `, extending ${extends_.join(" and ")}`}
      </p>
    </>
  );
}

/** "Ask the judge now": one request for this transaction, the verdict shown when it lands. */
/** Who decided, and how sure; a result still waiting is a leaning, not a decision. */
function decidedBy(r: S["Receipt"], locale: string, labels: Labels): string {
  const two = (v: number) =>
    new Intl.NumberFormat(locale, { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(
      v,
    );
  if (r.status === "needs_review" && r.method === "ml") {
    const leans = label(r.outcome, labels).toLowerCase();
    const chance = r.p_wrong != null ? ` (chance of wrong ${two(r.p_wrong)})` : "";
    const who = r.judge_available ? "the judge or a person" : "a person";
    return `Not decided yet: the ML classifier leans ${leans}${chance}, so it waits for ${who}.`;
  }
  return `Decided by ${methodPhrase(r.method)}, confidence ${two(r.confidence)}`;
}

function AskJudge({ id, tenant }: { id: string; tenant: string }) {
  const client = useQueryClient();
  // off or paused (the day's limit, the reserve, the hourly cap): the button cannot
  // work, so it is disabled with the reason instead of failing on a click
  const blocked = useJudgeStatus().data?.ask_blocked ?? null;
  const [state, setState] = useState<"idle" | "asking" | "waiting">("idle");
  const [detail, setDetail] = useState<string | null>(null);
  const ask = async () => {
    setState("asking");
    setDetail(null);
    try {
      const out = await post<S["JudgeNowOut"]>(
        `/transactions/${encodeURIComponent(id)}/judge?tenant=${encodeURIComponent(tenant)}`,
        {},
      );
      if (out.status === "judged") {
        setState("idle");
        await client.invalidateQueries();
        return;
      }
      setState("waiting");
      setDetail(out.detail ?? null);
    } catch {
      setState("waiting");
      setDetail("the judge did not answer");
    }
  };
  return (
    <div className="tools">
      <button
        className="btn"
        type="button"
        disabled={state === "asking" || blocked != null}
        aria-describedby={blocked ? `ask-blocked-${id}` : undefined}
        onClick={() => void ask()}
      >
        {state === "asking" ? "Asking the judge" : "Ask the judge now"}
      </button>
      {blocked && state !== "waiting" && (
        <p className="note" id={`ask-blocked-${id}`}>
          {`The judge cannot be asked now: ${blocked}.`}
        </p>
      )}
      {state === "waiting" && (
        <p className="note" role="status">
          Still waiting for the judge or a person{detail ? `: ${detail}` : ""}.
        </p>
      )}
    </div>
  );
}
