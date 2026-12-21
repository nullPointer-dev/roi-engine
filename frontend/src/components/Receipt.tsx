/**
 * The receipt: one transaction set as a statement. Net return and ROI, why it
 * ended the way it did, each cost line with its provenance and owner team, the
 * value rule that priced it, its signals, and the config version and hash.
 */
import type { S } from "../api/client";
import { useQueryClient } from "@tanstack/react-query";
import { useState, type Ref } from "react";

import { post } from "../api/client";
import { useJudgeStatus, useReceipt } from "../api/queries";
import { provenance } from "../lib/judge";
import { instantLabel } from "../lib/dates";
import { unitsText } from "../lib/receipt";
import { count, money, NO_SCALE, percent } from "../lib/format";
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

export function Receipt({
  id,
  tenant,
  onClose,
  headingRef,
}: {
  id: string | null;
  tenant: string | undefined;
  onClose?: () => void;
  headingRef?: Ref<HTMLHeadingElement>;
}) {
  const receipt = useReceipt(id, tenant);
  // One aside throughout, so assistive tech keeps its place while the receipt loads.
  return (
    <aside className="panel receipt dock" aria-labelledby="receipt">
      <div className="receipt__top">
        <div>
          <h2 id="receipt" ref={headingRef} tabIndex={-1}>
            Receipt
          </h2>
          {id && <p className="receipt__id">{id}</p>}
          {receipt.data && <Stamp r={receipt.data} />}
        </div>
        <div className="tools">
          {receipt.data && <Tag>{humanise(receipt.data.status)}</Tag>}
          {onClose && (
            <button
              className="btn btn--icon"
              type="button"
              aria-label="Close the receipt"
              onClick={onClose}
            >
              ×
            </button>
          )}
        </div>
      </div>
      {id && receipt.data ? (
        <Body r={receipt.data} />
      ) : id ? (
        <Region query={receipt} what="The receipt" skeleton={<SkeletonBlock lines={10} />}>
          {() => null}
        </Region>
      ) : (
        <EmptyState title="Choose a transaction">
          Its receipt shows why it ended the way it did and where each amount went.
        </EmptyState>
      )}
    </aside>
  );
}

function Stamp({ r }: { r: S["Receipt"] }) {
  const g = useGlobal();
  return <p className="note">{instantLabel(r.ts, r.locale, g.timezone)}</p>;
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
  if (r.trail?.hands_over) {
    // the steps after the rule are the trail's: here only the rule, and the hand-over
    const place = rule?.position && rule.of ? `Rule ${rule.position} of ${rule.of}` : "A rule";
    decided = rule
      ? `${place}${rule.id ? `, ${rule.id}` : ""}, matched: ${rule.text}. It hands the reply to the classifier.`
      : "No rule decided it, so the classifier read the reply.";
  } else if (rule && r.method === "rule") {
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
  const ended = open
    ? "Still open"
    : r.custom_label
      ? `${label(r.custom_label, g.labels)}, counted as ${inline(label(r.outcome, g.labels))}`
      : label(r.outcome, g.labels);

  return (
    <>
      <dl className="receipt__sum">
        <div>
          <dt className="note">Ended as</dt>
          <dd>
            <Swatch mark={open ? "m-ctx" : outcomeMark(r.outcome)} />
            {ended}
          </dd>
        </div>
        <div>
          <dt className="note">Net return</dt>
          <dd className="netfig fig">{money(r.net_value, m, { ...exact, sign: true })}</dd>
        </div>
        <div>
          <dt className="note">ROI</dt>
          <dd className="netfig fig">{percent(r.roi, m.locale, { sign: true }) || "n/a"}</dd>
        </div>
        <div>
          <dt className="note">Cost to serve</dt>
          <dd className="netfig fig">{money(r.cost_to_serve, m, exact)}</dd>
        </div>
      </dl>
      <dl className="kv kv--two">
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
      </dl>
      <div>
        <h3>Why it ended this way</h3>
        <p className="prose">{why(r)}</p>
        {r.trail && <Trail r={r} />}
        <p className="note">{decidedBy(r, m.locale, g.labels)}</p>
        {r.judge && !r.trail?.judge && (
          <p className="note">{provenance(r.judge, m.locale, g.timezone)}</p>
        )}
        {r.status === "needs_review" && r.method === "ml" && r.judge_available && (
          <AskJudge id={r.transaction_id} tenant={r.tenant} />
        )}
      </div>
      {r.exchange && <Exchange x={r.exchange} />}
      <div>
        <h3>Cost to serve</h3>
        <Statement
          lines={r.cost_lines.map((l, i) => ({
            key: `${l.driver}-${i}`,
            label: l.driver === "judge" ? "The judge" : (l.label ?? humanise(l.driver)),
            // one muted line: what it measured and at what rate, its source, its owner
            detail: [
              l.driver === "judge"
                ? `${count(l.units ?? 0, m.locale)} tokens${l.amount === 0 ? " on a free model" : ""}`
                : l.units != null && l.rate != null
                  ? unitsText(l.units, l.rate, l.signal, {
                      currency: l.original_currency ?? m.currency,
                      locale: m.locale,
                    })
                  : null,
              `${humanise(l.category).toLowerCase()}, ${l.provenance}`,
              l.owner_team ? `owned by ${label(l.owner_team, g.labels)}` : null,
            ]
              .filter(Boolean)
              .join("; "),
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
            {
              key: "net",
              label: "Net return",
              figure: money(r.net_value, m, { ...exact, sign: true }),
            },
          ]}
        />
      </div>
      {r.waste > 0 && (
        <p className="callout">Waste: {money(r.waste, m, exact)} spent after the loop began.</p>
      )}
      {r.missing_signals.length > 0 && (
        <p className="callout">Missing signals, counted as zero: {r.missing_signals.join(", ")}.</p>
      )}
      {signals.length > 0 && (
        <details className="receipt__signals">
          <summary>
            <h3>{`Signals (${count(signals.length, m.locale)})`}</h3>
          </summary>
          <dl className="kv kv--three">
            {signals.map(([k, v]) => (
              <div key={k} className="contents">
                <dt className="fig">{k}</dt>
                <dd className="fig">{v}</dd>
              </div>
            ))}
          </dl>
        </details>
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

/** How it was decided after the rule: the classifier, the judge, a person. */
function Trail({ r }: { r: S["Receipt"] }) {
  const g = useGlobal();
  const loc = r.locale;
  const t = r.trail!;
  const c = t.classifier;
  // two decimals, or three when the chance and a threshold would print the same at two
  // ("0.07 ... below 0.07 ... in between" says nothing)
  // p and its thresholds get two decimals, or more when two of them would print the same
  // ("0.07 ... below 0.07" says nothing); confidences always get two
  const digits = c ? distinctDigits([c.p_wrong, c.lo, c.hi, c.guard?.line], loc) : 2;
  const fig = (v: number) =>
    new Intl.NumberFormat(loc, {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    }).format(v);
  const two = (v: number) =>
    new Intl.NumberFormat(loc, { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(v);
  const out = (o: string) => label(o, g.labels).toLowerCase();
  const steps: { key: string; text: string; detail?: string }[] = [];
  if (c) {
    const share =
      c.share != null ? `, at ${percent(c.share, loc, { digits: 1 })} of replies wrong` : "";
    const edges =
      c.lo != null && c.hi != null && !c.guard
        ? c.automatic_wrong
          ? ` It calls a reply a success below ${fig(c.lo)} and wrong from ${fig(c.hi)}.`
          : ` It calls a reply a success below ${fig(c.lo)} and never calls wrong on its own.`
        : "";
    const gd = c.guard;
    const then = gd
      ? // the guard blocked the call: behaviour alone pulled the score across a line
        ` ${fig(c.p_wrong)} is ${gd.crossed === "success" ? "below" : "above"} its ${fig(gd.line)} ${gd.crossed} line, but only because of how the customer behaved afterwards. Read on its own, the text is less sure, and behaviour never decides alone, so it passes it on, leaning ${out(gd.leans)} (${two(gd.text_side)}).`
      : c.decided
        ? ` So it decided: ${out(r.outcome)}.`
        : ` That is in between, so it leans ${out(c.leans)} and passes it on.`;
    const model = c.model_version
      ? `Model ${c.model_version}${c.model_hash ? `, sha ${c.model_hash.slice(0, 7)}` : ""}${c.thresholds_known ? "" : "; its thresholds are not the current model’s"}.`
      : undefined;
    steps.push({
      key: "classifier",
      text: `The classifier puts the chance of wrong at ${fig(c.p_wrong)}${share}.${edges}${then}`,
      detail: model,
    });
  }
  const j = t.judge;
  if (j) {
    const verdict = `The judge reads it as ${out(j.label)} (confidence ${two(j.confidence)}): ${j.reason.replace(/\.$/, "")}.`;
    const then = j.agreed
      ? " It agrees with the classifier, so it decided."
      : " It disagrees with the classifier, so a person decides.";
    steps.push({
      key: "judge",
      text: verdict + then,
      detail: provenance(
        { model: j.model, at: j.at, live: j.live, latency_s: j.latency_s },
        loc,
        g.timezone,
      ),
    });
  }
  const p = t.person;
  if (p) {
    const who = p.author ? `A person (${p.author})` : "A person";
    const when = instantLabel(p.at, loc, g.timezone);
    steps.push({
      key: "person",
      text: `${who} labelled it ${out(p.label)} on ${when}${p.reason ? `: ${p.reason.replace(/\.$/, "")}` : ""}.`,
    });
  } else if (t.waiting_for) {
    steps.push({
      key: "waiting",
      text:
        t.waiting_for === "person"
          ? !r.judge_available && !j
            ? `It waits for a person: ${r.config_name} v${r.config_version} has no judge.`
            : "It waits for a person."
          : "It waits for the judge, then a person if they disagree.",
    });
  }
  if (t.fallback)
    steps.push({ key: "fallback", text: "Nothing else could decide it, so the fallback applied." });
  if (steps.length === 0) return null;
  return (
    <ol className="trail" aria-label="How it was decided">
      {steps.map((s) => (
        <li key={s.key}>
          {s.text}
          {s.detail && (
            <>
              {" "}
              <span className="note">{s.detail}</span>
            </>
          )}
        </li>
      ))}
    </ol>
  );
}

/** What was asked and what came back, under the config's own field names. */
function Exchange({ x }: { x: S["ExchangeOut"] }) {
  return (
    <div className="receipt__said">
      {x.request && (
        <div>
          <h3>
            What was asked{" "}
            {x.request_field && <span className="said__field">({x.request_field})</span>}
          </h3>
          <p className="said">{x.request}</p>
        </div>
      )}
      {x.reply && (
        <div>
          <h3>
            What came back {x.reply_field && <span className="said__field">({x.reply_field})</span>}
          </h3>
          <p className="said">{x.reply}</p>
        </div>
      )}
    </div>
  );
}

/** Who decided, and how sure; a result still waiting is a leaning, not a decision. */
function decidedBy(r: S["Receipt"], locale: string, labels: Labels): string {
  const two = (v: number) =>
    new Intl.NumberFormat(locale, { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(v);
  if (r.status === "needs_review" && r.method === "ml") {
    const leans = label(r.outcome, labels).toLowerCase();
    const guard = r.trail?.classifier?.guard;
    // blocked by the guard, it leans as the text alone does: say that figure, as Review does
    const chance = guard
      ? ` (${two(guard.text_side)}, as the text alone reads it)`
      : r.p_wrong != null
        ? ` (chance of wrong ${two(r.p_wrong)})`
        : "";
    const who = r.judge_available ? "the judge or a person" : "a person";
    return `Not decided yet: the ML classifier leans ${leans}${chance}, so it waits for ${who}.`;
  }
  if (r.status === "needs_review" && r.method === "judge") {
    // the judge and the classifier disagree: the judge's verdict is booked, not decided
    return `Booked as the judge’s verdict (${label(r.outcome, labels).toLowerCase()}, ${two(r.confidence)}) until a person decides.`;
  }
  return `Decided by ${methodPhrase(r.method)}, confidence ${two(r.confidence)}`;
}

/** Two decimals, or more (up to four) until no two different figures print the same:
 * "0.07 is below its 0.07 line" says nothing; "0.0700 is below its 0.0723 line" does. */
function distinctDigits(values: (number | null | undefined)[], locale: string): number {
  const given = [...new Set(values.filter((v): v is number => v != null))];
  for (const digits of [2, 3, 4]) {
    const f = new Intl.NumberFormat(locale, {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
    if (new Set(given.map((v) => f.format(v))).size === given.length) return digits;
  }
  return 4;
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
