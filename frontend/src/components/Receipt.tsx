/**
 * The receipt, opened in place under its row in the ledger: the money band, then where
 * the money went (a waterfall from the value or penalty down to net return), how the
 * outcome was decided (rules, classifier, judge, person) and what was said, then the
 * config and hash it was scored with.
 */
import type { S } from "../api/client";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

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
} from "../lib/labels";
import { Tag } from "./marks";
import { Link } from "react-router";
import { waterfall } from "../lib/ledger";
import { Region, SkeletonBlock } from "./states";

const exact = { scale: NO_SCALE };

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

const two = (v: number, locale: string) =>
  new Intl.NumberFormat(locale, { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(v);

export function ReceiptInPlace({
  id,
  tenant,
  onClose,
}: {
  id: string;
  tenant: string | undefined;
  onClose: () => void;
}) {
  const receipt = useReceipt(id, tenant);
  return (
    <div className="rcpt" id={`rcpt-${id}`} role="region" aria-label={`Receipt for ${id}`}>
      <Region query={receipt} what="The receipt" skeleton={<SkeletonBlock lines={8} />}>
        {(r) => <Slip r={r} onClose={onClose} />}
      </Region>
    </div>
  );
}

function Slip({ r, onClose }: { r: S["Receipt"]; onClose: () => void }) {
  const g = useGlobal();
  const m = { currency: r.currency, locale: r.locale };
  const extends_ = r.lineage.slice(0, -1);
  const model = r.model_version
    ? ` Classifier ${r.model_version}${r.model_hash ? `, sha ${r.model_hash.slice(0, 7)}` : ""}.`
    : "";
  const [copied, setCopied] = useState(false);
  const copy = () => {
    void navigator.clipboard?.writeText(window.location.href);
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };
  return (
    <>
      <div className="rcpt__band">
        <div className="rcpt__fig">
          <span className="note">Net return</span>
          <span className="netfig fig">{money(r.net_value, m, { ...exact, sign: true })}</span>
        </div>
        <div className="rcpt__fig">
          <span className="note">ROI</span>
          <span className="rcpt__num fig">{percent(r.roi, m.locale, { sign: true }) || "n/a"}</span>
        </div>
        <div className="rcpt__fig">
          <span className="note">Cost to serve</span>
          <span className="rcpt__num fig">{money(r.cost_to_serve, m, exact)}</span>
        </div>
        <div className="rcpt__fig">
          <span className="note">{r.outcome_value >= 0 ? "Value" : "Penalty"}</span>
          <span className="rcpt__num fig">
            {money(r.outcome_value, m, { ...exact, sign: true })}
          </span>
        </div>
        <div className="rcpt__meta">
          <Tag>{humanise(r.status)}</Tag>
          <span>{instantLabel(r.ts, m.locale, g.timezone)}</span>
          <span className="note">
            {`${label(r.transaction_type, g.labels)}. ${label(r.handling_mode, g.labels)}, owned by ${label(r.primary_team, g.labels)}.`}
          </span>
        </div>
      </div>
      <div className="rcpt__cols">
        <MoneyWent r={r} />
        <section className="rcpt__col" aria-label="How it was decided">
          <h3>How it was decided</h3>
          <Steps r={r} />
        </section>
        <Said r={r} />
      </div>
      <div className="rcpt__foot">
        <p className="note">
          Scored with {r.config_name} config v{r.config_version}, sha {r.config_hash.slice(0, 7)}
          {extends_.length > 0 && `, on ${extends_.join(" and ")}`}.{model}
        </p>
        <div className="tools">
          <button className="btn" type="button" onClick={copy}>
            {copied ? "Link copied" : "Copy link"}
          </button>
          {r.status === "needs_review" && (
            <Link className="btn" to={g.linkTo("/review")}>
              Label it in Review
            </Link>
          )}
          <button className="btn" type="button" onClick={onClose}>
            Close
          </button>
        </div>
      </div>
    </>
  );
}

/** Where the money went: the value or penalty, each cost taken off, down to net return. */
function MoneyWent({ r }: { r: S["Receipt"] }) {
  const g = useGlobal();
  const m = { currency: r.currency, locale: r.locale };
  const w = waterfall(
    r.outcome_value,
    r.cost_lines.map((l) => ({ amount: l.amount, provenance: l.provenance })),
    r.net_value,
  );
  const pct = (v: number) => `${v.toFixed(3)}%`;
  const rows = [
    {
      key: "value",
      label: r.value_rule ? describeValueRule(r.value_rule, g.labels) : "No value rule matched",
      detail: `Set by ${r.config_name} v${r.config_version}`,
      amount: money(r.outcome_value, m, { ...exact, sign: true }),
      fill: r.outcome_value >= 0 ? "is-val o-l" : "is-pen o-r",
      seg: w.value,
      total: false,
    },
    ...r.cost_lines.map((l, i) => ({
      key: `${l.driver}-${i}`,
      label: l.driver === "judge" ? "The judge" : (l.label ?? humanise(l.driver)),
      detail: costDetail(l, m, g.labels),
      amount: money(-l.amount, m, exact),
      fill: `${l.provenance === "measured" ? "is-m" : "is-a"} o-r`,
      seg: w.costs[i]!,
      total: false,
    })),
    {
      key: "net",
      label: "Net return",
      detail: `ROI ${percent(r.roi, m.locale, { sign: true }) || "n/a"}`,
      amount: money(r.net_value, m, { ...exact, sign: true }),
      fill: r.net_value >= 0 ? "is-pos o-l" : "is-neg o-r",
      seg: w.net,
      total: true,
    },
  ];
  return (
    <section className="rcpt__col" aria-label="Where the money went">
      <h3>Where the money went</h3>
      <ol className="wf">
        {rows.map((row, i) => (
          <li key={row.key} className={row.total ? "wf__row is-total" : "wf__row"}>
            <span className="wf__lbl">
              {row.label}
              <span className="wf__d">{row.detail}</span>
            </span>
            <span className="wf__bar" aria-hidden="true">
              <span
                className={`wf__fill ${row.fill}`}
                style={{
                  left: pct(row.seg.left),
                  width: pct(row.seg.width),
                  animationDelay: `${110 * i}ms`,
                }}
              />
            </span>
            <span className="wf__amt">{row.amount}</span>
          </li>
        ))}
      </ol>
      <p className="wf__key">
        <span>
          <span className="wf__sw is-m" />
          Measured for this transaction
        </span>
        <span>
          <span className="wf__sw is-a" />
          Allocated from a shared bill
        </span>
      </p>
      {r.waste > 0 && (
        <p className="callout">Waste: {money(r.waste, m, exact)} spent after the loop began.</p>
      )}
      {r.missing_signals.length > 0 && (
        <p className="callout">Missing signals, counted as zero: {r.missing_signals.join(", ")}.</p>
      )}
    </section>
  );
}

/** A cost line's detail: what it measured and at what rate, its source, its owner. */
function costDetail(
  l: S["CostLineOut"],
  m: { currency: string; locale: string },
  labels: Labels,
): string {
  return [
    l.driver === "judge"
      ? `${count(l.units ?? 0, m.locale)} tokens${l.amount === 0 ? " on a free model" : ""}`
      : l.units != null && l.rate != null
        ? unitsText(l.units, l.rate, l.signal, {
            currency: l.original_currency ?? m.currency,
            locale: m.locale,
          })
        : null,
    `${humanise(l.category).toLowerCase()}, ${l.provenance}`,
    l.owner_team ? `owned by ${label(l.owner_team, labels)}` : null,
  ]
    .filter(Boolean)
    .join("; ");
}

type Step = {
  title: string;
  state: string;
  cls: "is-dec" | "is-done" | "is-skip" | "is-wait";
  text?: string;
  scale?: S["ClassifierStep"];
  quote?: string;
  meta?: string;
  ask?: boolean;
};

/** Rules, classifier, judge, person: today's sentences, one step each. */
function stepsOf(r: S["Receipt"], labels: Labels, timeZone: string): Step[] {
  const loc = r.locale;
  const t = r.trail;
  const out = (o: string) => label(o, labels).toLowerCase();
  const c = t?.classifier ?? null;
  const ruleDecided = !t || t.rule_decided || r.method === "rule" || r.method === "fallback";
  const steps: Step[] = [
    ruleDecided
      ? { title: "Rules", state: "Decided", cls: "is-dec", text: why(r) }
      : { title: "Rules", state: "Passed on", cls: "is-done", text: why(r) },
  ];
  if (!c) {
    steps.push({
      title: "Classifier",
      state: "Not asked",
      cls: "is-skip",
      text: "A rule settled it first.",
    });
  } else {
    const digits = distinctDigits([c.p_wrong, c.lo, c.hi, c.guard?.line], loc);
    const fig = (v: number) =>
      new Intl.NumberFormat(loc, {
        minimumFractionDigits: digits,
        maximumFractionDigits: digits,
      }).format(v);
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
      ? ` ${fig(c.p_wrong)} is ${gd.crossed === "success" ? "below" : "above"} its ${fig(gd.line)} ${gd.crossed} line, but only because of how the customer behaved afterwards. Read on its own, the text is less sure, and behaviour never decides alone, so it passes it on, leaning ${out(gd.leans)} (${two(gd.text_side, loc)}).`
      : c.decided
        ? ` So it decided: ${out(r.outcome)}.`
        : ` That is in between, so it leans ${out(c.leans)} and passes it on.`;
    steps.push({
      title: "Classifier",
      state: c.decided ? "Decided" : "Passed on",
      cls: c.decided ? "is-dec" : "is-done",
      text: `The classifier puts the chance of wrong at ${fig(c.p_wrong)}${share}.${edges}${then}`,
      scale: c,
    });
  }
  const j = t?.judge ?? null;
  if (j) {
    steps.push({
      title: "Judge",
      state: j.agreed ? "Decided" : "Disagreed",
      cls: j.agreed ? "is-dec" : "is-done",
      text: `The judge reads it as ${out(j.label)} (confidence ${two(j.confidence, loc)}). ${
        j.agreed
          ? "It agrees with the classifier, so it decided."
          : "It disagrees with the classifier, so a person decides."
      }`,
      quote: j.reason,
      meta: provenance(
        { model: j.model, at: j.at, live: j.live, latency_s: j.latency_s },
        loc,
        timeZone,
      ),
    });
  } else if (r.judge) {
    // judged, with no trail to say more: who judged it and when
    steps.push({
      title: "Judge",
      state: r.status === "needs_review" ? "Disagreed" : "Decided",
      cls: r.status === "needs_review" ? "is-done" : "is-dec",
      meta: provenance(r.judge, loc, timeZone),
    });
  } else if (
    t?.waiting_for === "judge_or_person" ||
    (r.status === "needs_review" && r.method === "ml" && r.judge_available)
  ) {
    steps.push({
      title: "Judge",
      state: "Waiting",
      cls: "is-wait",
      text: "The judge hasn’t read this reply yet.",
      ask: r.status === "needs_review" && r.method === "ml" && r.judge_available,
    });
  } else {
    steps.push({
      title: "Judge",
      state: "Not needed",
      cls: "is-skip",
      text: ruleDecided ? "A rule settled it." : "The classifier was sure.",
    });
  }
  const p = t?.person ?? null;
  if (p) {
    const who = p.author ? `A person (${p.author})` : "A person";
    steps.push({
      title: "Person",
      state: "Decided",
      cls: "is-dec",
      text: `${who} labelled it ${out(p.label)} on ${instantLabel(p.at, loc, timeZone)}${p.reason ? `: ${p.reason.replace(/\.$/, "")}` : ""}.`,
    });
  } else if (t?.waiting_for === "person") {
    steps.push({
      title: "Person",
      state: "Waiting",
      cls: "is-wait",
      text:
        !r.judge_available && !j
          ? `It waits for a person: ${r.config_name} v${r.config_version} has no judge.`
          : "It waits in Review for a label, which re-scores this receipt and joins the training set.",
    });
  } else if (t?.waiting_for === "judge_or_person") {
    steps.push({
      title: "Person",
      state: "If needed",
      cls: "is-skip",
      text: "It goes to Review if the judge disagrees.",
    });
  } else {
    steps.push({
      title: "Person",
      state: "Not needed",
      cls: "is-skip",
      text: t?.fallback ? "Nothing else could decide it, so the fallback applied." : undefined,
    });
  }
  return steps;
}

function Steps({ r }: { r: S["Receipt"] }) {
  const g = useGlobal();
  const steps = stepsOf(r, g.labels, g.timezone);
  return (
    <>
      <ol className="steps" aria-label="How it was decided">
        {steps.map((s, i) => (
          <li key={s.title} className={`step ${s.cls}`}>
            <span className="step__n" aria-hidden="true">
              {i + 1}
            </span>
            <div className="step__b">
              <p className="step__h">
                {s.title}
                <span className="step__s">{s.state}</span>
              </p>
              {s.text && <p className="step__t">{s.text}</p>}
              {s.scale && <PScale c={s.scale} locale={r.locale} />}
              {s.quote && <blockquote className="step__q">“{s.quote}”</blockquote>}
              {s.meta && <p className="step__m">{s.meta}</p>}
              {s.ask && <AskJudge id={r.transaction_id} tenant={r.tenant} />}
            </div>
          </li>
        ))}
      </ol>
      <p className="note">{decidedBy(r, r.locale, g.labels)}</p>
    </>
  );
}

/** The classifier's chance of wrong on 0 to 1: success below lo, the judge's band from lo,
 * and calls of wrong from hi only when it makes them. */
function PScale({ c, locale }: { c: S["ClassifierStep"]; locale: string }) {
  const lo = c.lo ?? 0;
  const hi = c.automatic_wrong && c.hi != null ? Math.min(1, c.hi) : 1;
  const pc = (v: number) => `${(Math.max(0, Math.min(1, v)) * 100).toFixed(2)}%`;
  return (
    <div
      className="pscale"
      role="img"
      aria-label={`Chance the reply is wrong: ${two(c.p_wrong, locale)} on a scale from 0 to 1. Below ${two(lo, locale)} the classifier calls a success on its own.`}
    >
      <span className="pscale__track">
        <span className="pscale__ok" style={{ width: pc(lo) }} />
        <span className="pscale__band" style={{ left: pc(lo), right: `calc(100% - ${pc(hi)})` }} />
        {hi < 1 && (
          <span
            className="pscale__ok"
            style={{ left: pc(hi), width: `calc(100% - ${pc(hi)})`, background: "var(--viz-r1)" }}
          />
        )}
      </span>
      <span className="pscale__dot" style={{ left: pc(c.p_wrong) }} />
      <span className="pscale__lbl pscale__lbl--mid" style={{ left: pc(lo) }}>
        {two(lo, locale)}
      </span>
      <span className="pscale__lbl" style={{ right: 0 }}>
        1
      </span>
    </div>
  );
}

/** What was said: the customer's turns and the reply as bubbles, then what they did. */
function Said({ r }: { r: S["Receipt"] }) {
  const g = useGlobal();
  const loc = r.locale;
  const x = r.exchange;
  const turns = x ? [x.request, ...(x.context ?? [])].filter((t): t is string => Boolean(t)) : [];
  const more = turns.length - 3;
  const note = x?.reply
    ? null
    : r.outcome === "errored"
      ? "Nothing to read: the bot timed out before it answered."
      : r.outcome === "no_answer"
        ? "No reply: the chat closed after going quiet."
        : r.handling_mode && r.handling_mode !== "ai_only"
          ? "A person took it over, so there’s no bot reply to read."
          : "No reply recorded.";
  // the engine's own derived signals, and behaviour through the config's signal names
  const sig = r.signals as Record<string, unknown>;
  const num = (k: string) => (typeof sig[k] === "number" ? (sig[k] as number) : null);
  const b = r.behaviour ?? {};
  const chips = [
    turns.length ? `${turns.length} customer ${turns.length === 1 ? "turn" : "turns"}` : null,
    (num("loop_score") ?? 0) > 0 ? `Loop score ${two(num("loop_score")!, loc)}` : null,
    num("loop_start") ? `Loop from turn ${num("loop_start")}` : null,
    num("duration_s") ? `${count(Math.round(num("duration_s")!), loc)} s long` : null,
    b.rephrased ? "Rephrased" : null,
    b.recontacted ? "Came back later" : null,
    b.escalated ? "Asked for a person" : null,
    b.negative ? "Negative reply" : null,
    sig.idle_closed ? "Went quiet" : null,
  ].filter((c): c is string => Boolean(c));
  const signals = Object.entries(r.signals)
    .map(([k, v]) => [k, signalValue(v, loc)] as const)
    .filter((e): e is readonly [string, string] => e[1] !== null);
  const earlier = r.history.filter((h) => h.seq !== Math.max(...r.history.map((h2) => h2.seq)));
  const m = { currency: r.currency, locale: loc };
  return (
    <section className="rcpt__col" aria-label="What was said">
      <h3>What was said</h3>
      {turns.length > 0 || x?.reply ? (
        <ol className="talk">
          {turns.slice(0, 3).map((t, i) => (
            <li key={i} className="msg">
              <span className="msg__who">{i === 0 ? "Customer" : `Customer, turn ${i + 1}`}</span>
              <p className="msg__t">{t}</p>
            </li>
          ))}
          {more > 0 && (
            <li className="msg is-more">
              <p className="msg__t">
                {`${more} more ${more === 1 ? "turn" : "turns"}${r.outcome === "looped" ? " asking the same thing" : ""}`}
              </p>
            </li>
          )}
          {x?.reply && (
            <li className="msg is-bot">
              <span className="msg__who">Bot</span>
              <p className="msg__t">{x.reply}</p>
            </li>
          )}
        </ol>
      ) : null}
      {note && <p className="note">{note}</p>}
      {chips.length > 0 && (
        <ul className="chips" aria-label="Signals">
          {chips.map((c) => (
            <li key={c} className="chip">
              {c}
            </li>
          ))}
        </ul>
      )}
      {signals.length > 0 && (
        <details className="receipt__signals">
          <summary>{`All signals (${count(signals.length, loc)})`}</summary>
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
    </section>
  );
}
