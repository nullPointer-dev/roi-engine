/**
 * Review (design/Coral-Review.dc.html): who decided outcomes and what the judge cost,
 * the wrong classifier on held-out templates with 95% intervals, how well the whole
 * chain does on a held-out set (per class and as a confusion matrix), and the queue
 * of decisions waiting for a person. Each label re-scores ROI and joins the training set.
 */
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";

import { ApiError, post, type S } from "../api/client";
import { useJudgeStatus, useMlMetrics, useReview } from "../api/queries";
import { Bar, StatRow, Swatch } from "../components/marks";
import { ScrollX } from "../components/ScrollX";
import { PageHead } from "../components/PageHead";
import { Panel } from "../components/Panel";
import { EmptyState, Region, SkeletonBlock, SkeletonRows } from "../components/states";
import { monthName } from "../lib/dates";
import { count, money, NO_SCALE, percent, proportion } from "../lib/format";
import { useGlobal } from "../lib/global";
import { inline, label, outcomeMark, OUTCOMES } from "../lib/labels";
import {
  calibrationName,
  cmShade,
  costliest,
  hardest,
  MIN_SUPPORT,
  mistakeTitle,
  reviewChoices,
} from "../lib/review";

const two = (v: number, locale: string) =>
  new Intl.NumberFormat(locale, { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(v);

export function ReviewPage() {
  const g = useGlobal();
  const metrics = useMlMetrics(g.scope());
  const month = g.period ? monthName(g.period, g.money.locale) : "";
  return (
    <main className="page">
      <PageHead
        title="Review"
        sub="Rules decide where they can, the classifier where it is sure, the judge where the classifier isn’t, and people when the two disagree."
      />
      <WhoDecided query={metrics} month={month} />
      <Classifier query={metrics} />
      <div className="grid">
        <PerClass query={metrics} />
        <Confusion query={metrics} />
      </div>
      <Queue labels={metrics.data?.labels ?? null} />
    </main>
  );
}

type MetricsQuery = ReturnType<typeof useMlMetrics>;

function NoModel() {
  const g = useGlobal();
  return (
    <EmptyState title={`No classifier evaluated for ${g.config.label} yet`}>
      Train one with scripts/train.py and evaluate it with scripts/evaluate.py; until then its rules
      decide on their own.
    </EmptyState>
  );
}

/** The judge at run time: requests left today, and whether it judges live. */
/** What the queue holds: "686 transactions wait for a person: 457 the judge has not read
 * yet, 229 it read and disagreed with the classifier", with what only a person can settle
 * (no judge in their config version) and what the rules left to the fallback. */
function queueNote(q: S["ReviewQueue"], loc: string): string {
  const parts: string[] = [];
  if (q.not_read) parts.push(`${count(q.not_read, loc)} the judge has not read yet`);
  if (q.judge_disagreed)
    parts.push(`${count(q.judge_disagreed, loc)} it read and disagreed with the classifier`);
  if (q.without_judge)
    parts.push(
      `${count(q.without_judge, loc)} scored by a config version with no judge, which only a person can settle`,
    );
  if (q.fallback) parts.push(`${count(q.fallback, loc)} the rules left to the fallback`);
  const noun = q.total === 1 ? "transaction waits" : "transactions wait";
  return parts.length
    ? `${count(q.total, loc)} ${noun} for a person: ${parts.join(", ")}.`
    : `${count(q.total, loc)} ${noun} for a person.`;
}

function JudgeBudget() {
  const g = useGlobal();
  const s = useJudgeStatus().data;
  if (!s) return null;
  const left =
    s.remaining != null ? `Judge requests left today: ${count(s.remaining, g.money.locale)}.` : "";
  const live = s.live
    ? s.stopped
      ? ` Live judging has paused: ${s.stopped}; new band items wait for the judge or a person.`
      : ` Live judging is on: new band items are asked in batches of up to five (at most ${count(s.max_per_hour, g.money.locale)} requests an hour, stopping with ${count(s.reserve, g.money.locale)} left).`
    : " Live judging is off: new band items wait for the judge or a person.";
  const failed =
    s.failed_last_hour > 0
      ? ` ${count(s.failed_last_hour, g.money.locale)} ${s.failed_last_hour === 1 ? "request" : "requests"} failed in the last hour; failures count against the day too.`
      : "";
  return (
    <p className="note" aria-label="The judge's budget">
      {left}
      {live}
      {failed}
    </p>
  );
}

function WhoDecided({ query, month }: { query: MetricsQuery; month: string }) {
  const g = useGlobal();
  const loc = g.money.locale;
  return (
    <Panel
      id="who"
      title={`Who decided ${month}’s outcomes`}
      note={`How ${month}’s transactions were decided, then how often the whole chain is right on transactions held out from training`}
    >
      <Region query={query} what="Metrics" skeleton={<SkeletonBlock lines={3} />}>
        {(m) => {
          const total = Object.values(m.decided_by).reduce((s, n) => s + n, 0);
          const ofTotal = (n: number) => percent(total ? n / total : 0, loc, { digits: 1 });
          const share = (k: string) => ofTotal(m.decided_by[k] ?? 0);
          // the classifier's results split: decided automatically, or a provisional
          // leaning in the band that waits for the judge or a person
          const waitingMl = m.waiting?.ml ?? 0;
          const automatic = ofTotal((m.decided_by.ml ?? 0) - waitingMl);
          const provisional = ofTotal(waitingMl);
          const e = m.evaluation;
          return (
            <>
              <section className="statgroup" aria-label={`${month}’s transactions`}>
                <h3>{`${month}’s transactions, ${count(total, loc)} decided`}</h3>
                <StatRow
                  items={[
                    { label: "Decided by a rule", value: share("rule") },
                    { label: "Decided by the classifier on its own", value: automatic },
                    { label: "Leaning, waiting for the judge or a person", value: provisional },
                    {
                      label: "Decided by the judge, in batch runs",
                      value: ofTotal((m.decided_by.judge ?? 0) - (m.judged_live ?? 0)),
                    },
                    { label: "Decided by the judge, live", value: ofTotal(m.judged_live ?? 0) },
                    { label: "Decided by a person", value: share("human") },
                    ...(m.decided_by.fallback
                      ? [{ label: "Left to the fallback", value: share("fallback") }]
                      : []),
                    {
                      // "free models" in the label: the figure stays one short number
                      label:
                        m.judge_cost === 0 && (m.decided_by.judge ?? 0) > 0
                          ? "The judge’s own cost, free models"
                          : "The judge’s own cost",
                      value: money(m.judge_cost, g.money, { scale: NO_SCALE }),
                    },
                  ]}
                />
                <JudgeBudget />
              </section>
              {e ? (
                <section className="statgroup" aria-label="Held-out test set">
                  <h3>{`Held-out test set, ${count(e.transactions, loc)} labelled transactions`}</h3>
                  <StatRow
                    items={[
                      { label: "Accuracy", value: proportion(e.accuracy, loc) },
                      { label: "Macro F1", value: two(e.macro_f1, loc) },
                    ]}
                  />
                </section>
              ) : null}
            </>
          );
        }}
      </Region>
    </Panel>
  );
}

/** "0.94 (0.86 to 0.98)": a figure with its 95% interval. */
function withInterval(
  f: S["Figure"] | null | undefined,
  show: (v: number) => string,
): { value: string; interval: string } {
  if (f?.value == null) return { value: "n/a", interval: "" };
  const interval = f.low != null && f.high != null ? `${show(f.low)} to ${show(f.high)}` : "";
  return { value: show(f.value), interval };
}

/** "4.5%": the share of wrong replies the classifier's figures are stated at. */
function prior(c: S["ClassifierEval"], loc: string): string {
  return c.expected_wrong_share != null
    ? percent(c.expected_wrong_share, loc, { digits: 1 })
    : "an even share of";
}

function classifierTitle(
  c: S["ClassifierEval"],
  checks: S["TrafficChecks"] | null | undefined,
  loc: string,
): string {
  const at =
    c.expected_wrong_share != null
      ? `With about ${prior(c, loc)} of replies wrong, as in normal traffic, `
      : "";
  if (c.automatic_wrong === false) {
    return c.nested && !c.nested.on
      ? `${at}automatic wrong calls are off: on wording it never saw, its wrong calls were not right often enough`
      : `${at}no threshold is precise enough, so the classifier calls nothing wrong on its own`;
  }
  const a = checks?.automatic;
  if (a?.precision != null) {
    const range = a.interval
      ? ` (${percent(a.interval[0]!, loc, { digits: 0 })} to ${percent(a.interval[1]!, loc, { digits: 0 })})`
      : "";
    return `${at}the classifier’s automatic wrong calls are right ${percent(a.precision, loc, { digits: 0 })} of the time${range}`;
  }
  return "The wrong classifier on held-out templates";
}

/** Where automatic wrong calls are switched off (no threshold precise enough, or the nested check). */
function callsOff(c: S["ClassifierEval"]): boolean {
  return c.automatic_wrong === false;
}

/** How the classifier decides on its own: its thresholds, or why it calls nothing wrong. */
function thresholds(c: S["ClassifierEval"], loc: string): string {
  if (!callsOff(c)) {
    return `It calls a reply a success below ${two(c.lo, loc)} and wrong from ${two(c.hi, loc)}.`;
  }
  const n = c.nested;
  const off =
    n && !n.on && n.precision != null
      ? `Automatic wrong calls are off: on templates it never saw, ${percent(n.precision, loc, { digits: 0 })} of its wrong calls were right at ${prior(c, loc)} wrong, below the ${percent(n.min_precision, loc, { digits: 0 })} it needs.`
      : "Automatic wrong calls are off: no threshold is precise enough.";
  return `It calls a reply a success below ${two(c.lo, loc)}. ${off}`;
}

function classifierNote(
  c: S["ClassifierEval"],
  checks: S["TrafficChecks"] | null | undefined,
  loc: string,
): string {
  const a = callsOff(c) ? null : checks?.automatic;
  const traffic = a
    ? `On held-out simulated traffic, at its own share of wrong replies: ${count(a.right, loc)} of ${count(a.calls, loc)} automatic wrong calls were right (95% Wilson interval). `
    : "";
  const e = callsOff(c) ? null : c.precision_exact;
  const exact =
    e?.low != null && e.high != null
      ? `On the corpus test split, weighted to ${prior(c, loc)} wrong, the exact interval is ${percent(e.low, loc, { digits: 0 })} to ${percent(e.high, loc, { digits: 0 })}. `
      : "";
  return `${traffic}${exact}The table is the corpus test split: ${count(c.examples, loc)} held-out examples from ${count(c.templates, loc)} reply templates it never saw; its intervals resample the templates.`;
}

/** The month's wrong share as the scored replies suggest it, next to the assumption. */
function PriorCheck({ months }: { months: S["PriorMonth"][] }) {
  const g = useGlobal();
  const loc = g.money.locale;
  const m = months.find((x) => x.month === g.period) ?? months.at(-1);
  if (!m || m.estimated == null || m.assumed == null) return null;
  const est = percent(m.estimated, loc, { digits: 1 });
  const assumed = percent(m.assumed, loc, { digits: 1 });
  const range =
    m.low != null && m.high != null
      ? ` (${percent(m.low, loc, { digits: 1 })} to ${percent(m.high, loc, { digits: 1 })})`
      : "";
  return (
    <p className="note">
      {`In ${monthName(m.month, loc)}, the ${count(m.replies, loc)} replies it read suggest about ${est} are wrong${range}; the config assumes ${assumed}.`}
      {m.differs
        ? " The assumption is more than 2 points outside that range, so the expected wrong share may need a new config version."
        : ""}
      {m.checked === false
        ? " On simulated traffic this estimate misses the true share here by more than 2 points, so it never warns (docs/ml.md)."
        : ""}
    </p>
  );
}

function Classifier({ query }: { query: MetricsQuery }) {
  const g = useGlobal();
  const loc = g.money.locale;
  const c = query.data?.classifier;
  const cash = (v: number) =>
    money(v, { currency: c?.currency ?? g.money.currency, locale: loc }, { scale: NO_SCALE });
  // one decimal, and 100% only when it is n of n
  const share = (v: number) => proportion(v, loc);
  const num = (v: number) => two(v, loc);
  return (
    <Panel
      id="clf"
      title={
        c
          ? classifierTitle(c, query.data?.evaluation?.checks, loc)
          : "The wrong classifier on held-out templates"
      }
      note={c ? classifierNote(c, query.data?.evaluation?.checks, loc) : undefined}
    >
      <Region query={query} what="Classifier" skeleton={<SkeletonRows columns={3} rows={6} />}>
        {(m) => {
          const k = m.classifier;
          if (!k) return <NoModel />;
          type Row = [string, S["Figure"] | null | undefined, (v: number) => string, string?];
          const rows: Row[] = [];
          if (k.roc_auc) rows.push(["ROC-AUC, any share of wrong replies", k.roc_auc, num]);
          rows.push(
            [`PR-AUC at ${prior(k, loc)} wrong`, k.pr_auc, num],
            // the exact interval, as in the note: it holds even when no success was called wrong
            [
              "Precision of its automatic wrong calls",
              k.precision_exact ?? k.precision_wrong,
              num,
              callsOff(k) ? "off" : undefined,
            ],
            ["Recall of wrong replies, on its own", k.recall_wrong, num],
            ["Decided without the judge or a person", k.automatic, share],
            ["Brier score, lower is better calibrated", k.brier, num],
            ["Money misattributed per 1,000, automatic decisions", k.misattributed_per_1000, cash],
            [
              "Money misattributed per 1,000, including the band’s provisional leanings",
              k.misattributed_with_band_per_1000,
              cash,
            ],
          );
          const j = k.judge;
          return (
            <>
              <table className="tbl">
                <thead>
                  <tr>
                    <th scope="col" style={{ width: "52%" }}>
                      Figure
                    </th>
                    <th scope="col" className="r" style={{ width: "18%" }}>
                      Held out
                    </th>
                    <th scope="col" className="r" style={{ width: "30%" }}>
                      95% interval
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map(([name, f, show, instead]) => {
                    const w = instead ? { value: instead, interval: "" } : withInterval(f, show);
                    return (
                      <tr key={name}>
                        <th scope="row">{name}</th>
                        <td className="r fig">{w.value}</td>
                        <td className="r fig">{w.interval}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              <p className="note">
                {`${thresholds(k, loc)} Its probabilities come from ${calibrationName(k.calibration)}, and its thresholds from this industry’s values and penalties at ${prior(k, loc)} wrong; the band between goes to the judge.`}
                {j
                  ? ` With ${j.model} judging the band, ${share(j.automatic_with_judge)} is decided without a person${j.accuracy_with_judge != null ? ` at ${share(j.accuracy_with_judge)} accuracy` : ""}, and ${share(j.review_share)} goes to review, where the judge and the classifier disagree.`
                  : " With no judge, the band goes to review."}
              </p>
              <PriorCheck months={m.prior ?? []} />
            </>
          );
        }}
      </Region>
    </Panel>
  );
}

function PerClass({ query }: { query: MetricsQuery }) {
  const g = useGlobal();
  const loc = g.money.locale;
  const e = query.data?.evaluation;
  const worst = e ? hardest(e) : null;
  return (
    <Panel
      id="cls"
      className="span-6"
      title={
        worst ? `${label(worst, g.labels)} is the hardest outcome to catch` : "Per-class metrics"
      }
      note={
        e
          ? `On simulated traffic held out from training (${count(e.transactions, loc)} transactions)${worst ? `: F1 ${two(e.per_class[worst]?.f1 ?? 0, loc)} for ${label(worst, g.labels).toLowerCase()}` : ""}. Outcomes with fewer than ${MIN_SUPPORT} examples are too few to judge.`
          : undefined
      }
    >
      <Region query={query} what="Metrics" skeleton={<SkeletonRows columns={6} rows={5} />}>
        {(m) =>
          !m.evaluation ? (
            <NoModel />
          ) : (
            <table className="tbl">
              <thead>
                <tr>
                  <th scope="col" style={{ width: "22%" }}>
                    Outcome
                  </th>
                  <th scope="col" className="r" style={{ width: "14%" }}>
                    Precision
                  </th>
                  <th scope="col" className="r" style={{ width: "12%" }}>
                    Recall
                  </th>
                  <th scope="col" style={{ width: "28%" }}>
                    F1
                  </th>
                  <th scope="col" className="r" style={{ width: "10%" }}>
                    <span className="visually-hidden">F1 value</span>
                  </th>
                  <th scope="col" className="r" style={{ width: "14%" }}>
                    Support
                  </th>
                </tr>
              </thead>
              <tbody>
                {OUTCOMES.map((o) => {
                  const c = m.evaluation?.per_class[o];
                  if (!c || !c.support) return null; // no examples: nothing to show
                  const few = c.support < MIN_SUPPORT;
                  return (
                    <tr key={o}>
                      <th scope="row">
                        <Swatch mark={outcomeMark(o)} />
                        {label(o, g.labels)}
                      </th>
                      <td className="r fig">{few ? "" : two(c.precision, loc)}</td>
                      <td className="r fig">{few ? "" : two(c.recall, loc)}</td>
                      <td>
                        {few ? (
                          <span className="note">Too few to judge</span>
                        ) : (
                          <Bar thin share={c.f1} mark="m-main" />
                        )}
                      </td>
                      <td className="r fig">
                        {few ? (
                          ""
                        ) : o === worst ? (
                          <strong>{two(c.f1, loc)}</strong>
                        ) : (
                          two(c.f1, loc)
                        )}
                      </td>
                      <td className="r fig">{count(c.support, loc)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )
        }
      </Region>
    </Panel>
  );
}

function Confusion({ query }: { query: MetricsQuery }) {
  const g = useGlobal();
  const loc = g.money.locale;
  const e = query.data?.evaluation;
  const flag = e ? costliest(e) : null;
  return (
    <Panel
      id="cm"
      className="span-6"
      title={flag ? mistakeTitle(flag, g.labels) : "Confusion matrix"}
      note="Rows are the true outcome, columns the decision. Shade is the share of the row; the outlined cell is the costliest mistake."
    >
      <Region query={query} what="Metrics" skeleton={<SkeletonRows columns={6} rows={5} />}>
        {(m) =>
          !m.evaluation ? (
            <NoModel />
          ) : (
            <table className="hm cm">
              <thead>
                <tr>
                  <th scope="col" style={{ width: "20%", textAlign: "left" }}>
                    True outcome
                  </th>
                  {OUTCOMES.map((o) => (
                    <th key={o} scope="col" style={{ width: "16%" }}>
                      {label(o, g.labels)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {OUTCOMES.map((t) => {
                  const row = m.evaluation?.confusion[t] ?? {};
                  const total = Object.values(row).reduce((s, n) => s + n, 0);
                  return (
                    <tr key={t}>
                      <th scope="row">{label(t, g.labels)}</th>
                      {OUTCOMES.map((d) => {
                        const n = row[d] ?? 0;
                        const flagged = flag?.truth === t && flag.decided === d;
                        return (
                          <td
                            key={d}
                            className={`${cmShade(n, total)} fig${flagged ? " cm-flag" : ""}`}
                          >
                            {count(n, loc)}
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )
        }
      </Region>
    </Panel>
  );
}

function Queue({ labels }: { labels: number | null }) {
  const g = useGlobal();
  const loc = g.money.locale;
  const queue = useReview(g.scope({ limit: "20" }));
  const client = useQueryClient();
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const decide = async (item: S["ReviewItem"], outcome: string) => {
    setBusy(item.transaction_id);
    setError(null);
    try {
      await post(`/review/${encodeURIComponent(item.transaction_id)}`, {
        outcome,
        tenant: item.tenant,
      });
      await client.invalidateQueries();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "the label was not saved");
    } finally {
      setBusy(null);
    }
  };

  const q = queue.data;
  return (
    <Panel
      id="queue"
      title="Waiting for a person"
      note={
        q &&
        `${queueNote(q, loc)} Each label re-scores ROI and joins the training set${labels != null ? `, ${count(labels, loc)} labels so far` : ""}.`
      }
      tools={
        <Link to={g.linkTo("/transactions", { status: "needs_review" })}>Open in transactions</Link>
      }
    >
      {error && (
        <p className="callout" role="alert">
          {error}
        </p>
      )}
      <Region
        query={queue}
        what="The review queue"
        skeleton={<SkeletonRows columns={4} rows={4} />}
        isEmpty={(r) => r.items.length === 0}
        empty={<EmptyState title="Nothing is waiting for a person in this period" />}
      >
        {(r) => (
          <ScrollX>
            <table className="tbl" style={{ minWidth: 860 }}>
              <thead>
                <tr>
                  <th scope="col" style={{ width: "20%" }}>
                    Transaction
                  </th>
                  <th scope="col" style={{ width: "38%" }}>
                    What was said
                  </th>
                  <th scope="col" style={{ width: "14%" }}>
                    So far
                  </th>
                  <th scope="col" className="r" style={{ width: "28%" }}>
                    Your label
                  </th>
                </tr>
              </thead>
              <tbody>
                {r.items.map((item) => {
                  const [confirm, other] = reviewChoices(item.outcome);
                  return (
                    <tr key={`${item.tenant}/${item.transaction_id}`}>
                      <th scope="row">
                        <Link
                          className="fig"
                          to={g.linkTo("/transactions", {
                            txn: item.transaction_id,
                            status: "needs_review",
                          })}
                        >
                          {item.transaction_id}
                        </Link>
                        <span className="note" style={{ display: "block" }}>
                          {label(item.journey, g.labels)}, {inline(label(item.channel, g.labels))}
                        </span>
                      </th>
                      <td>
                        {item.request && <p className="prose">“{item.request}”</p>}
                        {(item.context ?? []).length > 0 && (
                          <p className="note">
                            Then said: {(item.context ?? []).map((c) => `“${c}”`).join(" ")}
                          </p>
                        )}
                        <p className="note">{item.reply ?? item.reason}</p>
                      </td>
                      <td>
                        {item.classifier_leaned ? (
                          // the judge and the classifier disagree: both opinions
                          <>
                            Judge: {inline(label(item.outcome, g.labels))}{" "}
                            <span className="fig">{two(item.confidence, loc)}</span>
                            <span className="note" style={{ display: "block" }}>
                              Classifier: leaned {inline(label(item.classifier_leaned, g.labels))}
                              {item.p_wrong != null && (
                                <>
                                  {" "}
                                  (chance of wrong{" "}
                                  <span className="fig">{two(item.p_wrong, loc)}</span>)
                                </>
                              )}
                            </span>
                          </>
                        ) : (
                          <>
                            {label(item.custom_label ?? item.outcome, g.labels)}{" "}
                            <span className="fig">{two(item.confidence, loc)}</span>
                          </>
                        )}
                      </td>
                      <td className="r">
                        <div className="tools" style={{ justifyContent: "flex-end" }}>
                          <button
                            className="btn"
                            type="button"
                            disabled={busy === item.transaction_id}
                            onClick={() => void decide(item, confirm)}
                          >
                            Confirm {inline(label(confirm, g.labels))}
                          </button>
                          <button
                            className="btn"
                            type="button"
                            disabled={busy === item.transaction_id}
                            onClick={() => void decide(item, other)}
                          >
                            Mark {inline(label(other, g.labels))}
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </ScrollX>
        )}
      </Region>
    </Panel>
  );
}
