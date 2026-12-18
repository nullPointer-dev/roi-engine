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
import { useMlMetrics, useReview } from "../api/queries";
import { Bar, StatRow, Swatch } from "../components/marks";
import { PageHead } from "../components/PageHead";
import { Panel } from "../components/Panel";
import { EmptyState, Region, SkeletonBlock, SkeletonRows } from "../components/states";
import { monthName } from "../lib/dates";
import { count, money, NO_SCALE, percent } from "../lib/format";
import { useGlobal } from "../lib/global";
import { inline, label, outcomeMark, OUTCOMES } from "../lib/labels";
import { cmShade, costliest, hardest, mistakeTitle, reviewChoices } from "../lib/review";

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

function WhoDecided({ query, month }: { query: MetricsQuery; month: string }) {
  const g = useGlobal();
  const loc = g.money.locale;
  const e = query.data?.evaluation;
  return (
    <Panel
      id="who"
      title={`Who decided ${month}’s outcomes`}
      note={
        e ? `Held-out test set of ${count(e.transactions, loc)} labelled transactions` : undefined
      }
    >
      <Region query={query} what="Metrics" skeleton={<SkeletonBlock lines={3} />}>
        {(m) => {
          const total = Object.values(m.decided_by).reduce((s, n) => s + n, 0);
          const share = (k: string) =>
            percent(total ? (m.decided_by[k] ?? 0) / total : 0, loc, { digits: 1 });
          return (
            <StatRow
              items={[
                ...(m.evaluation
                  ? [
                      {
                        label: "Accuracy",
                        value: percent(m.evaluation.accuracy, loc, { digits: 1 }),
                      },
                      { label: "Macro F1", value: two(m.evaluation.macro_f1, loc) },
                    ]
                  : []),
                { label: "Decided by a rule", value: share("rule") },
                { label: "Decided by the classifier", value: share("ml") },
                { label: "Decided by the judge", value: share("judge") },
                { label: "Decided by a person", value: share("human") },
                ...(m.decided_by.fallback
                  ? [{ label: "Left to the fallback", value: share("fallback") }]
                  : []),
                {
                  label: "The judge’s own cost",
                  value: money(m.judge_cost, g.money, { scale: NO_SCALE }),
                },
              ]}
            />
          );
        }}
      </Region>
    </Panel>
  );
}

/** "0.94 (0.86 to 0.98)": a figure with its 95% interval. */
function withInterval(
  f: S["Figure"],
  show: (v: number) => string,
): { value: string; interval: string } {
  if (f.value == null) return { value: "None", interval: "" };
  const interval = f.low != null && f.high != null ? `${show(f.low)} to ${show(f.high)}` : "";
  return { value: show(f.value), interval };
}

function Classifier({ query }: { query: MetricsQuery }) {
  const g = useGlobal();
  const loc = g.money.locale;
  const c = query.data?.classifier;
  const cash = (v: number) =>
    money(v, { currency: c?.currency ?? g.money.currency, locale: loc }, { scale: NO_SCALE });
  const share = (v: number) => percent(v, loc, { digits: 0 });
  const num = (v: number) => two(v, loc);
  return (
    <Panel
      id="clf"
      title={
        c?.precision_wrong.value != null
          ? `When the classifier calls a reply wrong on its own, it is right ${share(c.precision_wrong.value)} of the time`
          : "The wrong classifier on held-out templates"
      }
      note={
        c
          ? `${count(c.examples, loc)} held-out examples from ${count(c.templates, loc)} reply templates it never saw; 95% intervals resample the templates`
          : undefined
      }
    >
      <Region query={query} what="Classifier" skeleton={<SkeletonRows columns={3} rows={6} />}>
        {(m) => {
          const k = m.classifier;
          if (!k) return <NoModel />;
          const rows: [string, S["Figure"], (v: number) => string][] = [
            ["PR-AUC, wrong as the positive class", k.pr_auc, num],
            ["Precision of its automatic wrong calls", k.precision_wrong, num],
            ["Recall of wrong replies, on its own", k.recall_wrong, num],
            ["Decided without the judge or a person", k.automatic, share],
            ["Brier score, lower is better calibrated", k.brier, num],
            ["Money its mistakes misattribute, per 1,000", k.misattributed_per_1000, cash],
          ];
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
                  {rows.map(([name, f, show]) => {
                    const w = withInterval(f, show);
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
                {`It calls a reply a success below ${num(k.lo)} and wrong from ${num(k.hi)} (${k.calibration === "platt" ? "Platt" : "isotonic"} calibration, thresholds set from this industry’s values and penalties); the band between goes to the judge.`}
                {j
                  ? ` With ${j.model} judging the band, ${share(j.automatic_with_judge)} is decided without a person${j.accuracy_with_judge != null ? ` at ${share(j.accuracy_with_judge)} accuracy` : ""}, and ${share(j.review_share)} goes to review, where the judge and the classifier disagree.`
                  : " With no judge, the band goes to review."}
              </p>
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
        e && worst
          ? `Recall ${two(e.per_class[worst]?.recall ?? 0, loc)} on the held-out set`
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
                  if (!c) return null;
                  return (
                    <tr key={o}>
                      <th scope="row">
                        <Swatch mark={outcomeMark(o)} />
                        {label(o, g.labels)}
                      </th>
                      <td className="r fig">{two(c.precision, loc)}</td>
                      <td className="r fig">
                        {o === worst ? <strong>{two(c.recall, loc)}</strong> : two(c.recall, loc)}
                      </td>
                      <td>
                        <Bar thin share={c.f1} mark="m-main" />
                      </td>
                      <td className="r fig">{two(c.f1, loc)}</td>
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
        `${count(q.total, loc)} transactions the classifier was unsure of and no judge settled, or that the rules left to the fallback. Each label re-scores ROI and joins the training set${labels != null ? `, ${count(labels, loc)} labels so far` : ""}.`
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
          <div className="wrap-x">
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
                    Leans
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
                        {label(item.custom_label ?? item.outcome, g.labels)}{" "}
                        <span className="fig">{two(item.confidence, loc)}</span>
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
          </div>
        )}
      </Region>
    </Panel>
  );
}
