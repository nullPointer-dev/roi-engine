/**
 * Review (design/Coral-Review-v2.dc.html): who settled each outcome (rules, then the
 * classifier, then the LLM judge, then a person) as a funnel; the queue as an inbox
 * that shows one transaction at a time, with both opinions and the money each answer
 * moves; and how often the machine is right, as one ribbon per outcome. The full
 * evaluation (the classifier's figures, per-class metrics, the confusion matrix) opens
 * on request. Each label re-scores the transaction and joins the training set.
 */
import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router";

import { ApiError, del, post, type S } from "../api/client";
import { useJudgeStatus, useMlMetrics, useReview, useVersion } from "../api/queries";
import { AskJudge } from "../components/AskJudge";
import { Bar, Swatch } from "../components/marks";
import { PageHead } from "../components/PageHead";
import { Panel } from "../components/Panel";
import { EmptyState, Region, SkeletonBlock, SkeletonRows } from "../components/states";
import { monthName } from "../lib/dates";
import { count, money, NO_SCALE, percent, proportion, scaleFor } from "../lib/format";
import { useGlobal } from "../lib/global";
import { inline, label, outcomeMark, OUTCOMES } from "../lib/labels";
import {
  calibrationName,
  cmShade,
  costliest,
  hardest,
  MIN_SUPPORT,
  mistakeTitle,
  funnel,
  type Kind,
  reviewChoices,
  ribbons,
} from "../lib/review";
import { countWords } from "../lib/rules";

const two = (v: number, locale: string) =>
  new Intl.NumberFormat(locale, { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(v);

const KINDS: Kind[] = ["all", "disagreed", "not_read"];

type JudgeCfg = { models?: string[]; batch_size?: number; price_in?: number; price_out?: number };

export function ReviewPage() {
  const g = useGlobal();
  const [params] = useSearchParams();
  const asked = params.get("kind") as Kind | null;
  const kind: Kind = asked && KINDS.includes(asked) ? asked : "all";
  const metrics = useMlMetrics(g.scope());
  const queue = useReview(g.scope({ limit: "20", ...(kind === "all" ? {} : { kind }) }));
  const live = useVersion(g.industry, g.config.live_version);
  const judgeCfg = ((
    live.data?.resolved as { classification?: { ml?: { judge?: JudgeCfg | null } } }
  )?.classification?.ml?.judge ?? null) as JudgeCfg | null;
  const month = g.period ? monthName(g.period, g.money.locale) : "the period";
  const q = queue.data;
  return (
    <main className="page">
      <PageHead
        title="Review"
        sub={`Who settled each ${month} outcome, how sure each one is, and the ${q ? count(q.total, g.money.locale) : ""} that need a person.`}
      />
      <Funnel
        metrics={metrics}
        queue={queue}
        month={month}
        judgeCfg={live.data ? judgeCfg : undefined}
      />
      <Inbox metrics={metrics} queue={queue} month={month} kind={kind} judgeCfg={judgeCfg} />
      <Accuracy metrics={metrics} />
    </main>
  );
}

type MetricsQuery = ReturnType<typeof useMlMetrics>;
type QueueQuery = ReturnType<typeof useReview>;

const Arrow = () => (
  <svg width="28" height="12" viewBox="0 0 28 12" fill="none" aria-hidden="true">
    <path
      d="M1 6h24m0 0l-4-4m4 4l-4 4"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  </svg>
);

function judgeWords(j: JudgeCfg | null | undefined): string {
  const n = j?.models?.length ?? 0;
  const free = !j?.price_in && !j?.price_out;
  return `${countWords(n)} ${free ? "free " : ""}${n === 1 ? "model" : "models"}`;
}

function Funnel({
  metrics,
  queue,
  month,
  judgeCfg,
}: {
  metrics: MetricsQuery;
  queue: QueueQuery;
  month: string;
  judgeCfg: JudgeCfg | null | undefined;
}) {
  const g = useGlobal();
  const loc = g.money.locale;
  const m = metrics.data;
  const q = queue.data;
  const total = m ? Object.values(m.decided_by).reduce((s, n) => s + n, 0) : 0;
  return (
    <section className="panel" aria-labelledby="fun-h">
      <div className="panel__head">
        <div>
          <h2 id="fun-h">{`How ${count(total, loc)} ${month} transactions got their outcome`}</h2>
          <p className="note">
            The first one that is sure settles it: fixed rules, then the classifier, then the LLM
            judge, then a person.
          </p>
        </div>
      </div>
      <Region query={metrics} what="Metrics" skeleton={<SkeletonBlock lines={6} />}>
        {(m) => {
          if (!q) return <SkeletonBlock lines={4} />;
          const f = funnel(m, q);
          const share = (n: number) => percent(f.total ? n / f.total : 0, loc, { digits: 0 });
          const pct = (n: number) => percent(f.total ? n / f.total : 0, loc, { digits: 1 });
          const drift = (m.prior ?? []).at(-1);
          const e = m.evaluation;
          const j = m.classifier?.judge;
          const hasJudge = judgeCfg !== null;
          const stake = money(q.at_stake, g.money, {
            scale: scaleFor([q.at_stake], loc, 1000),
            digits: 1,
          });
          const each = money(q.total ? q.at_stake / q.total : 0, g.money, {
            scale: NO_SCALE,
            digits: 0,
          });
          return (
            <>
              <div className="fun">
                <div className="stage">
                  <h3 className="stage__h">Rules</h3>
                  <p className="stage__big">
                    <b>{count(f.rule, loc)}</b>
                    <span>{share(f.rule)}</span>
                  </p>
                  <p className="stage__what">
                    Errors, loops, no answers, wrong teams and people’s resolutions, read straight
                    from the event.
                  </p>
                  <p className="stage__sure">
                    <span className="fig">Exact</span>
                    <small>The event says what happened</small>
                  </p>
                </div>
                <div className="hand">
                  <b>{count(f.toClassifier, loc)}</b>
                  <Arrow />
                  <small>bot replies go on</small>
                </div>
                <div className="stage">
                  <h3 className="stage__h">Classifier</h3>
                  <p className="stage__big">
                    <b>{count(f.classifier, loc)}</b>
                    <span>{share(f.classifier)}</span>
                  </p>
                  <p className="stage__what">
                    Reads each bot reply and what the customer did next. Settles the ones it is sure
                    were answered.
                  </p>
                  {drift?.differs && drift.estimated != null && drift.assumed != null && (
                    <span className="flag">
                      <svg
                        width="12"
                        height="12"
                        viewBox="0 0 12 12"
                        fill="none"
                        aria-hidden="true"
                      >
                        <path
                          d="M6 1.5l4.5 8.5h-9L6 1.5z"
                          stroke="currentColor"
                          strokeWidth="1.25"
                          strokeLinejoin="round"
                        />
                        <path
                          d="M6 5v2"
                          stroke="currentColor"
                          strokeWidth="1.25"
                          strokeLinecap="round"
                        />
                      </svg>
                      {`Drift: ${percent(drift.estimated, loc, { digits: 1 })} look wrong, ${percent(drift.assumed, loc, { digits: 1 })} assumed`}
                    </span>
                  )}
                  {e && (
                    <p className="stage__sure">
                      <span>
                        <span className="fig">{proportion(e.accuracy, loc)}</span> right
                      </span>
                      <small>{`rules and classifier, on ${count(e.transactions, loc)} held out`}</small>
                    </p>
                  )}
                </div>
                <div className="hand">
                  <b>{count(f.unsure, loc)}</b>
                  <Arrow />
                  <small>{hasJudge ? "unsure" : "unsure, to a person"}</small>
                </div>
                <div className="stage">
                  <h3 className="stage__h">LLM judge</h3>
                  {hasJudge ? (
                    <>
                      <p className="stage__big">
                        <b>{count(f.judgeSettled, loc)}</b>
                        <span>settled</span>
                      </p>
                      <p className="stage__what">
                        {`${judgeWords(judgeCfg)} read the unsure replies${judgeCfg?.batch_size ? `, ${count(judgeCfg.batch_size, loc)} at a time` : ""}. Of ${count(f.judgeRead, loc)} read, ${count(q.judge_disagreed, loc)} disagreed with the classifier.`}
                      </p>
                      {j && (
                        <p className="stage__sure">
                          <span>
                            {j.accuracy_with_judge != null && (
                              <>
                                <span className="fig">
                                  {proportion(j.accuracy_with_judge, loc)}
                                </span>{" "}
                                right with the judge
                              </>
                            )}
                          </span>
                          <small>{`${proportion(j.automatic_with_judge, loc)} settled without a person, at ${money(m.judge_cost, g.money, { scale: NO_SCALE, compact: Number.isInteger(m.judge_cost) })}`}</small>
                        </p>
                      )}
                    </>
                  ) : (
                    <p className="stage__what">No judge in this config.</p>
                  )}
                </div>
                <div className="hand">
                  <b>{count(q.total, loc)}</b>
                  <Arrow />
                  <small>need a person</small>
                </div>
                <div className="stage stage--you">
                  <h3 className="stage__h">You</h3>
                  <p className="stage__big">
                    <b>{count(q.total, loc)}</b>
                    <span>waiting</span>
                  </p>
                  <p className="stage__what">
                    {`${count(q.judge_disagreed, loc)} the judge disputes, ${count(q.not_read, loc)} it hasn’t read yet.`}
                  </p>
                  <p className="stage__sure">
                    <span>
                      <span className="fig">{stake}</span> of net rides on them
                    </span>
                    <small>about {each} each</small>
                  </p>
                  <a className="btn" href="#inbox">
                    Start labelling
                  </a>
                </div>
              </div>
              <div>
                <div
                  className="who"
                  role="img"
                  aria-label={`Rules settled ${count(f.rule, loc)}, the classifier ${count(f.classifier, loc)}, the LLM judge ${count(f.judgeSettled, loc)}; ${count(q.total, loc)} wait for a person${f.human ? `, ${count(f.human, loc)} labelled by a person` : ""}`}
                >
                  <span className="w-rule" style={{ flexGrow: f.rule }} />
                  <span className="w-cls" style={{ flexGrow: f.classifier }} />
                  <span className="w-judge" style={{ flexGrow: f.judgeSettled }} />
                  <span className="w-wait" style={{ flexGrow: q.total }} />
                  {f.human > 0 && <span className="w-you" style={{ flexGrow: f.human }} />}
                </div>
                <p className="who__key">
                  <span>
                    <i className="w-rule" />
                    Rules {pct(f.rule)}
                  </span>
                  <span>
                    <i className="w-cls" />
                    Classifier {pct(f.classifier)}
                  </span>
                  <span>
                    <i className="w-judge" />
                    LLM judge {pct(f.judgeSettled)}
                  </span>
                  <span>
                    <i className="w-wait" />
                    Waiting for a person {pct(q.total)}
                  </span>
                  {f.human > 0 && (
                    <span>
                      <i className="w-you" />
                      Labelled by a person {count(f.human, loc)}
                    </span>
                  )}
                </p>
              </div>
            </>
          );
        }}
      </Region>
    </section>
  );
}

type Last = { id: string; tenant: string; outcome: string; delta: number };

function when(ts: string, locale: string, timeZone: string): string {
  const d = new Date(ts);
  const day = new Intl.DateTimeFormat(locale, { day: "numeric", month: "short", timeZone }).format(
    d,
  );
  const time = new Intl.DateTimeFormat(locale, {
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
    timeZone,
  }).format(d);
  return `${day}, ${time}`;
}

/** The classifier's leaning: its own for a judge item, else the provisional outcome. */
function leanOf(item: S["ReviewItem"]): string {
  return item.classifier_leaned ?? item.outcome;
}

function sayWord(outcome: string, g: ReturnType<typeof useGlobal>): string {
  if (outcome === "success") return "answered";
  if (outcome === "wrong") return "wrong";
  return inline(label(outcome, g.labels));
}

function Inbox({
  metrics,
  queue,
  month,
  kind,
  judgeCfg,
}: {
  metrics: MetricsQuery;
  queue: QueueQuery;
  month: string;
  kind: Kind;
  judgeCfg: JudgeCfg | null;
}) {
  const g = useGlobal();
  const loc = g.money.locale;
  const m = g.money;
  const client = useQueryClient();
  const [params, setParams] = useSearchParams();
  const [skipped, setSkipped] = useState<string[]>([]);
  const [last, setLast] = useState<Last | null>(null);
  const [flip, setFlip] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const q = queue.data;
  const human = metrics.data?.decided_by.human ?? 0;
  const items = q
    ? [
        ...q.items.filter((i) => !skipped.includes(i.transaction_id)),
        ...skipped
          .map((id) => q.items.find((i) => i.transaction_id === id))
          .filter((i): i is S["ReviewItem"] => i != null),
      ]
    : [];
  const askedItem = params.get("item");
  const cur = items.find((i) => i.transaction_id === askedItem) ?? items[0] ?? null;
  const next = items.filter((i) => i !== cur).slice(0, 4);

  const setParam = (key: string, value: string | null) =>
    setParams((prev) => {
      const p = new URLSearchParams(prev);
      if (value == null) p.delete(key);
      else p.set(key, value);
      if (key === "kind") p.delete("item");
      return p;
    });

  const pick = (id: string) => {
    setParam("item", id);
    setFlip((f) => !f);
  };

  const answer = async (item: S["ReviewItem"], outcome: string) => {
    setBusy(true);
    setError(null);
    try {
      await post(`/review/${encodeURIComponent(item.transaction_id)}`, {
        outcome,
        tenant: item.tenant,
      });
      const chosen =
        outcome === "success"
          ? item.value_if_answered
          : outcome === "wrong"
            ? item.value_if_wrong
            : null;
      setLast({
        id: item.transaction_id,
        tenant: item.tenant,
        outcome,
        delta: chosen != null ? chosen - item.value_now : 0,
      });
      setParam("item", null);
      setSkipped((s) => s.filter((x) => x !== item.transaction_id));
      setFlip((f) => !f);
      await client.invalidateQueries();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "the label was not saved");
    } finally {
      setBusy(false);
    }
  };

  const undo = async (l: Last) => {
    setBusy(true);
    setError(null);
    try {
      await del(`/review/${encodeURIComponent(l.id)}`, { tenant: l.tenant });
      setLast(null);
      setParam("item", l.id);
      setFlip((f) => !f);
      await client.invalidateQueries();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "the label was not undone");
    } finally {
      setBusy(false);
    }
  };

  const skip = (item: S["ReviewItem"]) => {
    if (items.length < 2) return;
    setSkipped((s) => [...s.filter((x) => x !== item.transaction_id), item.transaction_id]);
    setParam("item", null);
    setFlip((f) => !f);
  };

  const tabs: { value: Kind; label: string; n: number }[] = q
    ? [
        { value: "all", label: "All", n: q.total },
        { value: "disagreed", label: "The judge disagreed", n: q.judge_disagreed },
        { value: "not_read", label: "The judge hasn’t read", n: q.not_read },
      ]
    : [];
  const swing = (i: S["ReviewItem"]) =>
    i.value_if_answered != null && i.value_if_wrong != null
      ? Math.abs(i.value_if_answered - i.value_if_wrong)
      : null;
  const cash = (v: number) => money(v, m, { scale: NO_SCALE, compact: Number.isInteger(v) });
  const signed = (v: number) =>
    money(v, m, { scale: NO_SCALE, sign: true, compact: Number.isInteger(v) });
  const progress = human + (q?.total ?? 0);

  return (
    <section className="panel" id="inbox" aria-labelledby="in-h">
      <div className="panel__head">
        <div>
          <h2 id="in-h">{q ? `${count(q.total, loc)} need a person` : "Waiting for a person"}</h2>
          <p className="note">
            Least sure first. Each label settles one outcome and re-prices it at once.
          </p>
        </div>
        {q && (
          <p className="prog">
            <span>{`${count(human, loc)} of ${count(progress, loc)} labelled`}</span>
            <span className="prog__track">
              <span
                className="prog__fill"
                style={{ width: `${progress ? ((human / progress) * 100).toFixed(2) : 0}%` }}
              />
            </span>
          </p>
        )}
      </div>
      {q && (
        <div className="inbox__bar">
          <div className="seg" role="group" aria-label="Show">
            {tabs.map((t) => (
              <button
                key={t.value}
                type="button"
                aria-pressed={t.value === kind}
                onClick={() => setParam("kind", t.value === "all" ? null : t.value)}
              >
                {t.label} <span className="count">{count(t.n, loc)}</span>
              </button>
            ))}
          </div>
          <p className="note">
            {`${money(q.at_stake, m, { scale: scaleFor([q.at_stake], loc, 1000), digits: 1 })} of ${month}’s net rides on these labels, about ${money(q.total ? q.at_stake / q.total : 0, m, { scale: NO_SCALE, digits: 0 })} each.`}
          </p>
        </div>
      )}
      {last && (
        <div className="labelled" role="status">
          <span>
            {`${last.id} labelled ${sayWord(last.outcome, g)}. `}
            {Math.abs(last.delta) < 0.005
              ? "It already counted that way, so net return holds."
              : `${month}’s net return ${signed(last.delta)}.`}
          </span>
          <button className="btn" type="button" disabled={busy} onClick={() => void undo(last)}>
            Undo
          </button>
        </div>
      )}
      {error && (
        <p className="callout" role="alert">
          {error}
        </p>
      )}
      <Region
        query={queue}
        what="The review queue"
        skeleton={<SkeletonRows columns={2} rows={6} />}
        isEmpty={(r) => r.items.length === 0}
        empty={<EmptyState title="Nothing is waiting for a person in this period" />}
      >
        {() =>
          cur && (
            <>
              <Card
                key={`${cur.transaction_id}-${flip ? "b" : "a"}`}
                item={cur}
                flip={flip}
                busy={busy}
                judgeCfg={judgeCfg}
                month={month}
                automaticWrong={metrics.data?.classifier?.automatic_wrong ?? true}
                onAnswer={(o) => void answer(cur, o)}
                onSkip={() => skip(cur)}
                canSkip={items.length > 1}
              />
              {next.length > 0 && (
                <div>
                  <h3 className="next__h">Up next</h3>
                  <ul className="next">
                    {next.map((n) => {
                      const lean = leanOf(n);
                      const read = n.method === "judge";
                      const s = swing(n);
                      return (
                        <li key={n.transaction_id}>
                          <button
                            className="nrow"
                            type="button"
                            onClick={() => pick(n.transaction_id)}
                          >
                            <span className="nrow__id">{n.transaction_id}</span>
                            <span className="nrow__q">{n.request ?? n.reply ?? n.reason}</span>
                            <span className="nrow__ops">
                              <span className={`sw ${outcomeMark(lean)}`} />
                              {sayWord(lean, g)}
                              <span className={`sw ${read ? outcomeMark(n.outcome) : "m-ctx"}`} />
                              {read ? sayWord(n.outcome, g) : "not read"}
                            </span>
                            <span className="nrow__m">{s != null ? cash(s) : ""}</span>
                          </button>
                        </li>
                      );
                    })}
                  </ul>
                  <p className="key">
                    <span>
                      Each row: the classifier’s leaning, then the judge’s, then what the label
                      moves.
                    </span>
                  </p>
                </div>
              )}
            </>
          )
        }
      </Region>
    </section>
  );
}

function Card({
  item,
  flip,
  busy,
  judgeCfg,
  month,
  automaticWrong,
  onAnswer,
  onSkip,
  canSkip,
}: {
  item: S["ReviewItem"];
  flip: boolean;
  busy: boolean;
  judgeCfg: JudgeCfg | null;
  month: string;
  automaticWrong: boolean;
  onAnswer: (outcome: string) => void;
  onSkip: () => void;
  canSkip: boolean;
}) {
  const g = useGlobal();
  const loc = g.money.locale;
  const m = g.money;
  const status = useJudgeStatus().data;
  const lean = leanOf(item);
  const read = item.method === "judge";
  const guarded = item.p_wrong_text != null;
  const p = item.p_wrong_text ?? item.p_wrong;
  const pText =
    p == null
      ? ""
      : guarded
        ? lean === "wrong"
          ? `${two(p, loc)} wrong, from the words`
          : `${two(1 - p, loc)} answered, from the words`
        : `${two(p, loc)} wrong`;
  const binary =
    (lean === "success" || lean === "wrong") &&
    item.value_if_answered != null &&
    item.value_if_wrong != null;
  const [first, second] = reviewChoices(lean);
  const signed = (v: number) =>
    money(v, m, { scale: NO_SCALE, sign: true, compact: Number.isInteger(v) });
  const cash = (v: number) => money(v, m, { scale: NO_SCALE, compact: Number.isInteger(v) });
  const kindText = read
    ? "The judge and the classifier disagree"
    : item.method === "ml"
      ? "The judge hasn’t read it yet"
      : "Nothing else could decide it";
  // Y, N and S while focus is inside the card: a listener on the card itself, never global
  const ref = useRef<HTMLElement | null>(null);
  const keys = useRef({ busy, binary, canSkip, onAnswer, onSkip });
  useEffect(() => {
    keys.current = { busy, binary, canSkip, onAnswer, onSkip };
  });
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const onKey = (e: KeyboardEvent) => {
      const k = keys.current;
      if (k.busy || e.altKey || e.ctrlKey || e.metaKey) return;
      if ((e.target as HTMLElement).closest("input, textarea, select")) return;
      const key = e.key.toLowerCase();
      if (k.binary && key === "y") k.onAnswer("success");
      else if (k.binary && key === "n") k.onAnswer("wrong");
      else if (key === "s" && k.canSkip) k.onSkip();
      else return;
      e.preventDefault();
    };
    el.addEventListener("keydown", onKey);
    return () => el.removeEventListener("keydown", onKey);
  }, []);
  return (
    <article
      className={`card ${flip ? "card--b" : "card--a"}`}
      aria-label={item.transaction_id}
      ref={ref}
    >
      <div className="card__top">
        <span className="card__id">{item.transaction_id}</span>
        <span className="card__where">
          {`${when(item.ts, loc, g.timezone)}, ${label(item.transaction_type, g.labels)}, ${inline(label(item.channel, g.labels))}`}
        </span>
        <span className={`card__kind${read ? " is-split" : ""}`}>{kindText}</span>
      </div>
      <ol className="talk" aria-label="What was said">
        {[item.request, ...(item.context ?? [])]
          .filter((t): t is string => Boolean(t))
          .map((t, i) => (
            <li className="msg" key={`c${i}`}>
              <span className="msg__who">Customer</span>
              <span className="msg__t">{t}</span>
            </li>
          ))}
        {item.reply && (
          <li className="msg is-bot">
            <span className="msg__who">Bot</span>
            <span className="msg__t">{item.reply}</span>
          </li>
        )}
      </ol>
      <div className="ops">
        <div className="op">
          <p className="op__h">
            <span>The classifier</span>
            <span className="fig">{pText}</span>
          </p>
          {p == null ? (
            <p className="op__none">It did not read a reply here.</p>
          ) : (
            <>
              <p className="op__says">
                <span className={`sw ${outcomeMark(lean)}`} />
                {lean === "success"
                  ? "Leans answered"
                  : lean === "wrong"
                    ? "Leans wrong"
                    : `Leans ${sayWord(lean, g)}`}
              </p>
              <div className="meter" aria-hidden="true">
                <span className="meter__dot" style={{ left: `${(p * 100).toFixed(1)}%` }} />
              </div>
              <p className="meter__ends">
                <span>Surely answered</span>
                <span>Surely wrong</span>
              </p>
              {guarded ? (
                <p className="op__none">
                  What the customer did next pushed it over the line, and that alone can’t decide.
                </p>
              ) : !automaticWrong && lean === "wrong" ? (
                <p className="op__none">It never calls a reply wrong by itself.</p>
              ) : null}
            </>
          )}
        </div>
        <div className="op">
          <p className="op__h">
            <span>The LLM judge</span>
            <span>
              {read
                ? judgeWords(judgeCfg).toLowerCase()
                : status?.remaining != null
                  ? `${count(status.remaining, loc)} requests left today`
                  : ""}
            </span>
          </p>
          {read ? (
            <>
              <p className="op__says">
                <span className={`sw ${outcomeMark(item.outcome)}`} />
                {item.outcome === "success"
                  ? "Says it answered"
                  : item.outcome === "wrong"
                    ? "Says it’s wrong"
                    : `Says ${sayWord(item.outcome, g)}`}
              </p>
              {item.judge_reason && <blockquote className="op__q">{item.judge_reason}</blockquote>}
            </>
          ) : judgeCfg === null ? (
            <p className="op__none">No judge in this config.</p>
          ) : !item.reply ? (
            <p className="op__none">There is no reply for the judge to read.</p>
          ) : (
            <>
              <p className="op__none">
                Not read yet. Asking now uses one of today’s free requests.
              </p>
              <AskJudge id={item.transaction_id} tenant={item.tenant} />
            </>
          )}
        </div>
      </div>
      <div className="decide">
        <p className="decide__q">
          {binary
            ? "Did the bot answer what the customer asked?"
            : "What did this transaction end as?"}
        </p>
        {binary ? (
          <>
            <button
              className="vbtn vbtn--ok"
              type="button"
              disabled={busy}
              onClick={() => onAnswer("success")}
            >
              <span>
                <span className="sw m-ok" />
                Yes, it answered
              </span>
              <span className="fig">{signed(item.value_if_answered ?? 0)}</span>
            </button>
            <button
              className="vbtn vbtn--no"
              type="button"
              disabled={busy}
              onClick={() => onAnswer("wrong")}
            >
              <span>
                <span className={`sw ${outcomeMark("wrong")}`} />
                No, it’s wrong
              </span>
              <span className="fig">{signed(item.value_if_wrong ?? 0)}</span>
            </button>
          </>
        ) : (
          <>
            <button
              className="vbtn vbtn--ok"
              type="button"
              disabled={busy}
              onClick={() => onAnswer(first)}
            >
              <span>
                <span className={`sw ${outcomeMark(first)}`} />
                Confirm {inline(label(first, g.labels))}
              </span>
            </button>
            <button
              className="vbtn vbtn--no"
              type="button"
              disabled={busy}
              onClick={() => onAnswer(second)}
            >
              <span>
                <span className={`sw ${outcomeMark(second)}`} />
                Mark {inline(label(second, g.labels))}
              </span>
            </button>
          </>
        )}
        <button className="vbtn vbtn--skip" type="button" disabled={!canSkip} onClick={onSkip}>
          Skip
        </button>
        {binary && (
          <p className="decide__swing">
            <b>{cash(Math.abs((item.value_if_answered ?? 0) - (item.value_if_wrong ?? 0)))}</b> of{" "}
            {month}’s net return rides on your answer.
          </p>
        )}
      </div>
    </article>
  );
}

function Accuracy({ metrics }: { metrics: MetricsQuery }) {
  const g = useGlobal();
  const loc = g.money.locale;
  const [open, setOpen] = useState(false);
  const status = useJudgeStatus().data;
  const e = metrics.data?.evaluation;
  return (
    <>
      <section className="panel" aria-labelledby="acc-h">
        <div className="panel__head">
          <div>
            <h2 id="acc-h">How often the machine is right</h2>
            {e && (
              <p className="note">
                {`Rules and the classifier on ${count(e.transactions, loc)} held-out transactions, before the judge reads anything.`}
              </p>
            )}
          </div>
          <button
            className="btn"
            type="button"
            aria-expanded={open}
            aria-controls="full-eval"
            onClick={() => setOpen((o) => !o)}
          >
            {open ? "Hide the full evaluation" : "Show the full evaluation"}
          </button>
        </div>
        <Region query={metrics} what="Metrics" skeleton={<SkeletonRows columns={3} rows={5} />}>
          {(m) => {
            if (!m.evaluation) return <NoModel />;
            const ev = m.evaluation;
            const ribs = ribbons(ev);
            const miss = costliest(ev);
            const k = m.classifier;
            return (
              <>
                <div className="ribs">
                  {ribs.map((r) => {
                    const text = `${count(r.ok, loc)} of ${count(r.support, loc)} ${r.outcome === "wrong" ? "caught" : "right"}`;
                    return (
                      <div className="rib" key={r.outcome}>
                        <span className="rib__n">
                          <span className={`sw ${outcomeMark(r.outcome)}`} />
                          {label(r.outcome, g.labels)}
                        </span>
                        <span
                          className="rib__bar"
                          role="img"
                          aria-label={`${label(r.outcome, g.labels)}: ${text}`}
                        >
                          <span className="rib__ok" style={{ flex: `${r.ok} 1 0` }} />
                          {r.miss > 0 && (
                            <span className="rib__miss" style={{ flex: `${r.miss} 1 0` }} />
                          )}
                        </span>
                        <span className={`rib__t${r.lowest ? " is-hi" : ""}`}>{text}</span>
                      </div>
                    );
                  })}
                </div>
                {miss && (
                  <p className="note">
                    {miss.truth === "wrong" && miss.decided === "success"
                      ? `The classifier’s main miss: ${count(miss.n, loc)} wrong replies scored as answered.`
                      : `The main miss: ${mistakeTitle(miss, g.labels)}.`}
                    {k && k.automatic_wrong === false
                      ? " So it never calls a reply wrong by itself, and the judge reads the ones it is unsure about."
                      : ""}
                  </p>
                )}
                <div className="tiles">
                  <div className="tile">
                    <span className="fig">{proportion(ev.accuracy, loc)}</span>
                    <span>{`of outcomes right on ${count(ev.transactions, loc)} held-out transactions`}</span>
                  </div>
                  {k?.automatic.value != null && (
                    <div className="tile">
                      <span className="fig">{proportion(k.automatic.value, loc)}</span>
                      <span>settled without the judge or a person</span>
                    </div>
                  )}
                  {k?.misattributed_per_1000.value != null && (
                    <div className="tile">
                      <span className="fig">
                        {money(
                          k.misattributed_per_1000.value,
                          { currency: k.currency, locale: loc },
                          { scale: NO_SCALE, digits: 0 },
                        )}
                      </span>
                      <span>misattributed per 1,000 automatic outcomes</span>
                    </div>
                  )}
                  {status?.remaining != null && (
                    <div className="tile">
                      <span className="fig">
                        {status.limit != null
                          ? `${count(status.remaining, loc)} of ${count(status.limit, loc)}`
                          : count(status.remaining, loc)}
                      </span>
                      <span>judge requests left today, on the free models</span>
                    </div>
                  )}
                </div>
              </>
            );
          }}
        </Region>
      </section>
      {open && (
        <div id="full-eval" className="stack">
          <Classifier query={metrics} />
          <div className="grid">
            <PerClass query={metrics} />
            <Confusion query={metrics} />
          </div>
          <JudgeBudget />
        </div>
      )}
    </>
  );
}

function NoModel() {
  const g = useGlobal();
  return (
    <EmptyState title={`No classifier evaluated for ${g.config.label} yet`}>
      Train one with scripts/train.py and evaluate it with scripts/evaluate.py; until then its rules
      decide on their own.
    </EmptyState>
  );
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
