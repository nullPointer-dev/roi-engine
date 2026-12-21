/**
 * Config (design/Coral-Config-v2.dc.html): one picture of an industry's config. How a
 * transaction ends, what each ending is worth and what serving it costs, then the
 * period's sum (worth less cost is net). Clicking a price opens a dark draft bar that
 * re-prices the period at once (count x change) and can check it against a full
 * re-score, publish it, or discard it. Under it, the versions as a timeline, each with
 * its own summary, its price changes and, on request, its YAML diff.
 */
import { useQueryClient } from "@tanstack/react-query";
import { useMemo, useRef, useState, type CSSProperties } from "react";
import { useSearchParams } from "react-router";

import { ApiError, post, type S } from "../api/client";
import { useDiff, useSummary, useValueRules, useVersion, useVersions } from "../api/queries";
import { Seg } from "../components/controls";
import { NewIndustry } from "../components/NewIndustry";
import { PageHead } from "../components/PageHead";
import { Region, SkeletonBlock, SkeletonRows } from "../components/states";
import { changeWords, driverRows, libWords, listWords } from "../lib/anatomy";
import { editValues, fastPathMany, parseDiff } from "../lib/config";
import { dayLabel, monthName } from "../lib/dates";
import { count, money, NO_SCALE, percent, scaleFor, type Money } from "../lib/format";
import { useGlobal } from "../lib/global";
import { inline, label, outcomeMark } from "../lib/labels";
import { priceBoard, sliderRange, type Chip, type Draft } from "../lib/prices";
import { countWords, describeRule, type Rule } from "../lib/rules";

type Resolved = {
  classification?: {
    rules?: Rule[];
    fallback?: { outcome: string; status?: string | null } | null;
    ml?: { judge?: unknown } | null;
  };
};

const price = (v: number, m: Money) =>
  money(v, m, { scale: NO_SCALE, sign: true, compact: Number.isInteger(v) });

function shortMonth(period: string | null, locale: string): string {
  if (!period) return "the period";
  return new Intl.DateTimeFormat(locale, { month: "short", timeZone: "UTC" }).format(
    new Date(`${period}-01T00:00:00Z`),
  );
}

function shortDay(day: string, locale: string): string {
  return new Intl.DateTimeFormat(locale, {
    day: "numeric",
    month: "short",
    timeZone: "UTC",
  }).format(new Date(`${day}T00:00:00Z`));
}

type Done = { text: string; back: number | null };

export function ConfigPage() {
  // a new industry starts with nothing drafted
  const g = useGlobal();
  return <ConfigBody key={g.industry} />;
}

function ConfigBody() {
  const g = useGlobal();
  const m = g.money;
  const client = useQueryClient();
  const [params, setParams] = useSearchParams();
  const versions = useVersions(g.industry);
  const list = useMemo(
    () => [...(versions.data ?? [])].sort((a, b) => a.version - b.version),
    [versions.data],
  );
  const live = list.find((v) => v.live)?.version ?? g.config.live_version ?? null;
  const liveDetail = useVersion(g.industry, live);
  const rules = useValueRules(g.industry, g.scope());
  const summary = useSummary(g.scope());
  const month = g.period ? monthName(g.period, m.locale) : "the period";

  // the draft: rule id -> new constant; the price whose bar is open
  const [draft, setDraft] = useState<Draft>({});
  const [sel, setSel] = useState<string | null>(null);
  const [checked, setChecked] = useState<{ net: number } | null>(null);
  const [done, setDone] = useState<Done | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [draftPicked, setDraftPicked] = useState(false);
  const [yamlOpen, setYamlOpen] = useState(params.has("diff"));
  const [yamlStart, setYamlStart] = useState<"diff" | "file">("diff");
  const versionsRef = useRef<HTMLElement | null>(null);

  const next = g.config.latest_version + 1;
  const board = useMemo(
    () =>
      priceBoard(rules.data ?? [], g.config.transaction_types, g.config.outcomes, g.labels, draft),
    [rules.data, g.config.transaction_types, g.config.outcomes, g.labels, draft],
  );
  const changed = board.chips.filter((c) => c.changed && c.value != null && c.live != null);
  const t = summary.data?.total;
  const after = t
    ? fastPathMany(
        t,
        changed.map((c) => ({ count: c.rule.count, value: c.live ?? 0, to: c.value ?? 0 })),
      )
    : null;
  const changeText = changed.map(
    (c) => `${c.short} ${price(c.live ?? 0, m)} → ${price(c.value ?? 0, m)}`,
  );

  const asked = Number(params.get("diff"));
  const selected =
    draftPicked && changed.length ? null : list.some((v) => v.version === asked) ? asked : live;
  const select = (n: number) => {
    setDraftPicked(false);
    setParams((prev) => {
      const p = new URLSearchParams(prev);
      p.set("diff", String(n));
      return p;
    });
  };

  const pick = (id: string) => {
    setSel(id);
    setDone(null);
    setMessage(null);
  };
  const setValue = (c: Chip, v: number) => {
    setDraft((d) => {
      const out = { ...d };
      if (v === c.live) delete out[c.id];
      else out[c.id] = v;
      return out;
    });
    setChecked(null);
    setMessage(null);
  };
  const discard = () => {
    setDraft({});
    setSel(null);
    setChecked(null);
    setMessage(null);
    setDraftPicked(false);
  };

  const draftYaml = () =>
    liveDetail.data
      ? editValues(
          liveDetail.data.yaml,
          Object.fromEntries(changed.map((c) => [c.id, c.value ?? 0])),
          next,
        )
      : null;

  const check = async () => {
    const yaml = draftYaml();
    if (!yaml) {
      setMessage("One of these prices is not written on one line, so change it in the YAML.");
      return;
    }
    setBusy(true);
    setMessage(null);
    try {
      const impact = await post<S["ImpactOut"]>(
        `/configs/${encodeURIComponent(g.industry)}/preview`,
        { yaml, ...(g.range ?? {}) },
      );
      setChecked({ net: impact.draft.net });
    } catch (e) {
      setMessage(e instanceof ApiError ? [e.message, ...e.problems].join(" ") : "the check failed");
    } finally {
      setBusy(false);
    }
  };

  const publish = async () => {
    const yaml = draftYaml();
    if (!yaml) {
      setMessage("One of these prices is not written on one line, so change it in the YAML.");
      return;
    }
    setBusy(true);
    setMessage(null);
    const note = changeText.join(", ");
    try {
      const saved = await post<S["VersionInfo"]>("/configs", {
        name: g.industry,
        yaml,
        change_note: note,
      });
      const out = await post<S["VersionInfo"]>(
        `/configs/${encodeURIComponent(g.industry)}/publish`,
        { version: saved.version, change_note: note, rescore: true },
      );
      // the page's figures are refetched first, so the callout never sits over stale ones
      await client.invalidateQueries();
      setDone({
        text: `Published as v${out.version}: ${note}. ${count(out.rescored ?? 0, m.locale)} transactions re-scored.`,
        back: live,
      });
      setDraft({});
      setSel(null);
      setChecked(null);
      setDraftPicked(false);
    } catch (e) {
      setMessage(e instanceof ApiError ? e.message : "the publish failed");
    } finally {
      setBusy(false);
    }
  };

  const rollback = async (to: number) => {
    setBusy(true);
    setMessage(null);
    try {
      const out = await post<S["VersionInfo"]>(
        `/configs/${encodeURIComponent(g.industry)}/rollback`,
        { rescore: true, change_note: `Rolled back to v${to}` },
        { to },
      );
      await client.invalidateQueries();
      setDone({
        text: `v${to} is live again, as v${out.version}. ${count(out.rescored ?? 0, m.locale)} transactions re-scored; nothing in the history was changed.`,
        back: null,
      });
    } catch (e) {
      setMessage(e instanceof ApiError ? e.message : "the rollback failed");
    } finally {
      setBusy(false);
    }
  };

  const viewYaml = () => {
    if (live != null) select(live);
    setYamlStart("file");
    setYamlOpen(true);
    const el = versionsRef.current;
    if (el && typeof el.scrollIntoView === "function") el.scrollIntoView({ block: "start" });
  };

  const chosen = sel ? board.chips.find((c) => c.id === sel) : undefined;

  return (
    <main className="page">
      <PageHead
        title="Config"
        sub={`Each industry runs on one versioned YAML file: how a transaction ends, what each ending is worth, and what serving it costs. Change a price, watch ${month} move, then publish. No code.`}
        tools={
          <button className="btn" type="button" onClick={viewYaml} disabled={live == null}>
            View the YAML
          </button>
        }
      />
      <IndustryRail />
      <section className="panel" aria-labelledby="anat-h">
        <Region query={liveDetail} what="The live config" skeleton={<SkeletonBlock lines={10} />}>
          {(d) => (
            <>
              <div className="panel__head">
                <div>
                  <h2 id="anat-h">{g.config.label}</h2>
                  <p className="anat__meta">
                    <span className="live">v{d.version} live</span>
                    {d.effective_from && (
                      <span>applies from {dayLabel(d.effective_from, m.locale)}</span>
                    )}
                    <span>prices in {m.currency}</span>
                    {d.hash && <span className="fig">sha {d.hash.slice(0, 7)}</span>}
                    {d.lineage.length > 1 && (
                      <span>built on {listWords(d.lineage.slice(0, -1).map(libWords))}</span>
                    )}
                  </p>
                </div>
              </div>
              <div className="anat__cols">
                <Endings resolved={(d.resolved ?? {}) as Resolved} />
                <svg
                  className="anat__arrow"
                  width="24"
                  height="24"
                  viewBox="0 0 24 24"
                  fill="none"
                  aria-hidden="true"
                >
                  <path
                    d="M5 12h14m0 0l-5-5m5 5l-5 5"
                    stroke="currentColor"
                    strokeWidth="2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
                <div className="anat__col">
                  <h3 className="anat__h">
                    <span className="anat__n">2</span>What each ending is worth{" "}
                    <small>values and penalties</small>
                  </h3>
                  <p className="anat__sub">
                    Click any price to try a change. Bars show what it added up to in {month}.
                  </p>
                  <Region
                    query={rules}
                    what="Values and penalties"
                    skeleton={<SkeletonBlock lines={8} />}
                  >
                    {() => <Prices board={board} sel={sel} onPick={pick} />}
                  </Region>
                </div>
                <svg
                  className="anat__arrow anat__arrow--minus"
                  width="24"
                  height="24"
                  viewBox="0 0 24 24"
                  fill="none"
                  aria-hidden="true"
                >
                  <path
                    d="M6 12h12"
                    stroke="currentColor"
                    strokeWidth="2.25"
                    strokeLinecap="round"
                  />
                </svg>
                <Drivers detail={d} />
              </div>
            </>
          )}
        </Region>

        {t && (
          <div className="eq" aria-label={`${month} with v${live ?? ""}`}>
            <Sum t={t} m={m} month={month} />
          </div>
        )}

        {done && !chosen && (
          <div className="done" role="status">
            <span>{done.text}</span>
            {done.back != null ? (
              <button
                className="btn"
                type="button"
                disabled={busy}
                onClick={() => void rollback(done.back as number)}
              >
                Roll back to v{done.back}
              </button>
            ) : (
              <button className="btn" type="button" onClick={() => setDone(null)}>
                Close
              </button>
            )}
          </div>
        )}

        {chosen && t && after && (
          <div className="whatif" role="region" aria-label={chosen.name}>
            <div>
              <p className="whatif__k">Draft v{next}, not saved</p>
              <p className="whatif__name">{chosen.name}</p>
              <p className="whatif__val">
                <b>{chosen.value != null ? price(chosen.value, m) : chosen.formula}</b>
                {chosen.changed && chosen.live != null && <s>live {price(chosen.live, m)}</s>}
              </p>
              <Slider chip={chosen} m={m} onChange={setValue} onEscape={() => setSel(null)} />
            </div>
            <div className="impact">
              <p className="whatif__k">
                {month}, all {count(t.count, m.locale)} transactions
              </p>
              <Impact t={t} after={after} m={m} />
              <p className="impact__note">
                {changed.length === 0
                  ? `Move the slider to see what it does to ${month}.`
                  : `Net return ${money(after.delta, m, { sign: true, scale: scaleFor([after.delta], m.locale, 1000) })}, ROI ${percent(t.roi, m.locale)} → ${percent(after.roi, m.locale)}. ${count(after.repriced, m.locale)} transactions re-priced; what was spent does not change.`}
                {checked && Math.abs(checked.net - after.net) >= 0.5
                  ? ` A full re-score gives net return ${money(checked.net, m)}.`
                  : ""}
              </p>
              {message && (
                <p className="impact__note" role="alert">
                  {message}
                </p>
              )}
            </div>
            <div className="whatif__act">
              {changed.length ? (
                <>
                  <button
                    className="btn"
                    type="button"
                    disabled={busy}
                    onClick={() => void publish()}
                  >
                    Publish as v{next}
                  </button>
                  <button
                    className="btn btn--ghost"
                    type="button"
                    disabled={busy}
                    onClick={() => void check()}
                  >
                    {checked && Math.abs(checked.net - after.net) < 0.5
                      ? "Checked: it matches"
                      : "Check every transaction"}
                  </button>
                  <button className="btn btn--ghost" type="button" onClick={discard}>
                    Discard
                  </button>
                </>
              ) : (
                <button className="btn btn--ghost" type="button" onClick={() => setSel(null)}>
                  Close
                </button>
              )}
            </div>
          </div>
        )}
        {message && !chosen && (
          <p className="callout" role="alert">
            {message}
          </p>
        )}
      </section>

      <section className="panel" aria-labelledby="ver-h" ref={versionsRef}>
        <Region query={versions} what="Versions" skeleton={<SkeletonBlock lines={4} />}>
          {() => (
            <Versions
              list={list}
              live={live}
              selected={selected}
              onSelect={select}
              draftChanges={changeText}
              draftVersion={next}
              draftPicked={draftPicked && changed.length > 0}
              onPickDraft={() => setDraftPicked(true)}
              yamlOpen={yamlOpen}
              yamlStart={yamlStart}
              onToggleYaml={() => {
                setYamlStart("diff");
                setYamlOpen((o) => !o);
              }}
              onRollback={(n) => void rollback(n)}
              busy={busy}
            />
          )}
        </Region>
      </section>
    </main>
  );
}

function IndustryRail() {
  const g = useGlobal();
  const [, setParams] = useSearchParams();
  const n = g.industries.length;
  const go = (industry: string) =>
    setParams((prev) => {
      // as the top-bar select does: a new industry drops the page's own filters,
      // keeping the period and Live mode
      const p = new URLSearchParams();
      p.set("industry", industry);
      const period = prev.get("period");
      if (period) p.set("period", period);
      if (prev.get("live") === "1") p.set("live", "1");
      return p;
    });
  return (
    <div className="inds">
      <p className="inds__label">
        One engine, {n < 10 ? countWords(n).toLowerCase() : n} {n === 1 ? "industry" : "industries"}
        . Each one is its own file.
      </p>
      <div className="inds__row" role="group" aria-label="Industries">
        {g.industries.map((c) => (
          <button
            key={c.industry}
            className="ind"
            type="button"
            aria-pressed={c.industry === g.industry}
            onClick={() => go(c.industry)}
          >
            {c.label}
            {c.live_version != null && (
              <>
                {" "}
                <span className="fig">v{c.live_version}</span>
              </>
            )}
          </button>
        ))}
        <NewIndustry
          trigger={
            <button className="ind ind--add" type="button">
              <svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden="true">
                <path
                  d="M6 1.5v9M1.5 6h9"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                />
              </svg>
              New industry from YAML
            </button>
          }
        />
      </div>
    </div>
  );
}

function Endings({ resolved }: { resolved: Resolved }) {
  const g = useGlobal();
  const rules = resolved.classification?.rules ?? [];
  const fallback = resolved.classification?.fallback;
  const canonical = Object.fromEntries(
    g.config.outcomes.filter((o) => o.custom).map((o) => [o.label, o.outcome]),
  );
  const judge = Boolean(resolved.classification?.ml?.judge);
  return (
    <div className="anat__col">
      <h3 className="anat__h">
        <span className="anat__n">1</span>How it ends <small>outcome categories</small>
      </h3>
      <p className="anat__sub">
        {countWords(rules.length)} {rules.length === 1 ? "rule" : "rules"}, checked in order. The
        first that matches sets the outcome.
      </p>
      <ol className="rules" aria-label="Classification rules, in order">
        {rules.map((r, i) => {
          const w = describeRule(r, g.labels, canonical, judge);
          return (
            <li className="rule" key={r.id ?? i}>
              <span className="rule__k">{i + 1}</span>
              <span className="rule__b">
                <span className="rule__w">{w.when}</span>
                <span className="rule__o">
                  <span className={`sw ${outcomeMark(w.outcome)}`} />
                  {label(w.outcome, g.labels)}
                  {w.custom && <small>{w.custom}</small>}
                  {w.detail && <small>{w.detail}</small>}
                </span>
              </span>
            </li>
          );
        })}
      </ol>
      {fallback && (
        <p className="anat__foot">
          Nothing matched: {inline(label(fallback.outcome, g.labels))}
          {fallback.status === "needs_review" ? ", sent to Review." : "."}
        </p>
      )}
    </div>
  );
}

function PriceChip({
  c,
  sel,
  onPick,
  withLabel = false,
}: {
  c: Chip;
  sel: string | null;
  onPick: (id: string) => void;
  withLabel?: boolean;
}) {
  const g = useGlobal();
  const m = g.money;
  const mon = shortMonth(g.period, m.locale);
  const shown = c.value != null ? price(c.value, m) : (c.formula ?? "");
  const cls = [
    "price",
    c.value != null && c.value < 0 ? "is-pen" : "",
    c.changed ? "is-draft" : "",
    c.formula ? "is-formula" : "",
  ]
    .filter(Boolean)
    .join(" ");
  return (
    <button
      className={cls}
      type="button"
      aria-pressed={sel === c.id}
      aria-label={`${c.name}, ${shown}, ${count(c.rule.count, m.locale)} transactions in ${g.period ? monthName(g.period, m.locale) : "the period"}`}
      onClick={() => onPick(c.id)}
    >
      {withLabel && <span className="price__n">{c.short}</span>}
      <span className="price__v">{shown}</span>
      {c.changed && c.live != null && <span className="price__was">{price(c.live, m)}</span>}
      <span className="price__n">
        {count(c.rule.count, m.locale)} in {mon}
      </span>
      <span
        className="price__bar"
        style={{ width: `calc((100% - 24px) * ${c.frac.toFixed(4)})` }}
      />
    </button>
  );
}

function Prices({
  board,
  sel,
  onPick,
}: {
  board: ReturnType<typeof priceBoard>;
  sel: string | null;
  onPick: (id: string) => void;
}) {
  return (
    <>
      {board.rows.length > 0 && (
        <div
          className="prices"
          role="group"
          aria-label="Values for a success, by transaction type"
          style={{
            gridTemplateColumns: `minmax(0, 1.05fr) repeat(${board.columns.length}, minmax(0, 1fr))`,
          }}
        >
          <span className="prices__h">By type</span>
          {board.columns.map((c) => (
            <span className="prices__h" key={c.outcome}>
              {c.label}
            </span>
          ))}
          {board.rows.map((r) => (
            <PriceRow key={r.type} row={r} sel={sel} onPick={onPick} />
          ))}
        </div>
      )}
      {board.others.length > 0 && (
        <>
          <p className="pens__h">
            {board.rows.length ? "Failures, any type" : "Values and penalties"}
          </p>
          <div className="pens" role="group" aria-label="Penalties for a failure, any type">
            {board.others.map((c) => (
              <PriceChip key={c.id} c={c} sel={sel} onPick={onPick} withLabel />
            ))}
          </div>
        </>
      )}
    </>
  );
}

function PriceRow({
  row,
  sel,
  onPick,
}: {
  row: ReturnType<typeof priceBoard>["rows"][number];
  sel: string | null;
  onPick: (id: string) => void;
}) {
  return (
    <>
      <span className="prices__t">{row.label}</span>
      {row.cells.map((c, i) =>
        c ? (
          <PriceChip key={c.id} c={c} sel={sel} onPick={onPick} />
        ) : (
          <span className="price price--none" key={`none-${i}`}>
            no price
          </span>
        ),
      )}
    </>
  );
}

function Drivers({ detail }: { detail: S["VersionDetail"] }) {
  const g = useGlobal();
  const rows = driverRows(
    (detail.resolved ?? {}) as Parameters<typeof driverRows>[0],
    g.money,
    detail.inherited_drivers,
    g.labels,
  );
  return (
    <div className="anat__col">
      <h3 className="anat__h">
        <span className="anat__n">3</span>What serving it costs <small>cost drivers</small>
      </h3>
      <p className="anat__sub">
        Each driver prices one thing a transaction used: infrastructure or people’s time.
      </p>
      <ul className="drivers">
        {rows.map((d) => (
          <li className="driver" key={d.name}>
            <span className={`driver__dot drv-${d.kind}`} />
            <span className="driver__b">
              <span className="driver__n">
                {d.label}
                {d.rate && <span className="driver__r">{d.rate}</span>}
              </span>
              <span className="driver__d">
                {d.detail}
                {d.inherited && <span className="inh">inherited</span>}
              </span>
            </span>
          </li>
        ))}
      </ul>
      <p className="key">
        <span>
          <i className="drv-m" />
          Measured
        </span>
        <span>
          <i className="drv-a" />
          Split from a monthly bill
        </span>
        <span>
          <i className="drv-f" />
          Free
        </span>
      </p>
    </div>
  );
}

function Sum({ t, m, month }: { t: S["TotalsOut"]; m: Money; month: string }) {
  const scale = scaleFor([t.value, t.cost, t.net, t.gains, t.penalties], m.locale, 1000);
  const f = (v: number) => money(v, m, { scale });
  return (
    <>
      <div className="eq__t">
        <span>What it was worth</span>
        <span className="fig">{f(t.value)}</span>
        <span>
          {f(t.gains)} earned, {f(Math.abs(t.penalties))} in penalties
        </span>
      </div>
      <span className="eq__op" aria-hidden="true">
        −
      </span>
      <div className="eq__t">
        <span>What it cost to serve</span>
        <span className="fig">{f(t.cost)}</span>
        <span>
          infra {f(t.infra)}, labour {f(t.labour)}
        </span>
      </div>
      <span className="eq__op" aria-hidden="true">
        =
      </span>
      <div className="eq__t">
        <span>Net return, {month}</span>
        <span className="fig">{f(t.net)}</span>
        <span>ROI {percent(t.roi, m.locale)}</span>
      </div>
    </>
  );
}

function Slider({
  chip,
  m,
  onChange,
  onEscape,
}: {
  chip: Chip;
  m: Money;
  onChange: (c: Chip, v: number) => void;
  onEscape: () => void;
}) {
  if (chip.live == null) {
    return (
      <p className="impact__note">
        This price is a formula, {chip.formula}. Change it in the YAML.
      </p>
    );
  }
  const range = sliderRange(chip.live);
  if (!range) return <p className="impact__note">This price is zero. Change it in the YAML.</p>;
  return (
    <>
      <label className="whatif__range">
        <span className="visually-hidden">{chip.name}</span>
        <input
          type="range"
          min={range.min}
          max={range.max}
          step={range.step}
          value={chip.value ?? chip.live}
          aria-valuetext={price(chip.value ?? chip.live, m)}
          onChange={(e) => onChange(chip, Number(e.target.value))}
          onKeyDown={(e) => {
            if (e.key === "Escape") onEscape();
          }}
        />
      </label>
      <p className="whatif__ends" aria-hidden="true">
        <span>{price(range.min, m)}</span>
        <span>{price(range.max, m)}</span>
      </p>
    </>
  );
}

function Impact({ t, after, m }: { t: S["TotalsOut"]; after: { net: number }; m: Money }) {
  const top = Math.max(Math.abs(t.net), Math.abs(after.net), 1);
  const scale = scaleFor([t.net, after.net], m.locale, 1000);
  const w = (v: number) => `${((Math.max(0, v) / top) * 100).toFixed(2)}%`;
  return (
    <>
      <div className="impact__row">
        <span>Live</span>
        <span className="impact__bar" style={{ width: w(t.net) }} />
        <span className="impact__fig">{money(t.net, m, { scale })}</span>
      </div>
      <div className="impact__row">
        <span>With this</span>
        <span className="impact__bar is-draft" style={{ width: w(after.net) }} />
        <span className="impact__fig">{money(after.net, m, { scale })}</span>
      </div>
    </>
  );
}

function Versions({
  list,
  live,
  selected,
  onSelect,
  draftChanges,
  draftVersion,
  draftPicked,
  onPickDraft,
  yamlOpen,
  yamlStart,
  onToggleYaml,
  onRollback,
  busy,
}: {
  list: S["VersionInfo"][];
  live: number | null;
  selected: number | null;
  onSelect: (n: number) => void;
  draftChanges: string[];
  draftVersion: number;
  draftPicked: boolean;
  onPickDraft: () => void;
  yamlOpen: boolean;
  yamlStart: "diff" | "file";
  onToggleYaml: () => void;
  onRollback: (n: number) => void;
  busy: boolean;
}) {
  const g = useGlobal();
  const m = g.money;
  const symbol =
    new Intl.NumberFormat(m.locale, { style: "currency", currency: m.currency })
      .formatToParts(0)
      .find((p) => p.type === "currency")?.value ?? "";
  const priced = list.filter((v) => v.price_changes.length > 0).length;
  const hasDraft = draftChanges.length > 0;
  const n = list.length + (hasDraft ? 1 : 0);
  const cur = draftPicked ? null : list.find((v) => v.version === selected);
  const prev = cur ? list.filter((v) => v.version < cur.version).at(-1) : undefined;
  return (
    <>
      <div className="panel__head">
        <div>
          <h2 id="ver-h">Versions</h2>
          <p className="note">
            Prices changed in {priced} of {list.length} versions; the rest changed other parts of
            the file. Each version applies from its date.
          </p>
        </div>
        <p className="tl__key">
          <span>
            <span className="tl__dot tl__dot--price" />
            Prices changed
          </span>
          <span>
            <span className="tl__dot" />
            Prices unchanged
          </span>
        </p>
      </div>
      <div
        className="tl"
        role="group"
        aria-label="Versions, oldest first"
        style={
          {
            "--n": n,
            gridTemplateColumns: `repeat(${n}, minmax(0, 1fr))`,
          } as CSSProperties
        }
      >
        {list.map((v, i) => {
          const price = v.price_changes.length > 0;
          const before = list[i - 1];
          const day =
            v.effective_from && v.effective_from !== before?.effective_from
              ? shortDay(v.effective_from, m.locale)
              : "\u00a0";
          return (
            <button
              key={v.version}
              className={[
                "tlv",
                price ? "is-price" : "",
                v.live ? "is-live" : "",
                v.status === "draft" ? "is-draft" : "",
              ]
                .filter(Boolean)
                .join(" ")}
              type="button"
              aria-pressed={!draftPicked && v.version === selected}
              aria-label={`v${v.version}${v.live ? ", live" : ""}${v.status === "draft" ? ", draft" : ""}, ${price ? "prices changed" : "prices unchanged"}`}
              onClick={() => onSelect(v.version)}
            >
              <span className="tlv__dot" aria-hidden="true">
                {price && v.status !== "draft" ? symbol : ""}
              </span>
              <span className="tlv__v">v{v.version}</span>
              <span className="tlv__d">{v.status === "draft" ? "draft" : day}</span>
            </button>
          );
        })}
        {hasDraft && (
          <button
            className="tlv is-price is-draft"
            type="button"
            aria-pressed={draftPicked}
            aria-label={`v${draftVersion}, draft, prices changed`}
            onClick={onPickDraft}
          >
            <span className="tlv__dot" aria-hidden="true" />
            <span className="tlv__v">v{draftVersion}</span>
            <span className="tlv__d">draft</span>
          </button>
        )}
      </div>
      {draftPicked ? (
        <div className="ver">
          <div>
            <h3 className="ver__h">Draft v{draftVersion}, not published</h3>
            <p className="ver__t">Not saved yet: publish it from the draft bar above.</p>
            <ul className="chg">
              {draftChanges.map((c) => (
                <li key={c}>{c}</li>
              ))}
            </ul>
          </div>
        </div>
      ) : (
        cur && (
          <>
            <div className="ver">
              <div>
                <h3 className="ver__h">
                  v{cur.version}
                  {cur.live ? ", live" : cur.status === "draft" ? ", a saved draft" : ""}
                  {cur.effective_from
                    ? `, applies from ${shortDay(cur.effective_from, m.locale)}`
                    : ""}
                </h3>
                <p className="ver__t">
                  {cur.rolled_back_from
                    ? `A rollback: v${cur.rolled_back_from} published again.`
                    : (cur.summary ?? cur.change_note ?? "")}
                  {cur.price_changes.length ? "" : " Prices unchanged."}
                </p>
                {prev && cur.price_changes.length > 0 && (
                  <ul className="chg">
                    {cur.price_changes.map((c) => (
                      <li key={`${c.kind}-${c.what}`}>{changeWords(c, m, g.labels)}</li>
                    ))}
                  </ul>
                )}
              </div>
              <div className="tools">
                <button
                  className="btn"
                  type="button"
                  aria-expanded={yamlOpen}
                  onClick={onToggleYaml}
                >
                  {prev ? "Show the YAML diff" : "Show the YAML"}
                </button>
                {cur.version !== live && cur.status === "published" && (
                  <button
                    className="btn"
                    type="button"
                    disabled={busy}
                    onClick={() => onRollback(cur.version)}
                  >
                    Roll back to v{cur.version}
                  </button>
                )}
              </div>
            </div>
            {yamlOpen && (
              <DiffView
                key={`${cur.version}-${yamlStart}`}
                a={prev?.version ?? null}
                b={cur.version}
                start={yamlStart}
              />
            )}
          </>
        )
      )}
    </>
  );
}

function DiffView({ a, b, start }: { a: number | null; b: number | null; start: "diff" | "file" }) {
  const g = useGlobal();
  const [view, setView] = useState<"diff" | "file">(start);
  const diff = useDiff(g.industry, a, b);
  const newer = useVersion(g.industry, b);
  const lines = diff.data ? parseDiff(diff.data.text) : [];
  const changed = lines.filter((l) => l.kind === "add").length;
  return (
    <div className="stack" id="diff">
      <div className="panel__head">
        <p className="note">
          {a != null && diff.data
            ? `configs/${g.industry}/v${b}.yaml against v${a}, ${count(changed, g.money.locale)} ${changed === 1 ? "line" : "lines"} changed`
            : `configs/${g.industry}/v${b}.yaml`}
        </p>
        {a != null && (
          <Seg
            label="View"
            options={[
              { value: "diff", label: "Diff" },
              { value: "file", label: "Full file" },
            ]}
            value={view}
            onChange={setView}
          />
        )}
      </div>
      {view === "diff" && a != null ? (
        <Region query={diff} what="The diff" skeleton={<SkeletonRows columns={1} rows={8} />}>
          {() => (
            <div className="code" role="region" aria-label={`Changes from v${a} to v${b}`}>
              {lines.map((l, i) => (
                <div
                  key={i}
                  className={`ln${l.kind === "add" ? " ln--add" : l.kind === "del" ? " ln--del" : l.kind === "skip" ? " ln--skip" : ""}`}
                >
                  <b>{l.n ?? ""}</b>
                  <i>{l.kind === "add" ? "+" : l.kind === "del" ? "−" : ""}</i>
                  <span>{l.text}</span>
                </div>
              ))}
            </div>
          )}
        </Region>
      ) : (
        <Region query={newer} what="The file" skeleton={<SkeletonRows columns={1} rows={8} />}>
          {(d) => (
            <div className="code" role="region" aria-label={`v${d.version} in full`}>
              {d.yaml.split("\n").map((line, i) => (
                <div key={i} className="ln">
                  <b>{i + 1}</b>
                  <i />
                  <span>{line}</span>
                </div>
              ))}
            </div>
          )}
        </Region>
      )}
    </div>
  );
}
