/**
 * Config (design/Coral-Config.dc.html): what the live version defines, its history with
 * rollback, the YAML diff, a value or penalty slider with its impact, and a new
 * industry from YAML. Every change is a new version; nothing is edited in place.
 */
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useSearchParams } from "react-router";

import { ApiError, post, type S } from "../api/client";
import { useDiff, useSummary, useValueRules, useVersion, useVersions } from "../api/queries";
import { Seg, SelectField } from "../components/controls";
import { Settled, Tag } from "../components/marks";
import { NewIndustry } from "../components/NewIndustry";
import { PageHead } from "../components/PageHead";
import { Panel } from "../components/Panel";
import { Region, SkeletonBlock, SkeletonRows } from "../components/states";
import { editValue, fastPath, parseDiff } from "../lib/config";
import { monthLabel, monthName } from "../lib/dates";
import { count, money, NO_SCALE, percent, scaleFor } from "../lib/format";
import { useGlobal } from "../lib/global";
import { describeValueRule, humanise, inline, label } from "../lib/labels";

export function ConfigPage() {
  const g = useGlobal();
  const versions = useVersions(g.industry);
  const list = versions.data ?? [];
  const live = list.find((v) => v.live)?.version ?? g.config.live_version ?? null;
  const draft = list.find((v) => v.status === "draft" && live != null && v.version > live);
  const previous = list
    .filter((v) => v.status === "published" && live != null && v.version < live)
    .map((v) => v.version)
    .sort((a, b) => b - a)[0];
  // ?diff=N shows what version N changed against the version before it; otherwise the
  // draft against live, or live against the version before
  const [params, setParams] = useSearchParams();
  const asked = Number(params.get("diff"));
  const before = (n: number) =>
    list
      .map((v) => v.version)
      .filter((v) => v < n)
      .sort((x, y) => y - x)[0];
  const chosen = list.some((v) => v.version === asked) && before(asked) != null ? asked : null;
  const [a, b] =
    chosen != null
      ? [before(chosen) ?? null, chosen]
      : draft
        ? [live, draft.version]
        : [previous ?? null, live];
  const showChanges = (n: number) =>
    setParams((prev) => {
      const next = new URLSearchParams(prev);
      next.set("diff", String(n));
      return next;
    });

  return (
    <main className="page">
      <PageHead
        title="Config"
        sub={`Add an industry, or change its transaction types, outcomes, cost drivers and penalties, without touching code. See what a change does to ${g.period ? monthName(g.period, g.money.locale) : "the data"} before you publish it.`}
        tools={<NewIndustry />}
      />
      <div className="grid">
        <VersionsPanel query={versions} live={live} onShow={showChanges} shown={b ?? null} />
        <DiffPanel a={a ?? null} b={b ?? null} />
        <ImpactPanel live={live} />
      </div>
    </main>
  );
}

function VersionsPanel({
  query,
  live,
  onShow,
  shown,
}: {
  query: ReturnType<typeof useVersions>;
  live: number | null;
  onShow: (version: number) => void;
  shown: number | null;
}) {
  const g = useGlobal();
  const detail = useVersion(g.industry, live);
  const client = useQueryClient();
  const [confirm, setConfirm] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const resolved = (detail.data?.resolved ?? {}) as {
    cost_drivers?: { name: string; label?: string | null }[];
    value_rules?: S["ValueRuleOut"][];
  };
  const custom = g.config.outcomes.filter((o) => o.custom).length;

  const rollback = async (to: number) => {
    setError(null);
    try {
      await post(
        `/configs/${encodeURIComponent(g.industry)}/rollback`,
        {
          rescore: true,
          change_note: `Rolled back to v${to}`,
        },
        { to },
      );
      setConfirm(null);
      await client.invalidateQueries();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "the rollback failed");
    }
  };

  const defines: { name: string; n: number; items: string[] }[] = [
    {
      name: "Transaction types",
      n: g.config.counts.transaction_types ?? 0,
      items: g.config.transaction_types.map((t) => label(t, g.labels)),
    },
    {
      name: custom ? `Outcome categories, ${custom} custom` : "Outcome categories",
      n: g.config.counts.outcome_categories ?? 0,
      items: g.config.outcomes.map((o) =>
        o.custom
          ? `${label(o.label, g.labels)} (${inline(label(o.outcome, g.labels))})`
          : label(o.label, g.labels),
      ),
    },
    {
      name: "Cost drivers",
      n: g.config.counts.cost_drivers ?? 0,
      items: (resolved.cost_drivers ?? []).map((d) => d.label ?? humanise(d.name)),
    },
    {
      name: "Values and penalties",
      n: g.config.counts.value_rules ?? 0,
      items: (resolved.value_rules ?? []).map(
        (v) =>
          `${describeValueRule(v, g.labels)}: ${typeof v.value === "number" ? money(v.value, g.money, { scale: NO_SCALE, sign: true }) : v.value}`,
      ),
    },
  ];

  return (
    <Panel id="versions" className="span-3" title={`${g.config.label} config`}>
      <div className="defines">
        <h3>What live v{live} defines</h3>
        {defines.map((d) => (
          <details key={d.name}>
            <summary className="kv">
              <span>{d.name}</span>
              <span className="fig">{count(d.n, g.money.locale)}</span>
            </summary>
            <ul className="rlist">
              {d.items.map((i) => (
                <li key={i} className="note">
                  {i}
                </li>
              ))}
            </ul>
          </details>
        ))}
      </div>
      <h3 className="defines__h">Versions</h3>
      {error && (
        <p className="callout" role="alert">
          {error}
        </p>
      )}
      <Region query={query} what="Versions" skeleton={<SkeletonBlock lines={6} />}>
        {(vs) => (
          <ol className="rlist">
            {[...vs]
              .sort((x, y) => y.version - x.version)
              .map((v) => (
                <li key={v.version}>
                  <div className="row">
                    <span className={v.live ? "current fig" : "fig"}>v{v.version}</span>
                    {v.live ? (
                      <Settled>Live</Settled>
                    ) : v.status === "draft" ? (
                      <Tag>Draft</Tag>
                    ) : (
                      v.effective_from && (
                        <span className="note">
                          {monthLabel(v.effective_from.slice(0, 7), g.money.locale)}
                        </span>
                      )
                    )}
                  </div>
                  <span className="note">
                    {v.change_note ?? "No change note"}
                    {v.rolled_back_from ? `, a rollback to v${v.rolled_back_from}` : ""}
                  </span>
                  {v.version > 1 && v.version !== shown && (
                    <div>
                      <button className="rowbtn" type="button" onClick={() => onShow(v.version)}>
                        Show what v{v.version} changed
                      </button>
                    </div>
                  )}
                  {!v.live && v.status === "published" && live != null && (
                    <div>
                      {confirm === v.version ? (
                        <button
                          className="btn"
                          type="button"
                          onClick={() => void rollback(v.version)}
                        >
                          Confirm: publish v{v.version} again
                        </button>
                      ) : (
                        <button
                          className="rowbtn"
                          type="button"
                          onClick={() => setConfirm(v.version)}
                        >
                          Roll back to v{v.version}
                        </button>
                      )}
                    </div>
                  )}
                </li>
              ))}
          </ol>
        )}
      </Region>
      <p className="note">
        Every result keeps the version that scored it, and a rollback publishes an old version again
        as a new one, so history never changes quietly.
      </p>
    </Panel>
  );
}

function DiffPanel({ a, b }: { a: number | null; b: number | null }) {
  const g = useGlobal();
  const [view, setView] = useState<"diff" | "file">("diff");
  const diff = useDiff(g.industry, a, b);
  const newer = useVersion(g.industry, b);
  const lines = diff.data ? parseDiff(diff.data.text) : [];
  const changed = lines.filter((l) => l.kind === "add").length;
  return (
    <Panel
      id="diff"
      className="span-5"
      title={a != null && b != null ? `v${a} to v${b}` : "The live version"}
      note={
        diff.data
          ? `configs/${g.industry}/v${b}.yaml, ${count(changed, g.money.locale)} ${changed === 1 ? "line" : "lines"} changed`
          : undefined
      }
      tools={
        <Seg
          label="View"
          options={[
            { value: "diff", label: "Diff" },
            { value: "file", label: "Full file" },
          ]}
          value={a != null ? view : "file"}
          onChange={setView}
        />
      }
    >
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
              {d.yaml.split("\n").map((t, i) => (
                <div key={i} className="ln">
                  <b>{i + 1}</b>
                  <i />
                  <span>{t}</span>
                </div>
              ))}
            </div>
          )}
        </Region>
      )}
      {newer.data && (
        <p className="note">
          Schema valid.{" "}
          {newer.data.lineage.length > 1
            ? `Inherits ${newer.data.lineage.slice(0, -1).join(" and ")}.`
            : "Inherits nothing."}
        </p>
      )}
    </Panel>
  );
}

function ImpactPanel({ live }: { live: number | null }) {
  const g = useGlobal();
  const client = useQueryClient();
  const month = g.period ? monthName(g.period, g.money.locale) : "the period";
  const rules = useValueRules(g.industry, g.scope());
  const summary = useSummary(g.scope());
  const liveYaml = useVersion(g.industry, live);
  const movable = (rules.data ?? []).filter((r) => r.constant && r.count > 0);
  const defaultRule =
    movable.filter((r) => Number(r.value) < 0).sort((x, y) => y.count - x.count)[0] ?? movable[0];
  const [ruleId, setRuleId] = useState<string | null>(null);
  const rule = movable.find((r) => r.id === ruleId) ?? defaultRule;
  const current = rule ? Number(rule.value) : 0;
  const [picked, setPicked] = useState<number | null>(null);
  const value = picked ?? current;
  const [note, setNote] = useState("");
  // A checked edit: its YAML and its impact. Nothing is saved until Publish.
  const [step, setStep] = useState<{ yaml: string; impact: S["ImpactOut"] } | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const next = g.config.latest_version + 1;
  const m = g.money;

  // The slider runs on the amount's size, so for a penalty the smallest sits on the
  // left and the largest on the right; the sign is put back on every value it gives.
  const sign = current < 0 ? -1 : 1;
  const lo = Math.round(Math.abs(current) * 0.5);
  const hi = Math.round(Math.abs(current) * 2.5);
  const stepSize = Math.max(1, Math.round(Math.abs(current) / 30));

  const check = async () => {
    if (!rule || !liveYaml.data) return;
    const yaml = editValue(liveYaml.data.yaml, rule.id, value, next);
    if (!yaml) {
      setMessage(`Rule ${rule.id} is not written on one line, so change it in the YAML instead.`);
      return;
    }
    setBusy(true);
    setMessage(null);
    try {
      // The preview re-scores the edited YAML itself: checking saves no draft, so a
      // check that is discarded leaves the version list as it was.
      const impact = await post<S["ImpactOut"]>(
        `/configs/${encodeURIComponent(g.industry)}/preview`,
        { yaml, ...(g.range ?? {}) },
      );
      setStep({ yaml, impact });
    } catch (e) {
      setMessage(e instanceof ApiError ? [e.message, ...e.problems].join(" ") : "the check failed");
    } finally {
      setBusy(false);
    }
  };

  const publish = async () => {
    if (!step || !rule) return;
    setBusy(true);
    try {
      // Only now is the draft saved, then published.
      const draft = await post<S["VersionInfo"]>("/configs", {
        name: g.industry,
        yaml: step.yaml,
        change_note: note || `${rule.id} from ${current} to ${value}`,
      });
      const out = await post<S["VersionInfo"]>(
        `/configs/${encodeURIComponent(g.industry)}/publish`,
        {
          version: draft.version,
          change_note: note || undefined,
          rescore: true,
        },
      );
      setMessage(
        `Published v${out.version}; ${count(out.rescored ?? 0, m.locale)} transactions re-scored.`,
      );
      setStep(null);
      setPicked(null);
      await client.invalidateQueries();
    } catch (e) {
      setMessage(e instanceof ApiError ? e.message : "the publish failed");
    } finally {
      setBusy(false);
    }
  };

  return (
    <Panel
      id="impact"
      className="span-4"
      title={`What a change does to ${month}`}
      note={
        summary.data &&
        `All ${count(summary.data.total.count, m.locale)} transactions, priced again`
      }
    >
      <Region
        query={rules}
        what="Values and penalties"
        skeleton={<SkeletonBlock lines={8} />}
        isEmpty={() => !rule}
        empty={
          <p className="note">No fixed value or penalty priced a transaction in this period.</p>
        }
      >
        {() => {
          if (!rule || !summary.data) return null;
          const t = summary.data.total;
          const after = fastPath(t, { count: rule.count, value: current }, value);
          const scale = scaleFor([t.net, t.penalties, after.net, after.penalties], m.locale);
          const fmt = (v: number) => money(v, m, { scale });
          return (
            <>
              <SelectField
                label="Value or penalty"
                value={rule.id}
                options={movable.map((r) => ({
                  value: r.id,
                  label: describeValueRule(r, g.labels),
                }))}
                onChange={(id) => {
                  setRuleId(id);
                  setPicked(null);
                  setStep(null);
                }}
              />
              <div>
                <div className="panel__head">
                  <label htmlFor="ruleValue">{describeValueRule(rule, g.labels)}</label>
                  <span className="fig">{money(value, m, { scale: NO_SCALE, sign: true })}</span>
                </div>
                <input
                  className="range"
                  id="ruleValue"
                  type="range"
                  min={lo}
                  max={hi}
                  step={stepSize}
                  value={Math.abs(value)}
                  aria-valuetext={money(value, m, { scale: NO_SCALE, sign: true })}
                  onChange={(e) => {
                    setPicked(sign * Number(e.target.value));
                    setStep(null);
                  }}
                />
                <div className="panel__head">
                  <span className="note fig">{money(sign * lo, m, { scale: NO_SCALE })}</span>
                  <span className="note">
                    v{live} uses {money(current, m, { scale: NO_SCALE })}
                  </span>
                  <span className="note fig">{money(sign * hi, m, { scale: NO_SCALE })}</span>
                </div>
              </div>
              <table className="statement">
                <thead>
                  <tr>
                    <th scope="col" style={{ width: "46%" }}>
                      <span className="visually-hidden">Measure</span>
                    </th>
                    <th scope="col" className="r" style={{ width: "27%" }}>
                      v{live}
                    </th>
                    <th scope="col" className="r" style={{ width: "27%" }}>
                      Draft
                    </th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <th scope="row">Net return</th>
                    <td className="r fig">{fmt(t.net)}</td>
                    <td className="r fig">{fmt(after.net)}</td>
                  </tr>
                  <tr>
                    <th scope="row">ROI</th>
                    <td className="r fig">{percent(t.roi, m.locale)}</td>
                    <td className="r fig">{percent(after.roi, m.locale)}</td>
                  </tr>
                  <tr>
                    <th scope="row">Cost of failure</th>
                    <td className="r fig">{fmt(Math.abs(t.penalties))}</td>
                    <td className="r fig">{fmt(Math.abs(after.penalties))}</td>
                  </tr>
                  <tr>
                    <th scope="row">Transactions it prices</th>
                    <td className="r fig">{count(rule.count, m.locale)}</td>
                    <td className="r fig">{count(rule.count, m.locale)}</td>
                  </tr>
                </tbody>
              </table>
              <p className="note">
                Net return changes by{" "}
                {t.net
                  ? percent(after.delta / Math.abs(t.net), m.locale, { digits: 1, sign: true })
                  : money(after.delta, m)}
                . A value or penalty is a judgement about what an outcome is worth to the business:
                it re-ranks the problems and never changes what was spent.
              </p>
              {step && (
                <p className="callout" role="status">
                  Full re-score of v{next}: net return {fmt(step.impact.draft.net)},{" "}
                  {count(step.impact.changed, m.locale)} transactions change.
                  {Math.abs(step.impact.draft.net - after.net) < 0.5
                    ? " It agrees with the slider."
                    : ""}
                </p>
              )}
              {message && (
                <p className="callout" role="alert">
                  {message}
                </p>
              )}
              <label className="field" htmlFor="note">
                Change note
              </label>
              <textarea
                className="input"
                id="note"
                name="note"
                rows={2}
                value={note}
                onChange={(e) => setNote(e.target.value)}
              />
              <div className="tools">
                {step ? (
                  <button
                    className="btn btn--primary"
                    type="button"
                    disabled={busy}
                    onClick={() => void publish()}
                  >
                    Publish v{next}
                  </button>
                ) : (
                  <button
                    className="btn btn--primary"
                    type="button"
                    disabled={busy || value === current}
                    onClick={() => void check()}
                  >
                    Check v{next} against every transaction
                  </button>
                )}
                <button
                  className="btn"
                  type="button"
                  disabled={busy || (value === current && !step)}
                  onClick={() => {
                    setPicked(null);
                    setStep(null);
                    setMessage(null);
                  }}
                >
                  Discard
                </button>
              </div>
            </>
          );
        }}
      </Region>
    </Panel>
  );
}
