/**
 * The money strip (design/Coral-Transactions-v2.dc.html): the period's transactions in
 * bands of net return, money made above the line and lost below it, each bar stacked by
 * outcome. A band can be chosen to list its transactions in the ledger below; the needle
 * marks the open transaction.
 */
import { useState } from "react";

import type { S } from "../api/client";
import { count, money, NO_SCALE, percent } from "../lib/format";
import { useGlobal } from "../lib/global";
import { label, OUTCOMES, outcomeMark } from "../lib/labels";
import { bandRange, barHeight } from "../lib/ledger";
import { Swatch } from "./marks";

const exact = { scale: NO_SCALE };

export function MoneyStrip({
  data,
  month,
  chosen,
  needle,
  onPick,
}: {
  data: S["BandsOut"];
  month: string;
  chosen: { lo: number; hi: number } | null;
  needle: { id: string; net: number } | null;
  onPick: (band: S["BandOut"] | null) => void;
}) {
  const g = useGlobal();
  const m = { currency: data.currency, locale: g.money.locale };
  const fmt = (v: number) => money(v, m, { ...exact, sign: true });
  const whole = (v: number) => money(v, m, { ...exact, sign: true }).replace(/[.,]00(?=\D*$)/, "");
  const short = (v: number) => money(v, m, { sign: true });
  const [hover, setHover] = useState<number | null>(null);
  const bands = data.bands;
  const n = bands.length;
  const lo = bands[0]?.lo ?? 0;
  const hi = bands[n - 1]?.hi ?? 1;
  const pos = (v: number) => ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * 100;
  const maxAbs = Math.max(0, ...bands.map((b) => Math.abs(b.net)));
  const on = chosen ? bands.findIndex((b) => b.lo === chosen.lo && b.hi === chosen.hi) : -1;
  const width = data.width ?? 0;
  const readout = (b: S["BandOut"]) => {
    const parts = OUTCOMES.filter((o) => b.by_outcome[o]?.count).map(
      (o) => `${count(b.by_outcome[o]!.count, m.locale)} ${label(o, g.labels).toLowerCase()}`,
    );
    const mix =
      parts.length > 1
        ? ` (${parts.join(", ")})`
        : parts.length === 1
          ? `, all ${parts[0]!.replace(/^[\d,]+ /, "")}`
          : "";
    return `${bandRange(b.lo, b.hi, whole)}: ${count(b.count, m.locale)} ${b.count === 1 ? "transaction" : "transactions"}${mix}, ${b.net < 0 ? "lost" : "made"} ${short(Math.abs(b.net)).replace(/^\+/, "")}.`;
  };
  const shown = hover ?? (on >= 0 ? on : null);
  const step = Math.max(1, Math.ceil(n / 10));
  const made = data.made;
  const lost = data.lost;
  const leak = data.leak;
  const succ = (side: S["BandSide"]) =>
    side.successes === side.count
      ? "all successes"
      : `${count(side.successes, m.locale)} of them successes`;
  return (
    <section className="panel ms" aria-labelledby="ms-h">
      <div className="panel__head">
        <div>
          <h2 id="ms-h">{`Where ${month}’s money was made and lost`}</h2>
          <p className="note">
            {`Each bar adds up the net return of the transactions that landed in one ${whole(width).replace(/^\+/, "")} band. Above the line they made money; below it they lost money.`}
          </p>
        </div>
        <p className="ms__net">
          <span>Net return</span>
          <span className="fig">{short(data.net)}</span>
          <span>{`ROI ${percent(data.roi, m.locale) || "n/a"}`}</span>
        </p>
      </div>
      <div className="ms__mini">
        <span>{`Made money: ${count(made.count, m.locale)} transactions, ${short(made.net)}`}</span>
        <span>{`Lost money: ${count(lost.count, m.locale)} transactions, ${short(lost.net)}`}</span>
        {leak && <span>{`${label(leak.outcome, g.labels)} alone: ${short(leak.net)}`}</span>}
      </div>
      <div className={on >= 0 ? "ms__chart is-filtered" : "ms__chart"}>
        <div className="ms__base" />
        <div className="ms__zero" style={{ left: `${pos(0)}%` }} />
        <div
          className="ms__bins"
          role="group"
          aria-label={`Net return bands from ${whole(lo)} to ${whole(hi)}`}
          style={{ gridTemplateColumns: `repeat(${n}, minmax(0, 1fr))` }}
        >
          {bands.map((b, i) => {
            const px = barHeight(b.net, b.count, maxAbs);
            const segs = OUTCOMES.filter((o) => b.by_outcome[o]?.count).map((o) => ({
              o,
              h: b.net ? (Math.abs(b.by_outcome[o]!.net) / Math.abs(b.net)) * px : px,
            }));
            const up = b.net >= 0 ? [...segs].reverse() : [];
            const down = b.net < 0 ? segs : [];
            return (
              <button
                key={b.lo}
                type="button"
                className={i === on ? "bin is-on" : "bin"}
                aria-pressed={i === on}
                aria-label={`${readout(b)} ${i === on ? "Listed in the ledger." : "Press to list them."}`}
                onClick={() => onPick(i === on ? null : b)}
                onMouseEnter={() => setHover(i)}
                onMouseLeave={() => setHover(null)}
                onFocus={() => setHover(i)}
                onBlur={() => setHover(null)}
              >
                <span className="bin__up">
                  {up.map((s) => (
                    <span
                      key={s.o}
                      className={`bin__seg ${outcomeMark(s.o)}`}
                      style={{ height: `${s.h.toFixed(2)}px` }}
                    />
                  ))}
                </span>
                <span className="bin__down">
                  {down.map((s) => (
                    <span
                      key={s.o}
                      className={`bin__seg ${outcomeMark(s.o)}`}
                      style={{ height: `${s.h.toFixed(2)}px` }}
                    />
                  ))}
                </span>
              </button>
            );
          })}
        </div>
        {needle && (
          <div className="ms__needle" style={{ left: `${pos(needle.net)}%` }} aria-hidden="true">
            <span className="ms__pin">{`${needle.id}, ${fmt(needle.net)}`}</span>
          </div>
        )}
        <div className="ms__q ms__q--made">
          <b>Made money</b>
          <span className="fig">{short(made.net)}</span>
          <p>{`${count(made.count, m.locale)} transactions, ${succ(made)}`}</p>
        </div>
        <div className="ms__q ms__q--lost">
          <b>Lost money</b>
          <span className="fig">{short(lost.net)}</span>
          <p>{`${count(lost.count, m.locale)} transactions, ${succ(lost)}`}</p>
          {leak && (
            <p>
              <Swatch mark={outcomeMark(leak.outcome)} />
              {`${label(leak.outcome, g.labels)} alone: ${short(Math.abs(leak.net)).replace(/^\+/, "")}${leak.share != null ? `, ${percent(leak.share, m.locale)} of it` : ""}`}
            </p>
          )}
        </div>
      </div>
      <div className="ms__axis" aria-hidden="true">
        {bands
          .map((b, i) => ({ b, i }))
          .filter(({ i }) => i % step === 0)
          .map(({ b }) => (
            <span key={b.lo} style={{ left: `${pos(b.lo)}%` }}>
              {b.lo === 0 ? whole(0).replace(/^[+−-]/, "") : whole(b.lo)}
            </span>
          ))}
      </div>
      <div className="ms__foot">
        <p className="ms__readout" aria-live="polite">
          {shown != null && bands[shown]
            ? readout(bands[shown])
            : "Point at a band to read it. Click one to list its transactions in the ledger below."}
        </p>
        <ul className="legend" style={{ listStyle: "none", margin: 0, padding: 0 }}>
          {OUTCOMES.map((o) => (
            <li key={o}>
              <Swatch mark={outcomeMark(o)} />
              {label(o, g.labels)}
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}
