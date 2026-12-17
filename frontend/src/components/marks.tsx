/** Bars and marks from app.css. Widths are data; colours are the theme's viz tokens. */
import type { ReactNode } from "react";

function pct(share: number): string {
  return `${Math.max(0, Math.min(1, share)) * 100}%`;
}

export function Bar({ share, mark, thin }: { share: number; mark: string; thin?: boolean }) {
  return (
    <span className={thin ? "bar bar--thin" : "bar"}>
      <span className={`bar__fill ${mark}`} style={{ width: pct(share) }} />
    </span>
  );
}

/** A diverging bar: losses run left in the signal colour, gains run right. */
export function DivBar({
  value,
  max,
  className = "",
}: {
  value: number | null | undefined;
  max: number;
  className?: string;
}) {
  const v = value ?? 0;
  const share = max > 0 ? Math.abs(v) / max / 2 : 0;
  return (
    <span className={`dv ${className}`.trim()}>
      {v !== 0 && <span className={v < 0 ? "neg" : "pos"} style={{ width: pct(share) }} />}
    </span>
  );
}

export function Swatch({ mark }: { mark: string }) {
  return <span className={`sw ${mark}`} aria-hidden="true" />;
}

export function Mix({
  parts,
  label,
}: {
  parts: { key: string; mark: string; share: number }[];
  label: string;
}) {
  return (
    <div className="mix" role="img" aria-label={label}>
      {parts
        .filter((p) => p.share > 0)
        .map((p) => (
          <span key={p.key} className={p.mark} style={{ width: pct(p.share) }} />
        ))}
    </div>
  );
}

export function Tag({ children }: { children: ReactNode }) {
  return <span className="tag">{children}</span>;
}

/** The settled stamp: shown when a period's costs come from real bills. */
export function Settled({ children }: { children: ReactNode }) {
  return (
    <span className="settled">
      <svg
        width="14"
        height="14"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2.4"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <path d="M5 12.5l4.5 4.5L19 7.5" />
      </svg>
      {children}
    </span>
  );
}

export function StatRow({
  items,
}: {
  items: { label: string; value: ReactNode; words?: boolean }[];
}) {
  return (
    <dl className="stats">
      {items.map((i) => (
        <div key={i.label}>
          <dt>{i.label}</dt>
          <dd className={i.words ? "words" : "fig"}>{i.value}</dd>
        </div>
      ))}
    </dl>
  );
}
