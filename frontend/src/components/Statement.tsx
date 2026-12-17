/**
 * The statement: value created, less infra, labour and penalties, down to net
 * return. It is the product's signature, on Overview for a period and, as the
 * receipt, for one transaction.
 */
import type { ReactNode } from "react";

import { Bar } from "./marks";

export type StatementLine = {
  key: string;
  label: ReactNode;
  detail?: ReactNode;
  figure: string;
  /** Bar length as a share of the largest line; omit for no bar. */
  share?: number;
  mark?: string;
};

/**
 * `total` is the bottom line under the heavy rule: net return in its large figure.
 * The receipt passes `foot` instead, plain rows for cost to serve and the value or penalty.
 */
export function Statement({
  lines,
  total,
  foot = [],
}: {
  lines: StatementLine[];
  total?: StatementLine;
  foot?: StatementLine[];
}) {
  const bars = lines.some((l) => l.share !== undefined);
  return (
    <table className="statement">
      <tbody>
        {lines.map((l) => (
          <Row key={l.key} line={l} bars={bars} />
        ))}
      </tbody>
      <tfoot>
        {total && <Row line={total} bars={bars} net />}
        {foot.map((l) => (
          <Row key={l.key} line={l} bars={bars} />
        ))}
      </tfoot>
    </table>
  );
}

function Row({ line, bars, net }: { line: StatementLine; bars: boolean; net?: boolean }) {
  return (
    <tr>
      <th scope="row" style={bars ? { width: "40%" } : undefined}>
        {line.label}
        {line.detail && <span className="detail">{line.detail}</span>}
      </th>
      {bars && (
        <td className="barcell" style={{ width: "38%" }}>
          {line.share !== undefined && <Bar share={line.share} mark={line.mark ?? "m-main"} />}
        </td>
      )}
      <td className={net ? "r" : "r fig"} style={bars ? { width: "22%" } : undefined}>
        {net ? <span className="netfig fig">{line.figure}</span> : line.figure}
      </td>
    </tr>
  );
}
