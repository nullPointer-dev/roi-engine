/** Titles and shading for the Review page, built from the evaluation. */
import type { S } from "../api/client";
import { label, type Labels, OUTCOMES } from "./labels";

/** Fewer held-out examples than this, and a class's figures are too noisy to rank. */
export const MIN_SUPPORT = 30;

/** The outcome with the lowest F1 among those with enough examples to judge. */
export function hardest(e: S["Evaluation"]): string | null {
  const judged = OUTCOMES.filter((o) => (e.per_class[o]?.support ?? 0) >= MIN_SUPPORT);
  if (!judged.length) return null;
  return judged.reduce((a, b) => ((e.per_class[b]?.f1 ?? 1) < (e.per_class[a]?.f1 ?? 1) ? b : a));
}

/**
 * The costliest mistake: a failure scored as a success hides its penalty and flatters
 * ROI, so the largest such cell is flagged; otherwise the largest mistake of any kind.
 */
export function costliest(
  e: S["Evaluation"],
): { truth: string; decided: string; n: number } | null {
  let best: { truth: string; decided: string; n: number } | null = null;
  let bestFlatters = false;
  for (const truth of OUTCOMES) {
    for (const decided of OUTCOMES) {
      if (truth === decided) continue;
      const n = e.confusion[truth]?.[decided] ?? 0;
      if (!n) continue;
      const flatters = decided === "success";
      if (!best || (flatters && !bestFlatters) || (flatters === bestFlatters && n > best.n)) {
        best = { truth, decided, n };
        bestFlatters = flatters;
      }
    }
  }
  return best;
}

/** Shade a confusion cell by its share of the row. */
export function cmShade(n: number, rowTotal: number): string {
  if (!n || !rowTotal) return "cm-0";
  const share = n / rowTotal;
  return share >= 0.7 ? "cm-4" : share >= 0.3 ? "cm-3" : share >= 0.1 ? "cm-2" : "cm-1";
}

export function mistakeTitle(
  m: { truth: string; decided: string; n: number },
  labels: Labels,
): string {
  const t = label(m.truth, labels).toLowerCase();
  const d = label(m.decided, labels).toLowerCase();
  return `${m.n} ${m.n === 1 ? "transaction" : "transactions"} that ended ${t} were scored as ${d}`;
}

/** The label a reviewer confirms, and the other one they can choose instead. */
export function reviewChoices(lean: string): [string, string] {
  return [lean, lean === "success" ? "wrong" : "success"];
}

/** How the scores were calibrated, in words. */
export function calibrationName(method: string): string {
  if (method === "noisy_platt") return "Platt scaling with the label noise modelled";
  if (method === "platt") return "Platt scaling";
  if (method === "isotonic") return "isotonic calibration";
  return `${method} calibration`;
}

export type Kind = "all" | "disagreed" | "not_read";

/**
 * The funnel: who settled each outcome. Rules first; the rest go on to the classifier,
 * which settles what it is sure of; its band goes to the judge, which settles where it
 * agrees; what is left waits for a person.
 */
export function funnel(
  m: Pick<S["MlMetricsOut"], "decided_by" | "waiting">,
  q: Pick<S["ReviewQueue"], "total" | "judge_disagreed">,
): {
  total: number;
  rule: number;
  toClassifier: number;
  classifier: number;
  unsure: number;
  judgeRead: number;
  judgeSettled: number;
  human: number;
} {
  const d = m.decided_by;
  const total = Object.values(d).reduce((s, n) => s + n, 0);
  const rule = d.rule ?? 0;
  const waitingMl = m.waiting?.ml ?? 0;
  const judgeRead = d.judge ?? 0;
  return {
    total,
    rule,
    toClassifier: total - rule,
    classifier: (d.ml ?? 0) - waitingMl,
    unsure: waitingMl + judgeRead,
    judgeRead,
    judgeSettled: judgeRead - q.judge_disagreed,
    human: d.human ?? 0,
  };
}

/** One ribbon per outcome: right (the diagonal) and missed; the lowest recall is flagged. */
export function ribbons(
  e: Pick<S["Evaluation"], "confusion" | "per_class">,
): { outcome: string; ok: number; miss: number; support: number; lowest: boolean }[] {
  const rows = OUTCOMES.map((o) => {
    const row = e.confusion[o] ?? {};
    const support = e.per_class[o]?.support ?? Object.values(row).reduce((s, n) => s + n, 0);
    const ok = row[o] ?? 0;
    return { outcome: o as string, ok, miss: Math.max(0, support - ok), support, lowest: false };
  }).filter((r) => r.support > 0);
  const worst = rows.reduce<(typeof rows)[number] | null>(
    (a, r) => (!a || r.ok / r.support < a.ok / a.support ? r : a),
    null,
  );
  if (worst) worst.lowest = true;
  return rows;
}
