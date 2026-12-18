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
