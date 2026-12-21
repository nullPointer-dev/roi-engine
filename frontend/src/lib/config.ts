/**
 * Config page helpers: the slider's fast path, editing one constant in a version's
 * YAML, and reading a unified diff.
 */

/**
 * Moving one constant value rule from `from` to `to` moves net return by exactly
 * count x (to - from): matching, cost and outcome never depend on the value.
 */
export function fastPath(
  t: { net: number; cost: number; penalties: number },
  rule: { count: number; value: number },
  to: number,
): { net: number; roi: number | null; penalties: number; delta: number } {
  const delta = rule.count * (to - rule.value);
  const penaltyBefore = rule.count * Math.min(rule.value, 0);
  const penaltyAfter = rule.count * Math.min(to, 0);
  const net = t.net + delta;
  return {
    net,
    roi: t.cost ? net / t.cost : null,
    penalties: t.penalties - penaltyBefore + penaltyAfter,
    delta,
  };
}

function escape(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * The next version's YAML with one rule's constant changed: the `version:` line and
 * the one-line rule `{id: <id>, ... value: <n>}`. Null when the rule is not written on
 * one line, so the caller sends the person to the YAML instead of guessing.
 */
export function editValue(
  yaml: string,
  ruleId: string,
  value: number,
  version: number,
): string | null {
  const rule = new RegExp(
    `^(\\s*-\\s*\\{[^\\n]*\\bid:\\s*${escape(ruleId)}\\b[^\\n]*\\bvalue:\\s*)(-?[0-9.]+)`,
    "m",
  );
  if (!rule.test(yaml) || !/^version:\s*\d+/m.test(yaml)) return null;
  return yaml
    .replace(rule, (_, head: string) => `${head}${value}`)
    .replace(/^version:\s*\d+/m, `version: ${version}`);
}

export type DiffLine = { kind: "add" | "del" | "same" | "skip"; n: number | null; text: string };

/** A unified diff as lines with the new file's line numbers. */
export function parseDiff(text: string): DiffLine[] {
  const out: DiffLine[] = [];
  let n = 0;
  for (const raw of text.split("\n")) {
    if (raw.startsWith("---") || raw.startsWith("+++")) continue;
    const hunk = /^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@/.exec(raw);
    if (hunk) {
      if (out.length) out.push({ kind: "skip", n: null, text: "unchanged lines" });
      n = Number(hunk[1]) - 1;
      continue;
    }
    if (raw.startsWith("+")) out.push({ kind: "add", n: ++n, text: raw.slice(1) });
    else if (raw.startsWith("-")) out.push({ kind: "del", n: n + 1, text: raw.slice(1) });
    else if (raw.startsWith(" ")) out.push({ kind: "same", n: ++n, text: raw.slice(1) });
  }
  return out;
}

/**
 * Several constants moved at once: each moves net return by its count x change, and
 * the changes add up, since no rule's value changes which rule prices a transaction.
 */
export function fastPathMany(
  t: { net: number; cost: number; penalties: number },
  changes: { count: number; value: number; to: number }[],
): { net: number; roi: number | null; penalties: number; delta: number; repriced: number } {
  let delta = 0;
  let penalties = t.penalties;
  let repriced = 0;
  for (const c of changes) {
    if (c.to === c.value) continue;
    const one = fastPath({ ...t, penalties: 0 }, { count: c.count, value: c.value }, c.to);
    delta += one.delta;
    penalties += one.penalties;
    repriced += c.count;
  }
  const net = t.net + delta;
  return { net, roi: t.cost ? net / t.cost : null, penalties, delta, repriced };
}

/** The next version's YAML with several rules' constants changed; null if any rule is not on one line. */
export function editValues(
  yaml: string,
  values: Record<string, number>,
  version: number,
): string | null {
  let out: string | null = yaml;
  for (const [id, v] of Object.entries(values)) {
    out = out == null ? null : editValue(out, id, v, version);
  }
  return out;
}
