/**
 * Display names. Industry values (journeys, channels, teams, types) come from the
 * config's `labels:` map, or are humanised from snake_case. The only fixed names
 * here are the engine's own contracts: the five canonical outcomes, the methods
 * that decide an outcome, result statuses and cost categories.
 */

export type Labels = Record<string, string>;

/** What an empty dimension (no team, no journey) reads as. */
export const NOT_SET = "Not set";

/** A transaction no handling-mode rule matched: neither the AI nor a person worked on it. */
export const NOT_HANDLED = "Not handled";

/** Why "Not handled" appears, for the note under a table that shows it. */
export const NOT_HANDLED_NOTE =
  "Not handled means no one took them: neither the AI nor a person worked on them, so the rules closed them, usually as no answer.";

/** A handling mode's name; none reads "Not handled". */
export function modeLabel(value: string | null | undefined, labels: Labels = {}): string {
  return value == null || value === "" ? NOT_HANDLED : label(value, labels);
}

type ValueRuleLike = {
  type: string;
  outcome: string;
  channel?: string | null;
  journey?: string | null;
  modality?: string | null;
  value: number | string;
};

export function humanise(value: string): string {
  const s = value.replace(/_/g, " ").trim();
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
}

/**
 * A label in running text: "App chat" reads "app chat", but a word with its own
 * capitals ("LLM input tokens", "WhatsApp") keeps them.
 */
export function inline(text: string): string {
  const first = text.split(" ")[0] ?? "";
  if (/[A-Z]/.test(first.slice(1))) return text;
  return text.charAt(0).toLowerCase() + text.slice(1);
}

export function label(value: string | null | undefined, labels: Labels = {}): string {
  if (value == null || value === "") return NOT_SET;
  return labels[value] ?? humanise(value);
}

/** The five canonical outcomes, in the order the statement problem lists them. */
export const OUTCOMES = ["success", "wrong", "looped", "errored", "no_answer"] as const;
export type Outcome = (typeof OUTCOMES)[number];

/** Each outcome's mark. Looped carries the theme's signal colour: it is the one that argues. */
export const OUTCOME_MARK: Record<Outcome, string> = {
  success: "m-ok",
  wrong: "m-r1",
  looped: "m-hi",
  errored: "m-r2",
  no_answer: "m-r3",
};

export function outcomeMark(outcome: string): string {
  return OUTCOME_MARK[outcome as Outcome] ?? "m-ctx";
}

const METHODS: Record<string, string> = {
  rule: "Rule",
  ml: "ML",
  human: "Person",
  fallback: "Fallback",
};

export function methodLabel(method: string): string {
  return METHODS[method] ?? humanise(method);
}

/** "decided by a rule". */
export function methodPhrase(method: string): string {
  const phrases: Record<string, string> = {
    rule: "a rule",
    ml: "the ML classifier",
    judge: "the judge",
    human: "a person",
    fallback: "the fallback, as nothing else could decide",
  };
  return phrases[method] ?? humanise(method).toLowerCase();
}

/** "Any type, looped, on voice": the value rule in words. */
export function describeValueRule(v: ValueRuleLike, labels: Labels): string {
  const parts = [
    v.type === "*" ? "Any type" : label(v.type, labels),
    label(v.outcome, labels).toLowerCase(),
  ];
  if (v.channel) parts.push(`on ${label(v.channel, labels)}`);
  if (v.journey) parts.push(`in ${label(v.journey, labels)}`);
  if (v.modality) parts.push(`by ${label(v.modality, labels)}`);
  const text = parts.join(", ");
  return typeof v.value === "string" ? `${text}: ${v.value}` : text;
}
