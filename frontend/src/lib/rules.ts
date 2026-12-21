/**
 * A config's classification rules in plain words, for the Config page's "How it
 * ends" column. Conditions are the engine's DSL ({field, op, value} leaves under
 * any, all and not). A few common fields have their own wording; every other field
 * reads "{Field} {op in words} {value}", so a new industry needs no code.
 */
import { inline, label, type Labels } from "./labels";

type Leaf = { field: string; op: string; value?: unknown };
export type Condition = Leaf | { any: Condition[] } | { all: Condition[] } | { not: Condition };

export type Rule = {
  id?: string | null;
  outcome: string;
  when?: Condition | null;
  verify_with_ml?: boolean;
};

export type RuleWords = {
  /** When it matches, in words: "A server error, code 500 or more, or a time out". */
  when: string;
  /** The canonical outcome it sets. */
  outcome: string;
  /** The config's own label when it is a custom one, else null. */
  custom: string | null;
  /** A short note under the outcome: a threshold, or who checks it. */
  detail: string | null;
};

const OPS: Record<string, string> = {
  eq: "is",
  neq: "is not",
  gt: "is more than",
  gte: "is at least",
  lt: "is less than",
  lte: "is at most",
  in: "is one of",
};

function valueWords(value: unknown, labels: Labels): string {
  if (Array.isArray(value)) return value.map((v) => valueWords(v, labels)).join(", ");
  if (typeof value === "string") return inline(label(value, labels));
  if (typeof value === "boolean") return value ? "true" : "false";
  return String(value);
}

/** The wording of one leaf, sentence case. */
function leafWords(c: Leaf, labels: Labels): string {
  const on = c.value === true && c.op === "eq";
  // the engine's own derived signals, and fields common to conversation configs
  if (c.field === "http_status" && c.op === "gte")
    return `A server error, code ${String(c.value)} or more`;
  if (c.field === "timeout" && on) return "A time out";
  if (c.field === "loop_score" && c.op === "gte") return "The customer asks the same thing again";
  if (c.field === "idle_closed" && on) return "Closed after going quiet";
  if (c.field === "abandoned" && on) return "Abandoned";
  if (c.field === "misrouted" && on) return "Sent to the wrong team";
  if (c.field === "escalated" && on) return "Escalated";
  if (c.field === "resolved" && on) return "A person resolved it";
  if (c.field === "response_text" && c.op === "exists") return "The bot replied";
  const field = label(c.field, labels);
  if (c.op === "exists") return `${field} is present`;
  return `${field} ${OPS[c.op] ?? c.op} ${valueWords(c.value, labels)}`;
}

function join(parts: string[], word: string): string {
  return parts.map((p, i) => (i === 0 ? p : inline(p))).join(`, ${word} `);
}

export function conditionWords(c: Condition | null | undefined, labels: Labels = {}): string {
  if (!c) return "Always";
  if ("any" in c)
    return join(
      c.any.map((x) => conditionWords(x, labels)),
      "or",
    );
  if ("all" in c)
    return join(
      c.all.map((x) => conditionWords(x, labels)),
      "and",
    );
  if ("not" in c) return `Not ${inline(conditionWords(c.not, labels))}`;
  return leafWords(c, labels);
}

/** The first threshold on the engine's loop score, for the detail line. */
function loopThreshold(c: Condition | null | undefined): number | null {
  if (!c) return null;
  if ("any" in c) return c.any.map(loopThreshold).find((x) => x != null) ?? null;
  if ("all" in c) return c.all.map(loopThreshold).find((x) => x != null) ?? null;
  if ("not" in c) return null;
  return c.field === "loop_score" && c.op === "gte" && typeof c.value === "number" ? c.value : null;
}

/**
 * One rule in words. `canonical` maps the config's custom labels to the five
 * outcomes; `judge` says whether the config has an LLM judge behind the classifier.
 */
export function describeRule(
  rule: Rule,
  labels: Labels = {},
  canonical: Record<string, string> = {},
  judge = false,
): RuleWords {
  const custom = canonical[rule.outcome] != null ? rule.outcome : null;
  const loop = loopThreshold(rule.when);
  const detail = rule.verify_with_ml
    ? judge
      ? "checked by the classifier, and the judge when unsure"
      : "checked by the classifier"
    : loop != null
      ? `similarity ${loop} or more`
      : null;
  return {
    when: conditionWords(rule.when, labels),
    outcome: custom ? (canonical[rule.outcome] ?? rule.outcome) : rule.outcome,
    custom: custom ? inline(label(custom, labels)) : null,
    detail,
  };
}

/** A small count in words, for a sentence: "Six rules, checked in order". */
export function countWords(n: number): string {
  const words = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"];
  return words[n] ?? String(n);
}
