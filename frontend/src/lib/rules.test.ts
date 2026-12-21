import { describe, expect, it } from "vitest";

import { conditionWords, describeRule, type Rule } from "./rules";

// the six rules of a conversation config, in its order
const RULES: Rule[] = [
  {
    id: "bot_error",
    outcome: "errored",
    when: {
      any: [
        { field: "http_status", op: "gte", value: 500 },
        { field: "timeout", op: "eq", value: true },
      ],
    },
  },
  { id: "repeated", outcome: "looped", when: { field: "loop_score", op: "gte", value: 0.85 } },
  {
    id: "unanswered",
    outcome: "no_answer",
    when: {
      any: [
        { field: "abandoned", op: "eq", value: true },
        { field: "idle_closed", op: "eq", value: true },
      ],
    },
  },
  {
    id: "misrouted",
    outcome: "transferred_wrong",
    when: { field: "misrouted", op: "eq", value: true },
  },
  {
    id: "agent_resolved",
    outcome: "resolved_by_agent",
    when: {
      all: [
        { field: "escalated", op: "eq", value: true },
        { field: "resolved", op: "eq", value: true },
      ],
    },
  },
  {
    id: "bot_answered",
    outcome: "success",
    when: { field: "response_text", op: "exists" },
    verify_with_ml: true,
  },
];

const CANONICAL = { transferred_wrong: "wrong", resolved_by_agent: "success" };

describe("rules in words", () => {
  it("words the six conversation rules as the design does", () => {
    const got = RULES.map((r) => describeRule(r, {}, CANONICAL, true));
    expect(got.map((w) => w.when)).toEqual([
      "A server error, code 500 or more, or a time out",
      "The customer asks the same thing again",
      "Abandoned, or closed after going quiet",
      "Sent to the wrong team",
      "Escalated, and a person resolved it",
      "The bot replied",
    ]);
    expect(got.map((w) => w.outcome)).toEqual([
      "errored",
      "looped",
      "no_answer",
      "wrong",
      "success",
      "success",
    ]);
    expect(got[1]!.detail).toBe("similarity 0.85 or more");
    expect(got[3]!.custom).toBe("transferred wrong");
    expect(got[4]!.custom).toBe("resolved by agent");
    expect(got[5]!.detail).toBe("checked by the classifier, and the judge when unsure");
    expect(describeRule(RULES[5]!, {}, CANONICAL, false).detail).toBe("checked by the classifier");
  });

  it("words any other field from its name, its operator and its value", () => {
    expect(conditionWords({ field: "lamp_hours", op: "gte", value: 12 })).toBe(
      "Lamp hours is at least 12",
    );
    expect(
      conditionWords(
        {
          all: [
            { field: "step", op: "in", value: ["queue_a", "queue_b"] },
            { not: { field: "lit", op: "eq", value: true } },
          ],
        },
        { queue_a: "Queue A" },
      ),
    ).toBe("Step is one of queue A, queue b, and not lit is true");
    expect(conditionWords({ field: "note", op: "exists" })).toBe("Note is present");
  });
});
