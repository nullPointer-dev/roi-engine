import { describe, expect, it } from "vitest";

import type { S } from "../api/client";
import { formulaWords, priceBoard, ruleName, sliderRange } from "./prices";

function rule(over: Partial<S["ValueRuleUsage"]>): S["ValueRuleUsage"] {
  return {
    id: "r",
    type: "*",
    outcome: "success",
    channel: null,
    journey: null,
    modality: null,
    value: 1,
    constant: true,
    count: 0,
    total: 0,
    ...over,
  };
}

const OUTCOMES = [
  { label: "success", outcome: "success", custom: false },
  { label: "looped", outcome: "looped", custom: false },
  { label: "by_person", outcome: "success", custom: true },
];

const RULES = [
  rule({ id: "a_ok", type: "type_a", value: 40, count: 100, total: 4000 }),
  rule({
    id: "b_ok",
    type: "type_b",
    value: "basket_value * 0.044",
    constant: false,
    count: 10,
    total: 2000,
  }),
  rule({ id: "a_person", type: "type_a", outcome: "by_person", value: 60, count: 10, total: 600 }),
  rule({ id: "loop", outcome: "looped", value: -90, count: 100, total: -9000 }),
  rule({
    id: "loop_phone",
    outcome: "looped",
    channel: "phone",
    value: -130,
    count: 10,
    total: -1300,
  }),
];

describe("the price board", () => {
  it("lays success prices out by type and column, and the rest under them", () => {
    const b = priceBoard(RULES, ["type_a", "type_b"], OUTCOMES, {});
    expect(b.columns.map((c) => c.label)).toEqual(["Success", "By person"]);
    expect(b.rows.map((r) => [r.label, r.cells.map((c) => c?.id ?? null)])).toEqual([
      ["Type a", ["a_ok", "a_person"]],
      ["Type b", ["b_ok", null]], // null renders "no price"
    ]);
    expect(b.others.map((c) => c.short)).toEqual(["Looped", "Looped on phone"]);
    expect(b.others[0]!.name).toBe("Looped, any type");
    expect(b.rows[1]!.cells[0]!.formula).toBe("4.4% of basket");
  });

  it("sizes each bar by its total against the largest, with the draft's value", () => {
    const b = priceBoard(RULES, ["type_a", "type_b"], OUTCOMES, {});
    const frac = Object.fromEntries(b.chips.map((c) => [c.id, c.frac]));
    expect(frac.loop).toBe(1);
    expect(frac.a_ok).toBeCloseTo(4000 / 9000);
    const d = priceBoard(RULES, ["type_a", "type_b"], OUTCOMES, {}, { loop: -120 });
    const loop = d.chips.find((c) => c.id === "loop")!;
    expect([loop.value, loop.live, loop.changed, loop.total]).toEqual([-120, -90, true, -12000]);
    expect(d.chips.find((c) => c.id === "a_ok")!.frac).toBeCloseTo(4000 / 12000);
  });

  it("names rules and ranges sliders", () => {
    expect(ruleName(rule({ type: "type_a", outcome: "by_person" }))).toBe("Type a, by person");
    expect(formulaWords("0.1 * amount")).toBe("10% of amount");
    expect(formulaWords("a + b")).toBe("a + b");
    expect(sliderRange(-90)).toEqual({ min: -225, max: -45, step: 5 });
    expect(sliderRange(40)).toEqual({ min: 20, max: 80, step: 5 });
    expect(sliderRange(0)).toBeNull();
  });
});
