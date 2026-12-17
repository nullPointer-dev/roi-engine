import { describe, expect, it } from "vitest";

import type { S } from "../api/client";
import { type Cell, heat, outcomeHeadline, pivotHeadline } from "./compare";

const name = (_: string, v: string | null) => v ?? "None";
const fmt = (v: number) => v.toFixed(1);

describe("pivot headline", () => {
  it("names a row that loses on every column", () => {
    const cells: Cell[] = [
      { row: "A", col: "x", value: -2 },
      { row: "A", col: "y", value: -1 },
      { row: "B", col: "x", value: 5 },
      { row: "B", col: "y", value: -9 },
    ];
    expect(pivotHeadline(cells, "journey", "channel", "net_per_transaction", name, fmt)).toBe(
      "A loses money on every channel",
    );
  });

  it("otherwise names the worst cell, or the best when nothing loses", () => {
    const mixed: Cell[] = [
      { row: "A", col: "x", value: 2 },
      { row: "A", col: "y", value: -3 },
      { row: "B", col: "x", value: 5 },
      { row: "B", col: "y", value: 1 },
    ];
    expect(pivotHeadline(mixed, "journey", "channel", "roi", name, fmt)).toBe(
      "A on y loses the most, -3.0",
    );
    const gains = mixed.map((c) => ({ ...c, value: Math.abs(c.value ?? 0) }));
    expect(pivotHeadline(gains, "team", "week", "net", name, fmt)).toBe(
      "Every cell makes money; B on x makes the most across weeks",
    );
    expect(pivotHeadline(gains, "team", "week", "cost_per_success", name, fmt)).toBe(
      "B on x costs the most per success, 5.0",
    );
  });

  it("buckets heat around zero", () => {
    expect(heat(-9, 10)).toBe("h-n3");
    expect(heat(0.4, 10)).toBe("h-z");
    expect(heat(4, 10)).toBe("h-p2");
    expect(heat(null, 10)).toBe("");
  });
});

describe("outcome headline", () => {
  const row = (outcome: string, avg_net: number, net_multiple: number | null) =>
    ({ outcome, avg_net, net_multiple }) as S["OutcomeEconomicsRow"];

  it("names the costliest outcome against the baseline", () => {
    const rows = [
      row("success", 38, null),
      row("looped", -123.4, 3.2),
      row("wrong", -67, 1.8),
      row("errored", -38.6, 1),
    ];
    expect(outcomeHeadline(rows, "errored", "en-IN")).toBe(
      "A loop costs 3.2 times an error, so fix loops first",
    );
    expect(outcomeHeadline([row("success", 1, null)], "no_answer", "en-IN")).toBe(
      "How each outcome compares with an unanswered request",
    );
  });
});
