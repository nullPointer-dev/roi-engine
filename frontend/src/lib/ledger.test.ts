import { describe, expect, it } from "vitest";

import { at, bandRange, barHeight, barOf, pathFor, scaleOf, waterfall } from "./ledger";

describe("the decided-by path", () => {
  it("maps every method and status to its nodes and label", () => {
    expect(pathFor("rule", "final")).toEqual({ nodes: ["is-dec", "", "", ""], label: "Rule" });
    expect(pathFor("ml", "final")).toEqual({
      nodes: ["is-done", "is-dec", "", ""],
      label: "Classifier",
    });
    expect(pathFor("judge", "final")).toEqual({
      nodes: ["is-done", "is-done", "is-dec", ""],
      label: "Judge",
    });
    expect(pathFor("human", "final")).toEqual({
      nodes: ["is-done", "is-done", "is-done", "is-dec"],
      label: "Person",
    });
    expect(pathFor("judge", "needs_review")).toEqual({
      nodes: ["is-done", "is-done", "is-done", "is-wait"],
      label: "Needs a person",
    });
    expect(pathFor("ml", "needs_review")).toEqual({
      nodes: ["is-done", "is-done", "is-wait", ""],
      label: "Needs the judge",
    });
  });
});

describe("a row's bar", () => {
  const s = scaleOf([
    { outcome_value: 62, net_value: 58.4 },
    { outcome_value: -90, net_value: -98.5 },
  ]);

  it("shares one scale with zero on it, and clamps what lies outside", () => {
    expect(s).toEqual({ lo: -98.5, hi: 62 });
    expect(at(0, s)).toBeCloseTo((98.5 / 160.5) * 100);
    expect(at(1000, s)).toBe(100);
    expect(at(-1000, s)).toBe(0);
  });

  it("draws a value from zero, the cost from net to value, and the tick at net", () => {
    const b = barOf(62, 58.4, s);
    expect(b.gCls).toBe("is-val");
    expect(b.gLeft).toBeCloseTo(b.zero);
    expect(b.gLeft + b.gWidth).toBeCloseTo(at(62, s));
    expect(b.cLeft).toBeCloseTo(at(58.4, s));
    expect(b.cLeft + b.cWidth).toBeCloseTo(at(62, s));
    expect(b.tick).toBeCloseTo(at(58.4, s));
    const p = barOf(-90, -98.5, s);
    expect(p.gCls).toBe("is-pen");
    expect(p.gLeft + p.gWidth).toBeCloseTo(p.zero); // a penalty runs left from zero
    expect(p.cWidth).toBeGreaterThanOrEqual(0);
  });
});

describe("the waterfall", () => {
  it("ends at net, with no negative widths", () => {
    const w = waterfall(
      40,
      [
        { amount: 0.8, provenance: "measured" },
        { amount: 1.13, provenance: "measured" },
        { amount: 1.3, provenance: "allocated" },
      ],
      36.77,
    );
    expect(w.end).toBeCloseTo(36.77);
    for (const seg of [w.value, ...w.costs, w.net]) expect(seg.width).toBeGreaterThanOrEqual(0);
    expect(w.costs.map((c) => c.measured)).toEqual([true, true, false]);
    expect(w.costs[0]!.from).toBe(40);
  });

  it("puts a penalty and a loss on the same scale", () => {
    const w = waterfall(-90, [{ amount: 8.47, provenance: "measured" }], -98.47);
    expect(w.end).toBeCloseTo(-98.47);
    expect(w.value.left + w.value.width).toBeCloseTo(100); // zero is the right edge
    expect(w.net.left).toBeCloseTo(0);
  });
});

describe("the money strip", () => {
  const fmt = (v: number) =>
    `${v < 0 ? "\u2212" : v > 0 ? "+" : ""}₹${new Intl.NumberFormat("en-IN").format(Math.abs(v))}`;
  it("names a band by its edges, with zero unsigned", () => {
    expect(bandRange(-100, -90, fmt)).toBe("\u2212₹100 to \u2212₹90");
    expect(bandRange(0, 10, fmt)).toBe("₹0 to +₹10");
  });
  it("sizes a bar by its money, at least 2 px when it holds any", () => {
    expect(barHeight(-110263, 10, 110263)).toBe(108);
    expect(barHeight(1, 1, 110263)).toBe(2);
    expect(barHeight(0, 0, 110263)).toBe(0);
  });
});
