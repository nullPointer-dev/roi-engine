import { describe, expect, it } from "vitest";

import { flows } from "../test/fixtures";
import { flowLinks, flowTitle, leaks, linkFilters, sizeOf, tooltip } from "./flows";

const INR = { currency: "INR", locale: "en-IN" };
const labels = { journey_a: "Journey A" };
const name = (o: string) => o;

describe("flows", () => {
  const rows = flows().rows;
  const links = flowLinks(rows);

  it("sums channel to journey over outcomes, and journey to outcome over channels", () => {
    const webA = links.find(
      (l) => l.stage === 0 && l.source === "web" && l.target === "journey_a",
    )!;
    expect(webA.agg.count).toBe(160);
    expect(webA.agg.cost).toBe(14000);
    expect(webA.agg.provisional).toBe(15);
    const aLooped = links.find(
      (l) => l.stage === 1 && l.source === "journey_a" && l.target === "looped",
    )!;
    expect(aLooped.agg.net).toBe(-20000);
    // both stages carry every transaction once
    const total = (s: 0 | 1) =>
      links.filter((l) => l.stage === s).reduce((a, l) => a + l.agg.count, 0);
    expect(total(0)).toBe(225);
    expect(total(1)).toBe(225);
  });

  it("sizes links by cost, by the size of net return, or by transactions", () => {
    const aLooped = links.find((l) => l.stage === 1 && l.target === "looped")!;
    expect(sizeOf(aLooped.agg, "cost")).toBe(8000);
    expect(sizeOf(aLooped.agg, "net")).toBe(20000);
    expect(sizeOf(aLooped.agg, "count")).toBe(40);
  });

  it("ranks the leaks by net loss, worst first, losses only", () => {
    const l = leaks(rows);
    expect(l.map((x) => `${x.journey}:${x.outcome}`)).toEqual([
      "journey_a:looped",
      "journey_a:wrong",
      "journey_b:no_answer",
    ]);
    expect(l[0]!.agg.provisional).toBe(6);
  });

  it("titles the chart from the data in each mode", () => {
    expect(flowTitle(links, "cost", INR, labels)).toBe(
      "Journey A sends ₹8K of cost straight into loops",
    );
    expect(flowTitle(links, "count", INR, labels)).toBe(
      "Journey A sends 40 transactions straight into loops",
    );
    expect(flowTitle(links, "net", INR, labels)).toBe("Journey A ending in loops loses ₹20K net");
  });

  it("says in the tooltip how many of a link's transactions are provisional", () => {
    const aLooped = links.find((l) => l.stage === 1 && l.target === "looped")!;
    expect(tooltip(aLooped, "net", INR, labels, name)).toBe(
      "Journey A to looped: −₹20,000.00. 6 of 40 transactions are provisional, waiting for the judge or a person.",
    );
    const bOk = links.find(
      (l) => l.stage === 1 && l.source === "journey_b" && l.target === "success",
    )!;
    expect(tooltip(bOk, "cost", INR, labels, name)).toContain("50 transactions, none waiting");
  });

  it("opens Transactions with the link's own filters", () => {
    const first = links.find((l) => l.stage === 0)!;
    expect(linkFilters(first)).toEqual({ channel: "web", journey: "journey_a" });
    const open = { stage: 1 as const, source: "journey_b", target: "open", agg: first.agg };
    expect(linkFilters(open)).toEqual({ journey: "journey_b", status: "open" });
  });
});
