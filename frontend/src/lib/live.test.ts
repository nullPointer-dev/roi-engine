import { describe, expect, it } from "vitest";

import { LATEST, liveRoi, monthIn, OFF, reduce, streamUrl, type LiveTxn } from "./live";

function txn(id: string, cost: number, net: number): LiveTxn {
  return {
    transaction_id: id,
    industry: "alpha_ops",
    ts: "2026-12-18T09:00:00+00:00",
    outcome: "success",
    custom_label: null,
    status: "final",
    method: "rule",
    cost_to_serve: cost,
    net_value: net,
    roi: cost ? net / cost : null,
    currency: "INR",
  };
}

describe("live", () => {
  it("adds up the session's transactions, newest first, keeping a few", () => {
    let s = reduce(OFF, { type: "reset", status: "connecting" });
    for (let i = 0; i < LATEST + 2; i++) s = reduce(s, { type: "txn", txn: txn(`t${i}`, 10, 5) });
    expect(s.count).toBe(LATEST + 2);
    expect(s.cost).toBe(70);
    expect(s.net).toBe(35);
    expect(s.status).toBe("open");
    expect(s.latest).toHaveLength(LATEST);
    expect(s.latest[0]!.transaction_id).toBe(`t${LATEST + 1}`);
    // ROI is net return over cost to serve, a ratio of sums
    expect(liveRoi(s)).toBe(0.5);
    // a repeat of a transaction already shown is not counted twice
    expect(reduce(s, { type: "txn", txn: txn(`t${LATEST + 1}`, 10, 5) }).count).toBe(LATEST + 2);
    // a new industry starts a new session
    expect(reduce(s, { type: "reset", status: "connecting" }).count).toBe(0);
    expect(liveRoi(OFF)).toBeNull();
  });

  it("applies an update when the judge decides a session transaction", () => {
    let s = reduce(OFF, { type: "txn", txn: { ...txn("a", 10, -15), status: "needs_review" } });
    s = reduce(s, { type: "txn", txn: txn("b", 10, 5) });
    const judged = { ...txn("a", 10.01, 4.99), method: "judge", status: "final" };
    s = reduce(s, { type: "update", txn: judged });
    expect(s.count).toBe(2); // an update is not a new transaction
    expect(s.net).toBeCloseTo(9.99);
    expect(s.cost).toBeCloseTo(20.01);
    expect(s.latest.find((t) => t.transaction_id === "a")?.method).toBe("judge");
    // another session's transaction is ignored
    expect(reduce(s, { type: "update", txn: txn("zz", 1, 1) })).toBe(s);
  });

  it("opens the stream for the industry and dates live months in the config's timezone", () => {
    expect(streamUrl("alpha ops")).toBe("/api/stream?industry=alpha%20ops");
    const late = new Date("2026-11-30T20:00:00Z"); // already 1 December in Kolkata
    expect(monthIn("Asia/Kolkata", late)).toBe("2026-12");
    expect(monthIn("UTC", late)).toBe("2026-11");
  });
});
