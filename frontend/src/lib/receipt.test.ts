import { describe, expect, it } from "vitest";

import { evidenceText, unitOf, unitsText } from "./receipt";

const INR = { currency: "INR", locale: "en-IN" };

describe("receipt words", () => {
  it("writes the value it had against the rule's", () => {
    expect(
      evidenceText(
        { field: "loop_score", op: "gte", value: 0.85, actual: 0.9134, held: true },
        "en-IN",
      ),
    ).toBe("loop_score 0.91 ≥ 0.85");
    expect(
      evidenceText(
        { field: "http_status", op: "gte", value: 500, actual: 503, held: true },
        "en-IN",
      ),
    ).toBe("http_status 503 ≥ 500");
    expect(
      evidenceText({ field: "reply", op: "exists", value: null, actual: "x", held: true }, "en-IN"),
    ).toBe("reply is present");
  });

  it("names units from the signal and shows the rate", () => {
    expect(unitOf("l1_minutes")).toBe("min");
    expect(unitOf("compute_ms")).toBe("ms");
    expect(unitOf("tokens_in")).toBe("tokens");
    expect(unitOf("lit")).toBe("lit");
    expect(unitsText(4.3, 13.48, "l1_minutes", INR)).toBe("4.3 min × ₹13.48");
    expect(unitsText(136949, 0.00000015, "tokens", { currency: "USD", locale: "en-US" })).toBe(
      "136,949 tokens at $0.15 per million",
    );
  });
});
