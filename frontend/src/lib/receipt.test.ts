import { describe, expect, it } from "vitest";

import { unitOf, unitsText } from "./receipt";

const INR = { currency: "INR", locale: "en-IN" };

describe("receipt words", () => {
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
