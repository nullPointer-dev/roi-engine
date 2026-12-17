import { describe, expect, it } from "vitest";

import { MINUS } from "./format";
import { changePhrase, trendHeadline } from "./headlines";

const INR = { currency: "INR", locale: "en-IN" };

describe("headlines", () => {
  it("names a bucket that sits far below the rest", () => {
    const points = [
      { bucket: "2026-11-21", net: 5000 },
      { bucket: "2026-11-22", net: -658.45 },
      { bucket: "2026-11-23", net: 5200 },
      { bucket: "2026-11-24", net: 4800 },
    ];
    const h = trendHeadline(points, INR, "day");
    expect(h.title).toBe(`Net return turned negative, to ${MINUS}₹658 on 22 November`);
    expect(h.low).toBe(1);
  });

  it("gives the average when nothing stands out", () => {
    const points = [
      { bucket: "2026-11-02", net: 5000 },
      { bucket: "2026-11-09", net: 5100 },
      { bucket: "2026-11-16", net: 4900 },
    ];
    expect(trendHeadline(points, INR, "week")).toMatchObject({
      title: "Net return averaged ₹5K a week",
      low: null,
    });
    expect(trendHeadline([], INR, "day").title).toBe("No net return in this period");
  });

  it("compares with the previous period in words", () => {
    expect(changePhrase(82, 100, "en-IN", "October")).toBe("Down 18.0% on October");
    expect(changePhrase(120, 100, "en-IN", "October")).toBe("Up 20.0% on October");
    expect(changePhrase(-50, -100, "en-IN", "October")).toBe("Up 50.0% on October");
    expect(changePhrase(1, null, "en-IN", "October")).toBeNull();
  });
});
