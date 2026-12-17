import { describe, expect, it } from "vitest";

import { MINUS } from "./format";
import {
  changePhrase,
  comparedWith,
  comparePhrase,
  shareWords,
  trendHeadline,
  weekDays,
} from "./headlines";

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

  it("leaves partial weeks out of the low point and the average", () => {
    const points = [
      { bucket: "2026-10-26", net: 300, days: 1, of: 7 }, // only 1 November
      { bucket: "2026-11-02", net: 5000, days: 7, of: 7 },
      { bucket: "2026-11-09", net: 5100, days: 7, of: 7 },
      { bucket: "2026-11-16", net: 4900, days: 7, of: 7 },
      { bucket: "2026-11-30", net: 600, days: 1, of: 7 },
    ];
    const h = trendHeadline(points, INR, "week");
    expect(h).toMatchObject({ title: "Net return averaged ₹5K a week", low: null, average: 5000 });
    expect(weekDays("2026-11-30", "2026-11-01", "2026-11-30")).toBe(1);
    expect(weekDays("2026-10-26", "2026-11-01", "2026-11-30")).toBe(1);
    expect(weekDays("2026-11-09", "2026-11-01", "2026-11-30")).toBe(7);
  });

  it("compares with the previous period in words", () => {
    expect(changePhrase(82, 100, "en-IN", "October")).toBe("Down 18.0% on October");
    expect(changePhrase(120, 100, "en-IN", "October")).toBe("Up 20.0% on October");
    expect(changePhrase(-50, -100, "en-IN", "October")).toBe("Up 50.0% on October");
    expect(changePhrase(1, null, "en-IN", "October")).toBeNull();
  });

  it("says a share in words when it is close to a simple fraction", () => {
    expect(shareWords(0.25, "en-IN")).toBe("a quarter");
    expect(shareWords(0.255, "en-IN")).toBe("a quarter");
    expect(shareWords(0.5, "en-IN")).toBe("half");
    expect(shareWords(0.21, "en-IN")).toBe("21%");
  });

  it("says when the previous period was re-priced, and gives the as-booked change too", () => {
    const repriced = { version: 5, repriced: true };
    expect(comparedWith("October", repriced)).toBe("October at v5 prices");
    expect(comparedWith("October", { version: 5, repriced: false })).toBe("October");
    expect(comparePhrase(98, 100, 20, "en-IN", "October", repriced)).toBe(
      "Down 2.0% on October at v5 prices; up 390.0% as booked",
    );
    expect(comparePhrase(100, 100, 50, "en-IN", "October", repriced)).toBe(
      "Level with October at v5 prices; up 100.0% as booked",
    );
    // booked at the same version: one change, no basis to name
    expect(comparePhrase(120, 100, 100, "en-IN", "October", { version: 5, repriced: false })).toBe(
      "Up 20.0% on October",
    );
    expect(comparePhrase(1, null, 5, "en-IN", "October", repriced)).toBeNull();
  });
});
