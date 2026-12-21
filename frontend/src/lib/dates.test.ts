import { describe, expect, it } from "vitest";

import {
  bucketLabel,
  instantLabel,
  monthLabel,
  monthRange,
  previousMonth,
  previousWindow,
  rangeLabel,
} from "./dates";

describe("dates", () => {
  it("turns a month into the API's from and to", () => {
    expect(monthRange("2026-11")).toEqual({ from: "2026-11-01", to: "2026-11-30" });
    expect(monthRange("2028-02")).toEqual({ from: "2028-02-01", to: "2028-02-29" });
    expect(previousMonth("2027-01")).toBe("2026-12");
  });

  it("labels periods in the locale", () => {
    expect(monthLabel("2026-11", "en-IN")).toBe("November 2026");
    expect(rangeLabel("2026-11-01", "2026-11-30", "en-IN")).toBe("1 to 30 November 2026");
    expect(rangeLabel("2026-11-01", "2026-11-30", "en-US")).toBe("November 1 to 30, 2026");
    expect(rangeLabel("2026-10-03", "2026-11-30", "en-US")).toBe("October 3 to November 30, 2026");
    expect(rangeLabel("2026-11-01", "2026-11-15", "en-IN", { year: false })).toBe(
      "1 to 15 November",
    );
  });

  it("names the window a period is compared with, as the API picks it", () => {
    const dec = { from: "2026-12-01", to: "2026-12-15" };
    expect(previousWindow("2026-12", dec, "en-IN")).toBe("1 to 15 November");
    expect(previousWindow("2026-12", dec, "en-US")).toBe("November 1 to 15");
    const nov = { from: "2026-11-01", to: "2026-11-30" };
    expect(previousWindow("2026-11", nov, "en-IN")).toBe("October");
    // to the 31st of a month whose month before has 30 days: the whole month before
    expect(previousWindow("2026-12", { from: "2026-12-01", to: "2026-12-30" }, "en-IN")).toBe(
      "November",
    );
    expect(bucketLabel("2026-11-22", "en-IN")).toBe("22 Nov");
  });

  it("shows an instant in the industry's timezone", () => {
    expect(instantLabel("2026-11-30T13:12:00Z", "en-IN", "Asia/Kolkata")).toBe(
      "30 November 2026 at 18:42",
    );
  });
});
