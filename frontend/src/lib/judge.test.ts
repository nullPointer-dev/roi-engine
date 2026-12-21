import { describe, expect, it } from "vitest";

import { provenance } from "./judge";

describe("the judge's provenance", () => {
  it("names a batch answer by its day, and a live one by its time and latency", () => {
    const model = "vendor/judge:free";
    expect(
      provenance(
        { model, at: "2026-12-20", live: false, latency_s: null },
        "en-IN",
        "Asia/Kolkata",
      ),
    ).toBe("Judged in the 20 Dec batch by vendor/judge:free.");
    expect(
      provenance(
        { model, at: "2026-12-22T08:32:10+00:00", live: true, latency_s: 3.42 },
        "en-IN",
        "Asia/Kolkata",
      ),
    ).toBe("Judged live on 22 Dec at 14:02 by vendor/judge:free in 3.4 s.");
  });
});
