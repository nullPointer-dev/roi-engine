import { describe, expect, it } from "vitest";

import { mlMetrics } from "../test/fixtures";
import { hardest, MIN_SUPPORT } from "./review";

describe("hardest outcome", () => {
  it("is the lowest F1 among outcomes with enough examples to judge", () => {
    const e = mlMetrics().evaluation!;
    expect(hardest(e)).toBe("wrong"); // F1 0.81, the lowest with 30 or more examples
  });

  it("ignores outcomes with too few examples, however low their F1", () => {
    const e = mlMetrics().evaluation!;
    const few = {
      ...e,
      per_class: {
        ...e.per_class,
        errored: { precision: 0.2, recall: 0.2, f1: 0.2, support: MIN_SUPPORT - 1 },
      },
    };
    expect(hardest(few)).toBe("wrong");
    const none = {
      ...e,
      per_class: Object.fromEntries(
        Object.entries(e.per_class).map(([k, v]) => [k, { ...v, support: 5 }]),
      ),
    };
    expect(hardest(none)).toBeNull();
  });
});
