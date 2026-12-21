import { describe, expect, it } from "vitest";

import { mlMetrics } from "../test/fixtures";
import { funnel, hardest, MIN_SUPPORT, ribbons } from "./review";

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

describe("the funnel and the ribbons", () => {
  it("counts who settled each outcome", () => {
    const f = funnel(
      { decided_by: { rule: 864, ml: 80, judge: 49, human: 7 }, waiting: { ml: 30 } },
      { total: 3, judge_disagreed: 1 },
    );
    expect(f).toEqual({
      total: 1000,
      rule: 864,
      toClassifier: 136,
      classifier: 50, // ml less the band still waiting
      unsure: 79, // the band waiting plus what the judge read
      judgeRead: 49,
      judgeSettled: 48, // what it read less what it disputed
      human: 7,
    });
  });

  it("splits each outcome's row into right and missed, and marks the lowest recall", () => {
    const zero = { success: 0, wrong: 0, looped: 0, errored: 0, no_answer: 0 };
    const r = ribbons({
      confusion: {
        success: { ...zero, success: 90, wrong: 10 },
        wrong: { ...zero, success: 6, wrong: 4 },
        looped: zero,
      },
      per_class: {
        success: { precision: 1, recall: 0.9, f1: 1, support: 100 },
        wrong: { precision: 1, recall: 0.4, f1: 1, support: 10 },
      },
    });
    expect(r.map((x) => [x.outcome, x.ok, x.miss, x.lowest])).toEqual([
      ["success", 90, 10, false],
      ["wrong", 4, 6, true],
    ]);
  });
});
