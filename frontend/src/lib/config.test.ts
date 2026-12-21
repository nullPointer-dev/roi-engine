import { describe, expect, it } from "vitest";

import { editValue, editValues, fastPath, fastPathMany, parseDiff } from "./config";

describe("config helpers", () => {
  it("moves several constants at once by the sum of their single moves", () => {
    const t = { net: 168452, cost: 166676, penalties: -209325 };
    const loop = { count: 1492, value: -90, to: -120 };
    const ok = { count: 1064, value: 40, to: 50 };
    const many = fastPathMany(t, [loop, ok]);
    const one = fastPath(t, loop, loop.to);
    const two = fastPath(t, ok, ok.to);
    expect(many.delta).toBe(one.delta + two.delta);
    expect(many.net).toBe(t.net + one.delta + two.delta);
    expect(many.penalties).toBe(one.penalties); // a value above zero is no penalty
    expect(many.repriced).toBe(1492 + 1064);
    expect(fastPathMany(t, [{ ...loop, to: -90 }])).toMatchObject({ delta: 0, repriced: 0 });
    const yaml = "version: 5\n  - {id: loop, value: -90}\n  - {id: ok, value: 40}\n";
    expect(editValues(yaml, { loop: -120, ok: 50 }, 6)).toBe(
      "version: 6\n  - {id: loop, value: -120}\n  - {id: ok, value: 50}\n",
    );
  });

  it("moves net return by count x change and nothing else", () => {
    const t = { net: 678000, cost: 642000, penalties: -571000 };
    const out = fastPath(t, { count: 3607, value: -90 }, -120);
    expect(out.delta).toBe(-108210);
    expect(out.net).toBe(569790);
    expect(out.penalties).toBe(-679210);
    expect(out.roi).toBeCloseTo(569790 / 642000);
  });

  it("edits one rule's constant and the version, and refuses what it cannot find", () => {
    const yaml =
      "version: 5\nvalue_rules:\n  - {id: loop, outcome: looped, value: -90}\n  - {id: loop_voice, outcome: looped, channel: voice, value: -130}\n";
    const next = editValue(yaml, "loop", -120, 6);
    expect(next).toContain("version: 6");
    expect(next).toContain("{id: loop, outcome: looped, value: -120}");
    expect(next).toContain("value: -130}"); // loop_voice untouched
    expect(editValue(yaml, "missing", 1, 6)).toBeNull();
  });

  it("reads a unified diff with the new file's line numbers", () => {
    const lines = parseDiff(
      "--- a\n+++ b\n@@ -1,2 +1,2 @@\n-version: 3\n+version: 4\n extends: []\n@@ -20,1 +20,1 @@\n-  - {value: -90}\n+  - {value: -120}",
    );
    expect(lines.map((l) => [l.kind, l.n])).toEqual([
      ["del", 1],
      ["add", 1],
      ["same", 2],
      ["skip", null],
      ["del", 20],
      ["add", 20],
    ]);
  });
});
