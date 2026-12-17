import { describe, expect, it } from "vitest";

import { editValue, fastPath, parseDiff } from "./config";

describe("config helpers", () => {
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
