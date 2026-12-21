import { describe, expect, it } from "vitest";

import {
  amount,
  count,
  MINUS,
  money,
  percent,
  proportion,
  scaleFor,
  times,
  unitName,
} from "./format";

const INR = { currency: "INR", locale: "en-IN" };
const USD = { currency: "USD", locale: "en-US" };

describe("money", () => {
  it("uses the locale's own units from 100,000: lakh in en-IN, millions in en-US", () => {
    expect(money(1891000, INR)).toBe("₹18.91L");
    expect(money(160000, INR)).toBe("₹1.60L"); // two decimals, so it lines up with ₹1.54L
    expect(money(1891000, USD)).toBe("$1.89M");
    expect(money(46000, INR)).toBe("₹46,000.00"); // below 100,000: plain units
    expect(money(-110.23, USD)).toBe(`${MINUS}$110.23`); // never "−$0.11K"
    expect(money(1, USD)).toBe("$1.00");
  });

  it("writes negatives with a minus sign, never a hyphen", () => {
    expect(money(-158.48, INR)).toBe(`${MINUS}₹158.48`);
    expect(money(-571000, INR)).toBe(`${MINUS}₹5.71L`);
    expect(money(-5, USD)).not.toContain("-");
  });

  it("signs gains when asked, for tables of net figures", () => {
    expect(money(35.8, INR, { sign: true })).toBe("+₹35.80");
    expect(money(0, INR, { sign: true })).toBe("₹0.00");
  });

  it("keeps one unit across a set, so a column compares like with like", () => {
    const scale = scaleFor([1891000, 54000], "en-IN");
    expect(scale).toEqual({ divisor: 100000, suffix: "L" });
    expect(money(54000, INR, { scale })).toBe("₹0.54L");
    expect(amount(310000, "en-IN", scale)).toBe("3.10");
    expect(unitName(scale, INR)).toBe("₹ lakh");
    expect(unitName(scaleFor([731000], "en-US"), USD)).toBe("$ thousands");
    expect(unitName(scaleFor([7310], "en-US"), USD)).toBe("$");
  });

  it("has no unit below a thousand and returns nothing for no value", () => {
    expect(scaleFor([99_999, -12], "en-IN").suffix).toBe("");
    expect(money(null, INR)).toBe("");
    expect(money(Number.NaN, INR)).toBe("");
  });
});

describe("percent and counts", () => {
  it("shows ROI as a percentage", () => {
    expect(percent(1.06, "en-IN")).toBe("106%");
    expect(percent(-4.12, "en-IN")).toBe(`${MINUS}412%`);
    expect(percent(10.18, "en-US", { sign: true })).toBe("+1,018%");
    expect(percent(null, "en-US")).toBe("");
  });

  it("groups counts by locale and writes multiples", () => {
    expect(count(48210, "en-US")).toBe("48,210");
    expect(count(4821000, "en-IN")).toBe("48,21,000");
    expect(times(3.2, "en-IN")).toBe("3.2×");
  });
});

describe("proportion", () => {
  it("prints one decimal, and 100% only when it is n of n", () => {
    expect(proportion(0.988, "en-IN")).toBe("98.8%");
    expect(proportion(0.9984, "en-IN")).toBe("99.8%");
    expect(proportion(0.9996, "en-IN")).toBe(">99.9%"); // never rounded up to 100%
    expect(proportion(1, "en-IN")).toBe("100%");
    expect(proportion(0.0003, "en-IN")).toBe("<0.1%");
    expect(proportion(0, "en-IN")).toBe("0%");
    expect(proportion(null, "en-IN")).toBe("");
  });
});

describe("empty dimensions", () => {
  it("read as not set, never None", async () => {
    const { label } = await import("./labels");
    const { valueLabel } = await import("./compare");
    expect(label(null)).toBe("Not set");
    expect(label("")).toBe("Not set");
    expect(valueLabel("team", null, {}, "en-IN")).toBe("Not set");
  });
});

describe("labels in running text", () => {
  it("lower the first letter unless the word has its own capitals", async () => {
    const { inline } = await import("./labels");
    expect(inline("App chat")).toBe("app chat");
    expect(inline("LLM input tokens")).toBe("LLM input tokens");
    expect(inline("WhatsApp")).toBe("WhatsApp");
  });
});
