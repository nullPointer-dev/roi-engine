import { describe, expect, it } from "vitest";

import { parseBills } from "./bills";

describe("parseBills", () => {
  it("reads a CSV with a header, defaulting the period", () => {
    const bills = parseBills(
      "pool,amount,currency,capacity_units\nteam_l1_payroll,310000,INR,36900\nmodel_invoice,1200,USD,\n",
      "alpha_ops",
      "2026-11",
    );
    expect(bills).toEqual([
      {
        industry: "alpha_ops",
        period: "2026-11",
        pool: "team_l1_payroll",
        amount: 310000,
        currency: "INR",
        capacity_units: 36900,
      },
      {
        industry: "alpha_ops",
        period: "2026-11",
        pool: "model_invoice",
        amount: 1200,
        currency: "USD",
        capacity_units: null,
      },
    ]);
  });

  it("reads JSON and keeps an explicit period", () => {
    const [bill] = parseBills(
      '[{"pool": "p", "amount": 5, "period": "2026-10"}]',
      "alpha_ops",
      "2026-11",
    );
    expect(bill).toMatchObject({ pool: "p", amount: 5, period: "2026-10", currency: null });
  });

  it("explains what is wrong", () => {
    expect(() => parseBills("", "a", "2026-11")).toThrow("The file is empty.");
    expect(() => parseBills("name,total\nx,1", "a", "2026-11")).toThrow(/pool and amount/);
    expect(() => parseBills("pool,amount\nx,lots", "a", "2026-11")).toThrow(
      "Row 1 needs a pool and a numeric amount.",
    );
  });
});
