/** Bills for POST /actuals, parsed from a CSV with a header row or a JSON list. */

export type Bill = {
  industry: string;
  period: string;
  pool: string;
  amount: number;
  currency?: string | null;
  capacity_units?: number | null;
};

/** Parse bills from CSV (pool,amount[,currency][,capacity_units][,period]) or JSON. */
export function parseBills(text: string, industry: string, period: string): Bill[] {
  const trimmed = text.trim();
  if (!trimmed) throw new Error("The file is empty.");
  const rows: Record<string, unknown>[] = trimmed.startsWith("[")
    ? (JSON.parse(trimmed) as Record<string, unknown>[])
    : csv(trimmed);
  return rows.map((r, i) => {
    const amount = Number(r.amount);
    if (!r.pool || !Number.isFinite(amount)) {
      throw new Error(`Row ${i + 1} needs a pool and a numeric amount.`);
    }
    const capacity =
      r.capacity_units === undefined || r.capacity_units === "" ? null : Number(r.capacity_units);
    return {
      industry,
      period: r.period ? String(r.period) : period,
      pool: String(r.pool),
      amount,
      currency: r.currency ? String(r.currency) : null,
      capacity_units: capacity,
    };
  });
}

function csv(text: string): Record<string, string>[] {
  const [head, ...lines] = text.split(/\r?\n/).filter((l) => l.trim());
  const keys = (head ?? "").split(",").map((k) => k.trim());
  if (!keys.includes("pool") || !keys.includes("amount")) {
    throw new Error("The CSV needs a header row with at least pool and amount.");
  }
  return lines.map((line) => {
    const cells = line.split(",").map((c) => c.trim());
    return Object.fromEntries(keys.map((k, i) => [k, cells[i] ?? ""]));
  });
}
