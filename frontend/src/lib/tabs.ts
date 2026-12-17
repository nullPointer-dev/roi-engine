/** The pages built so far. Flows, Config and Review join in later phases. */
export const TABS = [
  { path: "/", label: "Overview" },
  { path: "/compare", label: "Compare" },
  { path: "/transactions", label: "Transactions" },
  { path: "/costs", label: "Costs" },
] as const;
