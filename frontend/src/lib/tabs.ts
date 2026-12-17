/** The pages built so far. Flows and Config join in later steps. */
export const TABS = [
  { path: "/", label: "Overview" },
  { path: "/compare", label: "Compare" },
  { path: "/transactions", label: "Transactions" },
  { path: "/costs", label: "Costs" },
  { path: "/review", label: "Review" },
] as const;
