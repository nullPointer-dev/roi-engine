import { QueryClient } from "@tanstack/react-query";
import type { RouteObject } from "react-router";

import { ServerGate } from "./components/ServerGate";
import { Shell } from "./components/Shell";
import { AppError } from "./pages/AppError";
import { ComparePage } from "./pages/Compare";
import { ConfigPage } from "./pages/Config";
import { CostsPage } from "./pages/Costs";
import { FlowsPage } from "./pages/Flows";
import { NotFoundPage } from "./pages/NotFound";
import { OverviewPage } from "./pages/Overview";
import { ReviewPage } from "./pages/Review";
import { TransactionsPage } from "./pages/Transactions";

export const routes: RouteObject[] = [
  {
    element: (
      <ServerGate>
        <Shell />
      </ServerGate>
    ),
    errorElement: <AppError />,
    children: [
      { index: true, element: <OverviewPage /> },
      { path: "flows", element: <FlowsPage /> },
      { path: "compare", element: <ComparePage /> },
      { path: "transactions", element: <TransactionsPage /> },
      { path: "costs", element: <CostsPage /> },
      { path: "config", element: <ConfigPage /> },
      { path: "review", element: <ReviewPage /> },
      { path: "*", element: <NotFoundPage /> },
    ],
  },
];

export function makeQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } },
  });
}
