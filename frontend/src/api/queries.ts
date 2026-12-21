/** TanStack Query hooks, one per endpoint the pages read. */
import { keepPreviousData, useQuery } from "@tanstack/react-query";

import { get, type Params, type S } from "./client";

const MINUTE = 60_000;

export function useConfigs() {
  return useQuery({
    queryKey: ["configs"],
    queryFn: ({ signal }) => get<S["ConfigSummary"][]>("/configs", undefined, signal),
    staleTime: MINUTE,
  });
}

export function useDimensions(params: Params, enabled = true) {
  return useQuery({
    queryKey: ["dimensions", params],
    queryFn: ({ signal }) => get<S["DimensionsOut"]>("/dimensions", params, signal),
    staleTime: MINUTE,
    enabled,
  });
}

export function useReconciliation(industry: string | undefined, period?: string) {
  return useQuery({
    queryKey: ["reconciliation", industry, period],
    queryFn: ({ signal }) =>
      get<S["ReconciliationOut"]>("/reconciliation", { industry, period }, signal),
    enabled: Boolean(industry),
  });
}

export function useSummary(params: Params) {
  return useQuery({
    queryKey: ["summary", params],
    queryFn: ({ signal }) => get<S["SummaryOut"]>("/roi/summary", params, signal),
    placeholderData: keepPreviousData,
  });
}

export function useTimeseries(params: Params) {
  return useQuery({
    queryKey: ["timeseries", params],
    queryFn: ({ signal }) => get<S["TimeseriesOut"]>("/roi/timeseries", params, signal),
    placeholderData: keepPreviousData,
  });
}

export function useOutcomes(params: Params) {
  return useQuery({
    queryKey: ["outcomes", params],
    queryFn: ({ signal }) => get<S["OutcomesOut"]>("/roi/outcomes", params, signal),
    placeholderData: keepPreviousData,
  });
}

/** Live judging and the day's free requests left; refreshed every minute. */
export function useJudgeStatus() {
  return useQuery({
    queryKey: ["judge-status"],
    queryFn: ({ signal }) => get<S["JudgeStatusOut"]>("/judge/status", {}, signal),
    refetchInterval: MINUTE,
  });
}

export function useFlows(params: Params) {
  return useQuery({
    queryKey: ["flows", params],
    queryFn: ({ signal }) => get<S["FlowsOut"]>("/roi/flows", params, signal),
    placeholderData: keepPreviousData,
  });
}

export function useHandlingModes(params: Params) {
  return useQuery({
    queryKey: ["handling-modes", params],
    queryFn: ({ signal }) => get<S["HandlingModesOut"]>("/roi/handling-modes", params, signal),
    placeholderData: keepPreviousData,
  });
}

export function useTeams(params: Params) {
  return useQuery({
    queryKey: ["teams", params],
    queryFn: ({ signal }) => get<S["TeamsOut"]>("/roi/teams", params, signal),
  });
}

export function useDataQuality(params: Params, enabled = true) {
  return useQuery({
    queryKey: ["data-quality", params],
    queryFn: ({ signal }) => get<S["DataQualityOut"]>("/data-quality", params, signal),
    enabled,
  });
}

export function useTransactions(params: Params) {
  return useQuery({
    queryKey: ["transactions", params],
    queryFn: ({ signal }) => get<S["TransactionPage"]>("/transactions", params, signal),
    placeholderData: keepPreviousData,
  });
}

export function useBands(params: Params, enabled = true) {
  return useQuery({
    queryKey: ["bands", params],
    queryFn: ({ signal }) => get<S["BandsOut"]>("/transactions/bands", params, signal),
    placeholderData: keepPreviousData,
    enabled,
  });
}

export function useReceipt(id: string | null, tenant: string | undefined) {
  return useQuery({
    queryKey: ["receipt", id, tenant],
    queryFn: ({ signal }) =>
      get<S["Receipt"]>(`/transactions/${encodeURIComponent(id ?? "")}`, { tenant }, signal),
    enabled: Boolean(id),
  });
}

export function useMlMetrics(params: Params) {
  return useQuery({
    queryKey: ["ml-metrics", params],
    queryFn: ({ signal }) => get<S["MlMetricsOut"]>("/ml/metrics", params, signal),
  });
}

export function useReview(params: Params) {
  return useQuery({
    queryKey: ["review", params],
    queryFn: ({ signal }) => get<S["ReviewQueue"]>("/review", params, signal),
    placeholderData: keepPreviousData,
  });
}

export function useWeekly(industry: string | undefined) {
  return useQuery({
    queryKey: ["weekly", industry],
    queryFn: ({ signal }) => get<S["WeeklyOut"] | null>("/insights/weekly", { industry }, signal),
    enabled: Boolean(industry),
  });
}

export function useInsights(params: Params) {
  return useQuery({
    queryKey: ["insights", params],
    queryFn: ({ signal }) => get<S["InsightsOut"]>("/insights", params, signal),
    staleTime: MINUTE,
  });
}

export function useVersions(industry: string) {
  return useQuery({
    queryKey: ["versions", industry],
    queryFn: ({ signal }) =>
      get<S["VersionInfo"][]>(
        `/configs/${encodeURIComponent(industry)}/versions`,
        undefined,
        signal,
      ),
  });
}

export function useVersion(industry: string, version: number | null | undefined) {
  return useQuery({
    queryKey: ["version", industry, version],
    queryFn: ({ signal }) =>
      get<S["VersionDetail"]>(
        `/configs/${encodeURIComponent(industry)}/${version}`,
        undefined,
        signal,
      ),
    enabled: version != null,
  });
}

export function useDiff(industry: string, a: number | null, b: number | null) {
  return useQuery({
    queryKey: ["diff", industry, a, b],
    queryFn: ({ signal }) =>
      get<S["ConfigDiff"]>(`/configs/${encodeURIComponent(industry)}/diff`, { a, b }, signal),
    enabled: a != null && b != null && a !== b,
  });
}

export function useValueRules(industry: string, params: Params) {
  return useQuery({
    queryKey: ["value-rules", industry, params],
    queryFn: ({ signal }) =>
      get<S["ValueRuleUsage"][]>(
        `/configs/${encodeURIComponent(industry)}/value-rules`,
        params,
        signal,
      ),
  });
}

export function useDrivers(params: Params) {
  return useQuery({
    queryKey: ["drivers", params],
    queryFn: ({ signal }) => get<S["DriversOut"]>("/roi/drivers", params, signal),
  });
}
