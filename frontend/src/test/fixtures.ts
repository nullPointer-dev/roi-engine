/**
 * API responses for tests, typed by the generated schema. Names are made up on
 * purpose: the UI must work for any industry a config describes.
 */
import { http, HttpResponse } from "msw";

import type { S } from "../api/client";

export const API = "/api";

export function totals(over: Partial<S["TotalsOut"]> = {}): S["TotalsOut"] {
  const t = {
    count: 100,
    infra: 1000,
    labour: 3000,
    value: 9000,
    gains: 12000,
    penalties: -3000,
    waste: 50,
    successes: 80,
    ...over,
  };
  const cost = t.infra + t.labour;
  const net = t.value - cost;
  return {
    ...t,
    cost,
    net,
    roi: cost ? net / cost : null,
    cost_per_success: t.successes ? cost / t.successes : null,
    net_per_transaction: t.count ? net / t.count : null,
    ...over,
  };
}

export function config(over: Partial<S["ConfigSummary"]> = {}): S["ConfigSummary"] {
  return {
    industry: "alpha_ops",
    label: "Alpha ops",
    published: true,
    live_version: 2,
    latest_version: 2,
    has_draft: false,
    currency: "INR",
    locale: "en-IN",
    timezone: "Asia/Kolkata",
    transaction_types: ["type_a", "type_b"],
    channels: ["web", "phone"],
    outcomes: [
      { label: "success", outcome: "success", custom: false },
      { label: "wrong", outcome: "wrong", custom: false },
      { label: "looped", outcome: "looped", custom: false },
      { label: "errored", outcome: "errored", custom: false },
      { label: "no_answer", outcome: "no_answer", custom: false },
    ],
    labels: { journey_a: "Journey A", team_l1: "Team L1" },
    baseline_outcome: "errored",
    team_value_split: "cost_share",
    counts: { transaction_types: 2, outcome_categories: 5, cost_drivers: 3, value_rules: 4 },
    ...over,
  };
}

export function dimensions(over: Partial<S["DimensionsOut"]> = {}): S["DimensionsOut"] {
  return {
    journeys: ["journey_a", "journey_b"],
    channels: ["phone", "web"],
    teams: ["team_l1", "team_ops"],
    primary_teams: ["team_l1", "team_ops"],
    transaction_types: ["type_a", "type_b"],
    modalities: ["chat"],
    handling_modes: ["ai_only", "human_only"],
    outcomes: ["errored", "looped", "success"],
    custom_labels: [],
    weeks: ["2026-11-02", "2026-11-09"],
    months: ["2026-10", "2026-11", "2026-12"],
    config_versions: [2],
    ...over,
  };
}

export function reconciliation(periods: string[] = ["2026-10", "2026-11"]): S["ReconciliationOut"] {
  return {
    industry: "alpha_ops",
    currency: "INR",
    periods: periods.map((period) => ({
      period,
      actual: 5000,
      attributed: 4500,
      idle: 500,
      pools: [
        {
          pool: "team_l1_payroll",
          label: "Team L1 payroll",
          category: "labour",
          method: "capacity",
          driver_signals: ["handle_minutes"],
          actual: 5000,
          attributed: 4500,
          estimated: 0,
          idle: 500,
          coverage: 0.9,
          rate: 8.4,
          driver_units: 535,
          capacity_units: 595,
          trued_up: false,
        },
      ],
    })),
  };
}

/** The handlers every page needs: configs, dimensions and reconciliation. */
export function shellHandlers(
  opts: {
    configs?: S["ConfigSummary"][];
    dims?: S["DimensionsOut"];
    recon?: S["ReconciliationOut"];
  } = {},
) {
  return [
    http.get(`${API}/configs`, () =>
      HttpResponse.json(
        opts.configs ?? [
          config(),
          config({ industry: "beta_ops", label: "Beta ops", currency: "USD", locale: "en-US" }),
        ],
      ),
    ),
    http.get(`${API}/dimensions`, () => HttpResponse.json(opts.dims ?? dimensions())),
    http.get(`${API}/reconciliation`, () => HttpResponse.json(opts.recon ?? reconciliation())),
  ];
}

export function summary(over: Partial<S["SummaryOut"]> = {}): S["SummaryOut"] {
  return {
    industry: "alpha_ops",
    currency: "INR",
    group_by: [],
    period: "day",
    total: totals({
      count: 48210,
      successes: 38279,
      gains: 1891000,
      penalties: -571000,
      value: 1320000,
      infra: 198000,
      labour: 444000,
    }),
    previous: totals({ count: 47000, value: 1416000, infra: 198000, labour: 444000 }),
    rows: [],
    ...over,
  };
}

export function outcomes(): S["OutcomesOut"] {
  const row = (outcome: string, count: number, share: number, total_net: number) => ({
    outcome,
    count,
    share,
    avg_cost: 10,
    avg_value: total_net / count + 10,
    avg_net: total_net / count,
    total_cost: count * 10,
    total_net,
    net_multiple: null,
    value_multiple: null,
  });
  return {
    industry: "alpha_ops",
    currency: "INR",
    baseline: "errored",
    rows: [
      row("looped", 3760, 0.078, -464000),
      row("success", 38279, 0.794, 1473000),
      row("errored", 1398, 0.029, -54000),
    ],
  };
}

export function timeseries(): S["TimeseriesOut"] {
  const nets = [22000, 23000, 9600, 21000, 22500];
  return {
    industry: "alpha_ops",
    currency: "INR",
    period: "day",
    points: nets.map((net, i) => ({
      bucket: `2026-11-2${i}`,
      totals: totals({ value: net + 4000, infra: 1000, labour: 3000 }),
      loop_rate: 0.07,
      cost_per_transaction: 13,
    })),
  };
}

export function dataQuality(over: Partial<S["DataQualityOut"]> = {}): S["DataQualityOut"] {
  return {
    transactions: 48210,
    cost_by_provenance: { measured: 136000, allocated: 506000, estimated: 0 },
    missing_signals: 385,
    open: 3,
    fallback: 12,
    needs_review: 96,
    unknown_types: {},
    unknown_channels: { fax: 1 },
    duplicates_ignored: 1204,
    ...over,
  };
}
