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
    open: 0,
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
    labels: {
      journey_a: "Journey A",
      team_l1: "Team L1",
      ai_only: "AI only",
      human_only: "A person only",
    },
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
    last_day: "2026-12-15",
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
          driver_labels: ["Team L1 time"],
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
    open: { count: 146, share: 0.003, cost: 2920 },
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

export function row(
  id: string,
  over: Partial<S["TransactionRowOut"]> = {},
): S["TransactionRowOut"] {
  return {
    transaction_id: id,
    tenant: "default",
    industry: "alpha_ops",
    ts: "2026-11-30T13:12:00Z",
    day: "2026-11-30",
    journey: "journey_a",
    channel: "phone",
    transaction_type: "type_a",
    handling_mode: "ai_only",
    modality: "chat",
    primary_team: "team_l1",
    state: "closed",
    outcome: "looped",
    custom_label: null,
    method: "rule",
    confidence: 1,
    status: "final",
    cost_to_serve: 38.48,
    outcome_value: -120,
    net_value: -158.48,
    roi: -158.48 / 38.48,
    waste: 19.7,
    config_version: 2,
    ...over,
  };
}

export function receipt(id: string): S["Receipt"] {
  return {
    ...row(id),
    currency: "INR",
    locale: "en-IN",
    judge_available: false,
    infra: 11.6,
    labour: 26.88,
    reason: "score >= 0.85",
    rule: {
      id: "repeat_rule",
      text: "score of at least 0.85",
      condition: "score >= 0.85",
      position: 2,
      of: 6,
      evidence: [
        {
          field: "score",
          op: "gte",
          value: 0.85,
          actual: 0.91,
          held: true,
          text: "score: 0.91 (at least 0.85 needed)",
        },
      ],
    },
    value_rule: {
      id: "r1",
      type: "*",
      outcome: "looped",
      channel: "phone",
      journey: null,
      modality: null,
      value: -120,
    },
    cost_lines: [
      {
        driver: "model_tokens",
        label: "Model tokens",
        category: "infra",
        provenance: "measured",
        owner_team: "team_ops",
        pool: null,
        units: 6840,
        signal: "model_tokens",
        rate: 0.0006,
        amount: 11.6,
        original_amount: null,
        original_currency: null,
      },
      {
        driver: "handle_time",
        label: null,
        category: "labour",
        provenance: "allocated",
        owner_team: "team_l1",
        pool: "team_l1_payroll",
        units: 3.2,
        signal: "handle_minutes",
        rate: 8.4,
        amount: 26.88,
        original_amount: null,
        original_currency: null,
      },
    ],
    signals: { turns: ["a", "b"], handle_minutes: 3.2, score: 0.91, escalated: false },
    missing_signals: [],
    event_count: 4,
    closed_by: "terminal",
    last_ts: "2026-11-30T13:20:00Z",
    config_name: "alpha_ops",
    config_hash: "a91f2c3deadbeef",
    lineage: ["_shared/prices@v1", "alpha_ops@v2"],
    history: [
      {
        seq: 2,
        trigger: "actuals",
        outcome: "looped",
        custom_label: null,
        method: "rule",
        status: "final",
        cost_to_serve: 38.48,
        net_value: -158.48,
        roi: -4.12,
        config_version: 2,
        created_at: "2026-12-03T00:00:00Z",
      },
      {
        seq: 1,
        trigger: "ingest",
        outcome: "looped",
        custom_label: null,
        method: "rule",
        status: "provisional",
        cost_to_serve: 30,
        net_value: -150,
        roi: -5,
        config_version: 2,
        created_at: "2026-11-30T13:20:00Z",
      },
    ],
  };
}

export function group(
  keys: Record<string, string | null>,
  t: Partial<S["TotalsOut"]>,
): S["GroupRow"] {
  return { key: keys, totals: totals(t), previous: null };
}

export function mlMetrics(over: Partial<S["MlMetricsOut"]> = {}): S["MlMetricsOut"] {
  const zero = { success: 0, wrong: 0, looped: 0, errored: 0, no_answer: 0 };
  return {
    industry: "alpha_ops",
    evaluation: {
      transactions: 1200,
      accuracy: 0.943,
      macro_f1: 0.92,
      per_class: {
        success: { precision: 0.96, recall: 0.97, f1: 0.97, support: 812 },
        wrong: { precision: 0.85, recall: 0.78, f1: 0.81, support: 126 },
        looped: { precision: 0.92, recall: 0.91, f1: 0.92, support: 148 },
        errored: { precision: 1, recall: 1, f1: 1, support: 54 },
        no_answer: { precision: 0.88, recall: 0.95, f1: 0.91, support: 60 },
      },
      confusion: {
        success: { ...zero, success: 788, wrong: 14, looped: 6, no_answer: 4 },
        wrong: { ...zero, success: 22, wrong: 98, looped: 4, no_answer: 2 },
        looped: { ...zero, success: 8, wrong: 3, looped: 135, no_answer: 2 },
        errored: { ...zero, errored: 54 },
        no_answer: { ...zero, success: 1, looped: 2, no_answer: 57 },
      },
      decided_by: { rule: 0.86, ml: 0.14 },
      model: "TF-IDF and logistic regression",
      loop_similarity: "embedding",
      held_out_templates: 40,
      checks: {
        automatic: {
          calls: 410,
          right: 361,
          precision: 0.88,
          interval: [0.845, 0.907],
          recall: 0.7,
          source: "held-out simulated traffic",
        },
        test_interval_at_prior: [0.42, 1],
        inside: true,
      },
    },
    classifier: {
      version: "gbm-abc123",
      chosen: "gbm(max_leaf_nodes=15)",
      examples: 587,
      templates: 19,
      calibration: "noisy_platt",
      lo: 0.15,
      hi: 0.72,
      pr_auc: { value: 0.89, low: 0.82, high: 0.95 },
      brier: { value: 0.12, low: 0.09, high: 0.16 },
      precision_wrong: { value: 0.91, low: 0.85, high: 0.96 },
      recall_wrong: { value: 0.7, low: 0.58, high: 0.8 },
      automatic: { value: 0.71, low: 0.64, high: 0.78 },
      misattributed_per_1000: { value: 6081, low: 3900, high: 8800 },
      misattributed_with_band_per_1000: { value: 9120, low: null, high: null },
      currency: "INR",
      expected_wrong_share: 0.045,
      roc_auc: { value: 0.96, low: 0.93, high: 0.98 },
      automatic_wrong: true,
      precision_exact: { value: 0.97, low: 0.42, high: 1 },
      judge: {
        model: "judge/model-a",
        f1_wrong: 0.93,
        agreement_in_band: 0.74,
        automatic_with_judge: 0.92,
        accuracy_with_judge: 0.95,
        review_share: 0.08,
        cost_per_call: 0.00008,
        currency: "USD",
      },
    },
    decided_by: { rule: 864, ml: 80, judge: 49, human: 7 },
    waiting: { ml: 30 },
    judged_live: 9,
    needs_review: 2,
    labels: 412,
    judge_cost: 1870,
    prior: [
      {
        month: "2026-10",
        replies: 900,
        assumed: 0.045,
        estimated: 0.047,
        differs: false,
        checked: true,
      },
      {
        month: "2026-11",
        replies: 1200,
        assumed: 0.045,
        estimated: 0.071,
        low: 0.066,
        high: 0.076,
        differs: true,
        checked: true,
      },
    ],
    ...over,
  };
}

export function reviewQueue(): S["ReviewQueue"] {
  const item = (
    id: string,
    outcome: string,
    confidence: number,
  ): S["ReviewQueue"]["items"][number] => ({
    transaction_id: id,
    tenant: "default",
    ts: "2026-11-28T10:00:00Z",
    journey: "journey_a",
    channel: "web",
    transaction_type: "type_a",
    outcome,
    custom_label: null,
    method: "ml",
    confidence,
    reason: "the classifier reads the reply as wrong (0.54)",
    request: "It says delivered but I do not have it",
    context: ["Still nothing today"],
    reply: "Your order was delivered on 28 Nov.",
    p_wrong: 0.74,
    value_now: outcome === "success" ? 62 : -45,
    value_if_answered: 62,
    value_if_wrong: -45,
  });
  return {
    items: [
      // the judge read it and disagreed: it says success, the classifier leaned wrong
      {
        ...item("r-1", "success", 0.54),
        method: "judge",
        classifier_leaned: "wrong",
        p_wrong: 0.82,
        judge_reason: "Gives the delivery date",
        reason: "the judge (success) and the classifier (wrong) disagree: Gives the delivery date",
      },
      item("r-2", "success", 0.58),
      { ...item("r-3", "wrong", 0.6), transaction_id: "r-3", request: "Third request" },
    ],
    total: 3,
    without_judge: 0,
    judge_disagreed: 1,
    not_read: 2,
    fallback: 0,
    at_stake: 321,
    threshold: 0.6,
    next_cursor: null,
  };
}

export function insights(): S["InsightsOut"] {
  return {
    industry: "alpha_ops",
    currency: "INR",
    scenarios: [
      {
        id: "handoff",
        title: "Hand journey A to a person after two repeats",
        segment: "in the Journey A journey",
        trigger: "repeat a step twice or more",
        segment_filters: { journey: "journey_a" },
        segment_count: 7076,
        segment_net: -184000,
        triggered: 1486,
        trigger_share: 0.21,
        actual_net: -150000,
        assumed: { handling_mode: "ai_then_human" },
        assumed_net_per_transaction: 2.1,
        comparable: 1460,
        saving: 112000,
      },
    ],
    anomalies: [
      {
        day: "2026-11-22",
        metric: "net",
        value: 9600,
        baseline: 22600,
        z: -4.1,
        cause: "errored",
        cause_share: 0.098,
        cause_baseline: 0.029,
      },
    ],
  };
}

/** A flow row: one channel, journey and outcome, with how many are provisional. */
export function flowRow(
  channel: string | null,
  journey: string | null,
  outcome: string,
  t: Partial<S["TotalsOut"]>,
  provisional = 0,
): S["FlowRow"] {
  return { channel, journey, outcome, totals: totals(t), provisional };
}

export function flows(over: Partial<S["FlowsOut"]> = {}): S["FlowsOut"] {
  const rows = [
    // journey A loops on the web: the biggest leak, with some provisional
    flowRow(
      "web",
      "journey_a",
      "looped",
      {
        count: 40,
        infra: 2000,
        labour: 6000,
        value: -12000,
        gains: 0,
        penalties: -12000,
        successes: 0,
      },
      6,
    ),
    flowRow(
      "web",
      "journey_a",
      "success",
      {
        count: 120,
        infra: 3000,
        labour: 3000,
        value: 30000,
        gains: 30000,
        penalties: 0,
        successes: 120,
      },
      9,
    ),
    flowRow("phone", "journey_a", "wrong", {
      count: 10,
      infra: 500,
      labour: 1500,
      value: -1500,
      gains: 0,
      penalties: -1500,
      successes: 0,
    }),
    flowRow("phone", "journey_b", "success", {
      count: 50,
      infra: 1000,
      labour: 1000,
      value: 9000,
      gains: 9000,
      penalties: 0,
      successes: 50,
    }),
    flowRow("phone", "journey_b", "no_answer", {
      count: 5,
      infra: 100,
      labour: 100,
      value: -500,
      gains: 0,
      penalties: -500,
      successes: 0,
    }),
  ];
  const sum = (k: keyof S["TotalsOut"]) => rows.reduce((s, r) => s + (r.totals[k] as number), 0);
  return {
    industry: "alpha_ops",
    currency: "INR",
    total: totals({
      count: sum("count"),
      infra: sum("infra"),
      labour: sum("labour"),
      value: sum("value"),
      gains: sum("gains"),
      penalties: sum("penalties"),
      successes: sum("successes"),
    }),
    provisional: rows.reduce((s, r) => s + r.provisional, 0),
    rows,
    ...over,
  };
}
