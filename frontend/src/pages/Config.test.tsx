import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";

import { API, config, shellHandlers, summary, totals } from "../test/fixtures";
import { renderApp, search } from "../test/render";
import { server } from "../test/server";
import { MINUS } from "../lib/format";

const YAML =
  "version: 5\neffective_from: 2026-11-01\nvalue_rules:\n  - {id: ok_a, type: type_a, outcome: success, value: 40}\n  - {id: loop, outcome: looped, value: -90}\n";

const PRICED: Record<number, unknown[]> = {
  1: [{ kind: "value_rule", what: "loop", old: null, new: -60, rule: { outcome: "looped" } }],
  2: [
    { kind: "value_rule", what: "loop", old: -60, new: -70, rule: { outcome: "looped" } },
    { kind: "pricing", what: "_shared/prices", old: "v1", new: "v2" },
  ],
  3: [{ kind: "value_rule", what: "loop", old: -70, new: -90, rule: { outcome: "looped" } }],
  4: [{ kind: "pool", what: "team_pay", label: "Team L1 payroll", old: 310000, new: 340000 }],
};

function version(v: number, over = {}) {
  return {
    version: v,
    status: "published",
    effective_from: v === 1 ? "2026-09-01" : v === 2 ? "2026-10-01" : "2026-11-01",
    hash: "7c0ff9cabc",
    author: "seed",
    change_note: `note ${v}`,
    rolled_back_from: null,
    created_at: "2026-12-01T00:00:00Z",
    live: v === 5,
    summary: v === 1 ? "The first version." : `Summary of v${v}.`,
    price_changes: PRICED[v] ?? [],
    ...over,
  };
}

const RESOLVED = {
  classification: {
    rules: [
      { id: "repeated", outcome: "looped", when: { field: "loop_score", op: "gte", value: 0.85 } },
      { id: "ok", outcome: "success", when: { field: "lit", op: "eq", value: true } },
    ],
    fallback: { outcome: "no_answer", status: "needs_review" },
    ml: { judge: { models: ["a:free", "b:free"], price_in: 0, price_out: 0 } },
  },
  cost_drivers: [
    {
      name: "tokens",
      label: "Tokens in",
      category: "infra",
      type: "per_unit",
      signal: "tokens_in",
      rate: 0.15,
      per: 1000000,
      currency: "USD",
    },
    {
      name: "team_time",
      label: "Team L1 time",
      category: "labour",
      type: "allocated",
      pool: "team_pay",
    },
  ],
  cost_pools: [
    {
      name: "team_pay",
      label: "Team L1 payroll",
      method: "capacity",
      driver_signal: "l1_minutes",
      estimate_monthly: 340000,
    },
  ],
};

function valueRule(over: Record<string, unknown>) {
  return { type: "*", channel: null, journey: null, modality: null, constant: true, ...over };
}

// November of a chatbot-like config: net 168,452 on 166,676 of cost; 1,492 loops at -90
const NOVEMBER = totals({
  count: 11466,
  value: 335128,
  infra: 47000,
  labour: 119676,
  gains: 544453,
  penalties: -209325,
});

function serve(posts: { path: string; body: unknown }[] = []) {
  server.use(
    ...shellHandlers({
      configs: [
        config({ live_version: 5, latest_version: 5 }),
        config({ industry: "beta_ops", label: "Beta ops", currency: "USD", locale: "en-US" }),
      ],
    }),
    http.get(`${API}/configs/alpha_ops/versions`, () =>
      HttpResponse.json([5, 4, 3, 2, 1].map((v) => version(v))),
    ),
    http.get(`${API}/configs/alpha_ops/value-rules`, () =>
      HttpResponse.json([
        valueRule({
          id: "ok_a",
          type: "type_a",
          outcome: "success",
          value: 40,
          count: 1064,
          total: 42560,
        }),
        valueRule({
          id: "margin",
          type: "type_b",
          outcome: "success",
          value: "basket_value * 0.044",
          constant: false,
          count: 50,
          total: 900,
        }),
        valueRule({ id: "loop", outcome: "looped", value: -90, count: 1492, total: -134280 }),
      ]),
    ),
    http.get(`${API}/configs/alpha_ops/diff`, ({ request }) => {
      const q = new URL(request.url).searchParams;
      return HttpResponse.json({
        industry: "alpha_ops",
        a: Number(q.get("a")),
        b: Number(q.get("b")),
        text: `--- a\n+++ b\n@@ -1,1 +1,1 @@\n-version: ${q.get("a")}\n+version: ${q.get("b")}`,
        changes: [],
      });
    }),
    http.get(`${API}/configs/alpha_ops/:v`, ({ params }) =>
      HttpResponse.json({
        ...version(Number(params.v)),
        industry: "alpha_ops",
        yaml: YAML,
        resolved: RESOLVED,
        lineage: ["_shared/prices@v2", "alpha_ops@v5"],
        inherited_drivers: ["tokens"],
      }),
    ),
    http.get(`${API}/roi/summary`, () => HttpResponse.json(summary({ total: NOVEMBER }))),
    http.post(`${API}/configs`, async ({ request }) => {
      const body = (await request.json()) as { name: string; yaml: string };
      posts.push({ path: "/configs", body });
      if (body.yaml.includes("broken")) {
        return HttpResponse.json(
          { detail: "invalid config", problems: ["currency: required"] },
          { status: 422 },
        );
      }
      return HttpResponse.json(version(6, { status: "draft", live: false }), { status: 201 });
    }),
    http.post(`${API}/configs/:name/preview`, async ({ request }) => {
      posts.push({ path: "preview", body: await request.json() });
      return HttpResponse.json({
        industry: "alpha_ops",
        draft_version: 6,
        date_from: "2026-11-01",
        date_to: "2026-11-30",
        current: NOVEMBER,
        draft: totals({ value: 335128 - 44760, infra: 47000, labour: 119676 }),
        changed: 1492,
        by_outcome: [],
      });
    }),
    http.post(`${API}/configs/:name/publish`, async ({ request, params }) => {
      posts.push({ path: `publish ${String(params.name)}`, body: await request.json() });
      return HttpResponse.json({ ...version(6), rescored: 11466 });
    }),
    http.post(`${API}/configs/:name/rollback`, async ({ request }) => {
      posts.push({
        path: `rollback ${new URL(request.url).searchParams.get("to")}`,
        body: await request.json(),
      });
      return HttpResponse.json({ ...version(7), rescored: 11466 });
    }),
  );
  return posts;
}

async function openLoop() {
  await userEvent.click(await screen.findByRole("button", { name: /^Looped, any type, / }));
  return screen.getByRole("region", { name: "Looped, any type" });
}

describe("config", () => {
  it("draws the live config as how it ends, what it is worth and what it costs", async () => {
    serve();
    renderApp("/config?industry=alpha_ops&period=2026-11");
    const anat = await screen.findByRole("region", { name: "Alpha ops" });
    expect(within(anat).getByText("v5 live")).toBeInTheDocument();
    expect(within(anat).getByText("built on shared prices v2")).toBeInTheDocument();
    expect(within(anat).getByText("sha 7c0ff9c")).toBeInTheDocument();
    const rules = within(anat).getByRole("list", { name: "Classification rules, in order" });
    expect(within(rules).getByText("The customer asks the same thing again")).toBeInTheDocument();
    expect(within(rules).getByText("similarity 0.85 or more")).toBeInTheDocument();
    expect(
      within(anat).getByText("Nothing matched: no answer, sent to Review."),
    ).toBeInTheDocument();
    // prices: the type grid, a formula, a missing cell
    expect(await within(anat).findByText("4.4% of basket")).toBeInTheDocument();
    expect(within(anat).getByText("1,492 in Nov")).toBeInTheDocument();
    // drivers: a measured rate, a monthly bill, the free judge, the inherited mark
    expect(within(anat).getByText("$0.15 a million")).toBeInTheDocument();
    expect(within(anat).getByText("₹3.40L a month")).toBeInTheDocument();
    expect(
      within(anat).getByText("Labour, split from the team L1 payroll by L1 minutes"),
    ).toBeInTheDocument();
    expect(within(anat).getByText("Two free models read the unsure replies")).toBeInTheDocument();
    expect(within(anat).getAllByText("inherited")).toHaveLength(1);
    // the month's sum
    expect(within(anat).getByText("₹1.68L")).toBeInTheDocument();
    expect(within(anat).getByText("ROI 101%")).toBeInTheDocument();
  });

  it("opens the draft bar on a price, re-prices the month, checks and publishes", async () => {
    const posts = serve();
    renderApp("/config?industry=alpha_ops&period=2026-11");
    const bar = await openLoop();
    expect(within(bar).getByText("Draft v6, not saved")).toBeInTheDocument();
    const slider = within(bar).getByRole("slider", { name: "Looped, any type" });
    expect([slider.getAttribute("min"), slider.getAttribute("max")]).toEqual(["-225", "-45"]);
    expect(within(bar).queryByRole("button", { name: "Publish as v6" })).toBeNull();
    fireEvent.change(slider, { target: { value: "-120" } });
    // 1,492 loops x 30 more each: net return 1.68L falls to 1.24L
    expect(within(bar).getByText("With this").parentElement).toHaveTextContent("₹1.24L");
    expect(within(bar).getByText(`live ${MINUS}₹90`)).toBeInTheDocument();
    expect(within(bar).getByText(/1,492 transactions re-priced/)).toBeInTheDocument();
    await userEvent.click(within(bar).getByRole("button", { name: "Check every transaction" }));
    expect(
      await within(bar).findByRole("button", { name: "Checked: it matches" }),
    ).toBeInTheDocument();
    const checked = posts.find((p) => p.path === "preview")?.body as { yaml: string };
    expect(checked.yaml).toContain("version: 6");
    expect(checked.yaml).toContain("{id: loop, outcome: looped, value: -120}");
    expect(posts.some((p) => p.path === "/configs")).toBe(false);
    // the draft shows on the timeline
    expect(screen.getByRole("button", { name: "v6, draft, prices changed" })).toBeInTheDocument();
    await userEvent.click(within(bar).getByRole("button", { name: "Publish as v6" }));
    await waitFor(() => expect(posts.some((p) => p.path === "publish alpha_ops")).toBe(true));
    expect(posts.find((p) => p.path === "publish alpha_ops")?.body).toMatchObject({
      version: 6,
      rescore: true,
    });
    const done = await screen.findByRole("status");
    expect(done).toHaveTextContent(
      `Published as v6: Looped ${MINUS}₹90 → ${MINUS}₹120. 11,466 transactions re-scored.`,
    );
    await userEvent.click(within(done).getByRole("button", { name: "Roll back to v5" }));
    await waitFor(() => expect(posts.some((p) => p.path === "rollback 5")).toBe(true));
    expect(posts.find((p) => p.path === "rollback 5")?.body).toMatchObject({ rescore: true });
  });

  it("discards the draft, and Esc on the slider closes the bar but keeps it", async () => {
    const posts = serve();
    renderApp("/config?industry=alpha_ops&period=2026-11");
    let bar = await openLoop();
    fireEvent.change(within(bar).getByRole("slider"), { target: { value: "-120" } });
    fireEvent.keyDown(within(bar).getByRole("slider"), { key: "Escape" });
    expect(screen.queryByRole("region", { name: "Looped, any type" })).toBeNull();
    expect(screen.getByRole("button", { name: /^Looped, any type, / })).toHaveClass("is-draft");
    bar = await openLoop();
    await userEvent.click(within(bar).getByRole("button", { name: "Discard" }));
    expect(screen.queryByRole("region", { name: "Looped, any type" })).toBeNull();
    expect(screen.getByRole("button", { name: /^Looped, any type, / })).not.toHaveClass("is-draft");
    expect(posts).toEqual([]);
  });

  it("shows the versions as a timeline, the prices that changed and the diff on request", async () => {
    serve();
    const { router } = renderApp("/config?industry=alpha_ops&period=2026-11");
    const tl = await screen.findByRole("group", { name: "Versions, oldest first" });
    const dots = within(tl).getAllByRole("button");
    expect(dots.map((d) => d.className.includes("is-price"))).toEqual([
      true,
      true,
      true,
      true,
      false,
    ]);
    expect(dots[4]).toHaveClass("is-live");
    expect(dots[4]).toHaveAttribute("aria-pressed", "true");
    expect(within(tl).getByText(/^1 Sep/)).toBeInTheDocument(); // "1 Sept" in en-IN
    expect(screen.getByText("v5, live, applies from 1 Nov")).toBeInTheDocument();
    expect(screen.getByText("Summary of v5. Prices unchanged.")).toBeInTheDocument();
    await userEvent.click(dots[1]!);
    expect(search(router).get("diff")).toBe("2");
    expect(screen.getByText(`Looped ${MINUS}₹60 → ${MINUS}₹70`)).toBeInTheDocument();
    expect(screen.getByText("shared prices v1 → v2")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Roll back to v2" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Show the YAML diff" }));
    const diff = await screen.findByRole("region", { name: "Changes from v1 to v2" });
    expect(within(diff).getByText("version: 2").closest(".ln")).toHaveClass("ln--add");
    await userEvent.click(dots[3]!);
    expect(screen.getByText("Team L1 payroll ₹3.10L → ₹3.40L a month")).toBeInTheDocument();
  });

  it("selects a version from the URL, and View the YAML opens the live file", async () => {
    serve();
    renderApp("/config?industry=alpha_ops&period=2026-11&diff=3");
    expect(
      await screen.findByRole("region", { name: "Changes from v2 to v3" }),
    ).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "View the YAML" }));
    expect(await screen.findByRole("region", { name: "v5 in full" })).toBeInTheDocument();
  });

  it("switches industry from the rail, keeping the period", async () => {
    serve();
    const { router } = renderApp("/config?industry=alpha_ops&period=2026-11&diff=3");
    const rail = await screen.findByRole("group", { name: "Industries" });
    expect(within(rail).getByRole("button", { name: /^Alpha ops\s+v5$/ })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    await userEvent.click(within(rail).getByRole("button", { name: /^Beta ops\s+v2$/ }));
    expect(search(router).get("industry")).toBe("beta_ops");
    expect(search(router).get("diff")).toBeNull();
  });

  it("adds an industry from YAML: problems first, then a draft to publish", async () => {
    const posts = serve();
    renderApp("/config?industry=alpha_ops&period=2026-11");
    await userEvent.click(await screen.findByRole("button", { name: "New industry from YAML" }));
    const dialog = await screen.findByRole("dialog", { name: "New industry from YAML" });
    await userEvent.type(within(dialog).getByLabelText("Industry name"), "gamma_ops");
    fireEvent.change(within(dialog).getByLabelText("Or paste it"), {
      target: { value: "broken: yes" },
    });
    await userEvent.click(within(dialog).getByRole("button", { name: "Validate and save draft" }));
    expect(await within(dialog).findByRole("alert")).toHaveTextContent("currency: required");
    fireEvent.change(within(dialog).getByLabelText("Or paste it"), { target: { value: YAML } });
    await userEvent.click(within(dialog).getByRole("button", { name: "Validate and save draft" }));
    expect(await within(dialog).findByText("Valid. Saved as draft v6.")).toBeInTheDocument();
    await userEvent.click(within(dialog).getByRole("button", { name: "Publish v6" }));
    expect(
      await within(dialog).findByText(/gamma_ops is in the industry select now/),
    ).toBeInTheDocument();
    expect(posts.some((p) => p.path === "publish gamma_ops")).toBe(true);
  });
});
