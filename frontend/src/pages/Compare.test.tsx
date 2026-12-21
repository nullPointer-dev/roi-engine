import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { delay, http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";

import { API, group, outcomes, shellHandlers, summary, totals } from "../test/fixtures";
import { renderApp, search } from "../test/render";
import { server } from "../test/server";

const loss = { value: 0, infra: 300, labour: 0, count: 10 }; // -30 a transaction
const gain = { value: 500, infra: 100, labour: 0, count: 10 }; // +40 a transaction

function serve(seen: URLSearchParams[] = []) {
  server.use(
    ...shellHandlers(),
    http.get(`${API}/roi/summary`, async ({ request }) => {
      const q = new URL(request.url).searchParams;
      seen.push(q);
      const by = q.get("group_by");
      if (by?.includes("handling_mode")) {
        await delay(150);
        const modes =
          by === "handling_mode"
            ? [
                group({ handling_mode: "ai_only" }, gain),
                group({ handling_mode: "human_only" }, loss),
              ]
            : [
                group({ handling_mode: "ai_only", channel: "web" }, gain),
                group({ handling_mode: "human_only", channel: "web" }, loss),
              ];
        return HttpResponse.json(
          summary({ group_by: by.split(","), rows: modes, total: totals(gain) }),
        );
      }
      const rows =
        by === "journey,channel"
          ? [
              group({ journey: "journey_a", channel: "web" }, loss),
              group({ journey: "journey_a", channel: "phone" }, loss),
              group({ journey: "journey_b", channel: "web" }, gain),
              group({ journey: "journey_b", channel: "phone" }, gain),
            ]
          : by === "journey"
            ? [group({ journey: "journey_a" }, loss), group({ journey: "journey_b" }, gain)]
            : by === "channel"
              ? [group({ channel: "web" }, gain), group({ channel: "phone" }, gain)]
              : [];
      return HttpResponse.json(
        summary({ group_by: by ? by.split(",") : [], rows, total: totals(gain) }),
      );
    }),
    http.get(`${API}/roi/outcomes`, ({ request }) => {
      seen.push(new URL(request.url).searchParams);
      return HttpResponse.json(outcomes());
    }),
    http.get(`${API}/roi/handling-modes`, ({ request }) => {
      seen.push(new URL(request.url).searchParams);
      return HttpResponse.json({
        industry: "alpha_ops",
        currency: "INR",
        rows: [
          { handling_mode: "ai_only", totals: totals(loss), success_rate: 0.6, recommended: false },
          {
            handling_mode: "human_only",
            totals: totals(gain),
            success_rate: 0.9,
            recommended: true,
          },
        ],
      });
    }),
  );
  return seen;
}

describe("compare", () => {
  it("draws the pivot with totals, links every cell, and titles it from the data", async () => {
    serve();
    renderApp("/compare?industry=alpha_ops&period=2026-11");
    expect(
      await screen.findByRole("heading", { name: "Journey A loses money on every channel" }),
    ).toBeInTheDocument();
    const pivot = screen.getByRole("region", { name: "Journey A loses money on every channel" });
    const table = within(pivot).getByRole("table");
    expect(
      within(table)
        .getAllByRole("columnheader")
        .map((h) => h.textContent),
    ).toEqual(["Journey", "Web", "Phone", "All channels"]);
    const cells = within(table).getAllByRole("link", { name: "−30.0" });
    expect(cells[0]).toHaveAttribute(
      "href",
      "/transactions?industry=alpha_ops&period=2026-11&journey=journey_a&channel=web",
    );
    expect(within(table).getByRole("rowheader", { name: "All journeys" })).toBeInTheDocument();
  });

  it("names transactions no one took 'Not handled', and a cost per success with no successes n/a", async () => {
    serve();
    server.use(
      http.get(`${API}/roi/handling-modes`, () =>
        HttpResponse.json({
          industry: "alpha_ops",
          currency: "INR",
          rows: [
            {
              handling_mode: "ai_only",
              totals: totals(gain),
              success_rate: 0.9,
              recommended: true,
            },
            {
              handling_mode: null,
              totals: totals({ ...loss, successes: 0 }),
              success_rate: 0,
              recommended: false,
            },
          ],
        }),
      ),
    );
    renderApp("/compare?industry=alpha_ops&period=2026-11");
    const row = (await screen.findByRole("rowheader", { name: "Not handled" })).closest("tr")!;
    expect(row).toHaveTextContent("n/a"); // per success, with none
    expect(row).not.toHaveTextContent("None");
    expect(screen.queryByRole("rowheader", { name: "Not set" })).toBeNull();
    expect(screen.getByText(/Not handled means no one took them/)).toBeInTheDocument();
  });

  it("swaps rows and columns rather than grouping one dimension twice", async () => {
    const seen = serve();
    const { router } = renderApp("/compare?industry=alpha_ops&period=2026-11");
    await screen.findByRole("heading", { name: "Journey A loses money on every channel" });
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Rows" }), "channel");
    await waitFor(() => expect(search(router).get("rows")).toBe("channel"));
    expect(search(router).get("cols")).toBe("journey");
    await waitFor(() =>
      expect(seen.some((q) => q.get("group_by") === "channel,journey")).toBe(true),
    );
  });

  it("never reads a response grouped by the old dimensions while the new one loads", async () => {
    serve();
    renderApp("/compare?industry=alpha_ops&period=2026-11");
    await screen.findByRole("heading", { name: "Journey A loses money on every channel" });
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Rows" }), "handling_mode");
    // While the new grouping loads, the old journey rows must not reappear as empty keys.
    expect(screen.queryByRole("rowheader", { name: "Not set" })).not.toBeInTheDocument();
    expect(screen.queryByRole("rowheader", { name: "None" })).not.toBeInTheDocument();
    expect(await screen.findByRole("rowheader", { name: "AI only" })).toBeInTheDocument();
    expect(screen.queryByRole("rowheader", { name: "Not set" })).not.toBeInTheDocument();
    expect(screen.queryByRole("rowheader", { name: "None" })).not.toBeInTheDocument();
  });

  it("compares outcomes with the chosen baseline", async () => {
    const seen = serve();
    renderApp("/compare?industry=alpha_ops&period=2026-11");
    const select = await screen.findByRole("combobox", { name: "Compared with" });
    expect(select).toHaveDisplayValue("Errored");
    await userEvent.selectOptions(select, "no_answer");
    await waitFor(() => expect(seen.some((q) => q.get("baseline") === "no_answer")).toBe(true));
  });

  it("says the best mode loses the least when every mode loses money", async () => {
    serve();
    server.use(
      http.get(`${API}/roi/handling-modes`, () =>
        HttpResponse.json({
          industry: "alpha_ops",
          currency: "INR",
          rows: [
            {
              handling_mode: "ai_only",
              totals: totals(loss),
              success_rate: 0.6,
              recommended: false,
            },
            {
              handling_mode: "ai_then_human",
              totals: { ...totals(loss), net: -80, net_per_transaction: -8.04 },
              success_rate: 0.9,
              recommended: true,
            },
          ],
        }),
      ),
    );
    renderApp("/compare?industry=alpha_ops&period=2026-11");
    expect(
      await screen.findByRole("heading", { name: /loses the least per transaction$/ }),
    ).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: /returns the most/ })).toBeNull();
    expect(screen.getByText("Recommended")).toBeInTheDocument();
  });

  it("compares handling modes on the journey that loses the most", async () => {
    const seen = serve();
    renderApp("/compare?industry=alpha_ops&period=2026-11");
    expect(
      await screen.findByRole("heading", {
        name: "Journey A: A person only returns the most per transaction",
      }),
    ).toBeInTheDocument();
    expect(screen.getByText("Recommended")).toBeInTheDocument();
    expect(seen.some((q) => q.get("journey") === "journey_a" && !q.get("group_by"))).toBe(true);
  });
});
