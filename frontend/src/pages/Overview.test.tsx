import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";

import {
  API,
  dataQuality,
  dimensions,
  insights,
  outcomes,
  shellHandlers,
  summary,
  timeseries,
  totals,
} from "../test/fixtures";
import { renderApp, search } from "../test/render";
import { server } from "../test/server";
import { MINUS } from "../lib/format";

function serve() {
  server.use(
    ...shellHandlers(),
    http.get(`${API}/roi/summary`, () => HttpResponse.json(summary())),
    http.get(`${API}/roi/outcomes`, () => HttpResponse.json(outcomes())),
    http.get(`${API}/roi/timeseries`, () => HttpResponse.json(timeseries())),
    http.get(`${API}/data-quality`, () => HttpResponse.json(dataQuality())),
    http.get(`${API}/insights`, () => HttpResponse.json(insights())),
    http.get(`${API}/insights/weekly`, () => HttpResponse.json(null)),
  );
}

describe("overview", () => {
  it("shows the latest week in a paragraph, with who wrote it, once it is written", async () => {
    serve();
    server.use(
      http.get(`${API}/insights/weekly`, () =>
        HttpResponse.json({
          industry: "alpha_ops",
          week_from: "2026-12-07",
          week_to: "2026-12-13",
          text: "Alpha ops made ₹37,565 of net return in the week.",
          written_by: "model",
          model: "vendor/writer:free",
          note: null,
        }),
      ),
    );
    renderApp("/?industry=alpha_ops&period=2026-11");
    const week = await screen.findByRole("region", {
      name: "The latest complete week: 7 to 13 December",
    });
    expect(
      within(week).getByText("Alpha ops made ₹37,565 of net return in the week."),
    ).toBeInTheDocument();
    expect(
      within(week).getByText(
        "Written by vendor/writer:free from the API’s figures; every number in it was checked against them.",
      ),
    ).toBeInTheDocument();
  });

  it("shows no weekly paragraph before one is written", async () => {
    serve();
    renderApp("/?industry=alpha_ops&period=2026-11");
    await screen.findByRole("region", { name: "November statement" });
    expect(screen.queryByRole("region", { name: /^The latest complete week/ })).toBeNull();
  });

  it("reads the statement down to net return, with ROI leading the stat row", async () => {
    serve();
    renderApp("/?industry=alpha_ops&period=2026-11");
    const statement = await screen.findByRole("region", { name: "November statement" });
    const table = await within(statement).findByRole("table");
    const rows = within(table)
      .getAllByRole("row")
      .map((r) => r.textContent);
    expect(rows[0]).toContain("Value created");
    expect(rows[0]).toContain("₹18.91L");
    expect(rows[1]).toContain(`${MINUS}₹1.98L`);
    expect(rows[2]).toContain(`${MINUS}₹4.44L`);
    expect(rows[3]).toContain(`${MINUS}₹5.71L`);
    expect(rows[3]).toContain("9,931 transactions that failed");
    expect(rows[4]).toContain("Net return");
    expect(rows[4]).toContain("₹6.78L");
    const stats = within(statement)
      .getAllByRole("term")
      .map((t) => t.textContent);
    expect(stats[0]).toBe("ROI");
    expect(within(statement).getByText("106%")).toBeInTheDocument();
    // the bills settle the allocated share (506,000 of 642,000); the rest is measured
    expect(
      within(statement).getByText(
        "Bills reconciled: 79% of cost; the rest measured per transaction",
      ),
    ).toBeInTheDocument();
    expect(within(statement).getByText("Scored with alpha_ops config v2")).toBeInTheDocument();
  });

  it("shows n/a, never None, for an ROI and a cost per success it cannot compute", async () => {
    serve();
    server.use(
      http.get(`${API}/roi/summary`, () =>
        HttpResponse.json(
          summary({ total: totals({ infra: 0, labour: 0, successes: 0, value: 0, gains: 0 }) }),
        ),
      ),
    );
    renderApp("/?industry=alpha_ops&period=2026-11");
    const statement = await screen.findByRole("region", { name: "November statement" });
    await within(statement).findByRole("table");
    const stat = (name: string) =>
      within(statement).getByText(name, { selector: "dt" }).nextElementSibling?.textContent;
    expect(stat("ROI")).toBe("n/a");
    expect(stat("Cost per success")).toBe("n/a");
    expect(within(statement).queryByText("None")).toBeNull();
  });

  it("says the range the data covers, with no comparison when there is no month before", async () => {
    serve();
    server.use(...shellHandlers({ dims: dimensions({ first_day: "2026-10-17" }) }));
    const seen: URLSearchParams[] = [];
    server.use(
      http.get(`${API}/roi/summary`, ({ request }) => {
        seen.push(new URL(request.url).searchParams);
        return HttpResponse.json(summary());
      }),
    );
    renderApp("/?industry=alpha_ops&period=2026-10");
    expect(
      await screen.findByText("Alpha ops transactions from 17 to 31 October 2026."),
    ).toBeInTheDocument();
    expect(screen.queryByText(/compared with September/)).toBeNull();
    await waitFor(() => expect(seen.some((q) => q.get("from") === "2026-10-17")).toBe(true));
  });

  it("compares with the month before when it has transactions", async () => {
    serve();
    renderApp("/?industry=alpha_ops&period=2026-11");
    expect(
      await screen.findByText(/from 1 to 30 November 2026, compared with October/),
    ).toBeInTheDocument();
  });

  it("names the same days of the month before for a month to date", async () => {
    serve();
    renderApp("/?industry=alpha_ops&period=2026-12");
    expect(
      await screen.findByText(/from 1 to 15 December 2026, compared with 1 to 15 November\./),
    ).toBeInTheDocument();
    expect(screen.queryByText(/compared with November/)).toBeNull();
  });

  it("heads the fixes panel by what it shows: only anomaly days are days to look into", async () => {
    serve();
    server.use(
      http.get(`${API}/insights`, () => HttpResponse.json({ ...insights(), scenarios: [] })),
    );
    renderApp("/?industry=alpha_ops&period=2026-11");
    const panel = await screen.findByRole("region", { name: "Look into these days" });
    expect(
      within(panel).getByText("Days in November when net return broke from its usual range"),
    ).toBeInTheDocument();
    expect(within(panel).queryByText(/Savings re-scored/)).toBeNull();
  });

  it("heads the fixes panel 'Fix these first' when it has savings and days", async () => {
    serve();
    renderApp("/?industry=alpha_ops&period=2026-11");
    const panel = await screen.findByRole("region", { name: "Fix these first" });
    expect(
      await within(panel).findByText(
        "Savings re-scored on November’s transactions, then the days when net return broke its pattern",
      ),
    ).toBeInTheDocument();
  });

  it("says reconciled to invoices only when the bills settle all of the cost", async () => {
    serve();
    server.use(
      http.get(`${API}/data-quality`, () =>
        HttpResponse.json(
          dataQuality({ cost_by_provenance: { measured: 0, allocated: 642000, estimated: 0 } }),
        ),
      ),
    );
    renderApp("/?industry=alpha_ops&period=2026-11");
    const statement = await screen.findByRole("region", { name: "November statement" });
    expect(await within(statement).findByText("Reconciled to invoices")).toBeInTheDocument();
  });

  it("compares with the previous month at the current prices, and as booked", async () => {
    serve();
    server.use(
      http.get(`${API}/roi/summary`, () =>
        HttpResponse.json(
          summary({
            previous: summary().previous,
            previous_as_booked: { ...summary().previous!, net: 339000 },
            previous_basis: { version: 5, repriced: true, versions_as_booked: [2] },
          }),
        ),
      ),
    );
    renderApp("/?industry=alpha_ops&period=2026-11");
    expect(await screen.findByText(/compared with October at v5 prices\./)).toBeInTheDocument();
    const statement = await screen.findByRole("region", { name: "November statement" });
    const net = within(statement)
      .getAllByRole("row")
      .find((r) => r.textContent?.includes("Net return"));
    expect(net?.textContent).toMatch(/on October at v5 prices; up 100\.0% as booked/);
  });

  it("links every outcome count to its transactions", async () => {
    serve();
    renderApp("/?industry=alpha_ops&period=2026-11");
    const ended = await screen.findByRole("region", { name: "How November’s transactions ended" });
    const looped = await within(ended).findByRole("link", { name: "3,760" });
    expect(looped).toHaveAttribute(
      "href",
      "/transactions?industry=alpha_ops&period=2026-11&outcome=looped",
    );
    const order = within(ended)
      .getAllByRole("rowheader")
      .map((r) => r.textContent);
    expect(order).toEqual(["Success", "Looped", "Errored", "Still open"]);
    // Open transactions have no outcome yet: they drill down by status, with their cost so far.
    expect(within(ended).getByRole("link", { name: "146" })).toHaveAttribute(
      "href",
      "/transactions?industry=alpha_ops&period=2026-11&status=open",
    );
    expect(within(ended).getByText(`${MINUS}₹0.03L`)).toBeInTheDocument();
  });

  it("titles the trend with the day that fell", async () => {
    serve();
    renderApp("/?industry=alpha_ops&period=2026-11");
    expect(
      await screen.findByRole("heading", { name: "Net return fell to ₹9.6K on 22 November" }),
    ).toBeInTheDocument();
  });

  it("opens the marked low point's own day, and an ordinary point's day", async () => {
    serve();
    const { router } = renderApp("/?industry=alpha_ops&period=2026-11");
    await screen.findByRole("heading", { name: "Net return fell to ₹9.6K on 22 November" });
    await userEvent.click(screen.getByRole("button", { name: "Click the marked point" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/transactions"));
    expect(search(router).get("from")).toBe("2026-11-22");
    expect(search(router).get("to")).toBe("2026-11-22");
    await router.navigate("/?industry=alpha_ops&period=2026-11");
    await userEvent.click(await screen.findByRole("button", { name: "Click the first point" }));
    await waitFor(() => expect(search(router).get("from")).toBe("2026-11-20"));
  });

  it("ranks fixes by saving, then the day that broke the pattern", async () => {
    serve();
    renderApp("/?industry=alpha_ops&period=2026-11");
    const fixes = await screen.findByRole("region", { name: "Fix these first" });
    const items = await within(fixes).findAllByRole("listitem");
    expect(items[0]).toHaveTextContent("₹1.12L");
    expect(items[0]).toHaveTextContent("a month");
    expect(items[0]).toHaveTextContent("Hand journey A to a person after two repeats");
    // the conditions read in words, as the API writes them from the config's labels
    expect(items[0]).toHaveTextContent(
      "21% of the 7,076 transactions in the Journey A journey repeat a step twice or more; the 7,076 together lost ₹1.84L in November.",
    );
    expect(
      within(items[0]!).getByRole("link", { name: "See the 7,076 transactions" }),
    ).toHaveAttribute("href", "/transactions?industry=alpha_ops&period=2026-11&journey=journey_a");
    expect(items[1]).toHaveTextContent("Find out why errored rose on 22 November");
    expect(items[1]).toHaveTextContent("Errored runs at 2.9% on a normal day");
    expect(items[1]).toHaveTextContent("z-score of 4.1");
  });

  it("asks for data when the industry has none yet", async () => {
    server.use(...shellHandlers({ dims: dimensions({ months: [] }) }));
    renderApp("/?industry=alpha_ops");
    expect(await screen.findByText("No transactions scored yet")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Upload a CSV" })).toBeInTheDocument();
  });

  it("keeps the page when one region fails", async () => {
    serve();
    server.use(http.get(`${API}/roi/outcomes`, () => HttpResponse.json({}, { status: 500 })));
    renderApp("/?industry=alpha_ops&period=2026-11");
    expect(await screen.findByText("Outcomes didn’t load")).toBeInTheDocument();
    expect(await screen.findByText("₹6.78L")).toBeInTheDocument();
  });
});
