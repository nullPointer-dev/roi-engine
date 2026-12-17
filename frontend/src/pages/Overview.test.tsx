import { screen, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";

import {
  API,
  dataQuality,
  dimensions,
  outcomes,
  shellHandlers,
  summary,
  timeseries,
} from "../test/fixtures";
import { renderApp } from "../test/render";
import { server } from "../test/server";
import { MINUS } from "../lib/format";

function serve() {
  server.use(
    ...shellHandlers(),
    http.get(`${API}/roi/summary`, () => HttpResponse.json(summary())),
    http.get(`${API}/roi/outcomes`, () => HttpResponse.json(outcomes())),
    http.get(`${API}/roi/timeseries`, () => HttpResponse.json(timeseries())),
    http.get(`${API}/data-quality`, () => HttpResponse.json(dataQuality())),
  );
}

describe("overview", () => {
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
    expect(within(statement).getByText("Reconciled to invoices")).toBeInTheDocument();
    expect(within(statement).getByText("Scored with alpha_ops config v2")).toBeInTheDocument();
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
    expect(order).toEqual(["Success", "Looped", "Errored"]);
  });

  it("titles the trend with the day that fell", async () => {
    serve();
    renderApp("/?industry=alpha_ops&period=2026-11");
    expect(
      await screen.findByRole("heading", { name: "Net return fell to ₹9.6K on 22 November" }),
    ).toBeInTheDocument();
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
