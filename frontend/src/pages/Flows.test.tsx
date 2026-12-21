import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";

import { API, dataQuality, flows, shellHandlers } from "../test/fixtures";
import { renderApp } from "../test/render";
import { server } from "../test/server";

function serve(body: object = flows(), status = 200) {
  const seen: URL[] = [];
  server.use(
    ...shellHandlers(),
    http.get(`${API}/data-quality`, () => HttpResponse.json(dataQuality())),
    http.get(`${API}/roi/flows`, ({ request }) => {
      seen.push(new URL(request.url));
      return HttpResponse.json(body, { status });
    }),
  );
  return seen;
}

describe("the sankey's labels", () => {
  it("move apart instead of overlapping, with room for the last one", async () => {
    server.use(
      ...shellHandlers(),
      http.get(`${API}/roi/flows`, () => HttpResponse.json(flows())),
      http.get(`${API}/data-quality`, () => HttpResponse.json(dataQuality())),
    );
    renderApp("/flows?industry=alpha_ops&period=2026-11");
    const chart = await screen.findByTestId("chart");
    const option = JSON.parse(chart.getAttribute("data-option") ?? "{}");
    const series = option.series[0];
    expect(series.type).toBe("sankey");
    expect(series.labelLayout).toEqual({ moveOverlap: "shiftY" });
    expect(series.bottom).toBeGreaterThanOrEqual(36);
    // nodes at least a two-line label apart
    expect(series.nodeGap).toBeGreaterThanOrEqual(2 * series.label.lineHeight);
  });
});

describe("flows", () => {
  it("titles the Sankey from the data and counts what is provisional", async () => {
    const seen = serve();
    renderApp("/flows?industry=alpha_ops&period=2026-11");
    expect(
      await screen.findByRole("heading", {
        name: "Journey A sends ₹8K of cost straight into loops",
      }),
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        /15 of November’s 225 transactions \(6.7%\) are provisional, waiting for the judge or a person/,
      ),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("img", { name: /Sankey of November’s cost to serve/ }),
    ).toBeInTheDocument();
    expect(seen[0]!.searchParams.get("industry")).toBe("alpha_ops");
    expect(seen[0]!.searchParams.get("from")).toBe("2026-11-01");
  });

  it("switches to net return, with the title and legend that go with it", async () => {
    serve();
    renderApp("/flows?industry=alpha_ops&period=2026-11");
    await screen.findByRole("heading", { name: /straight into loops/ });
    await userEvent.click(screen.getByRole("button", { name: "Net return" }));
    expect(
      await screen.findByRole("heading", { name: "Journey A ending in loops loses ₹20K net" }),
    ).toBeInTheDocument();
    expect(screen.getByText("Loses money")).toBeInTheDocument();
    // the same sentence in every mode
    expect(
      screen.getByText(/15 of November’s 225 transactions \(6.7%\) are provisional/),
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Net return" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
  });

  it("ranks the leaks, and every row opens Transactions, provisional ones apart", async () => {
    serve();
    renderApp("/flows?industry=alpha_ops&period=2026-11");
    const panel = await screen.findByRole("region", {
      name: /Journey A ending as looped is the biggest leak/,
    });
    const rows = within(panel).getAllByRole("row").slice(1);
    expect(rows).toHaveLength(3);
    const first = rows[0]!;
    expect(first).toHaveTextContent("Looped");
    expect(first).toHaveTextContent("−₹20,000.00");
    expect(within(first).getByRole("link", { name: "40" })).toHaveAttribute(
      "href",
      "/transactions?industry=alpha_ops&period=2026-11&journey=journey_a&outcome=looped",
    );
    expect(
      within(first).getByRole("link", {
        name: "6 provisional, waiting for the judge or a person",
      }),
    ).toHaveAttribute(
      "href",
      "/transactions?industry=alpha_ops&period=2026-11&journey=journey_a&outcome=looped&status=needs_review",
    );
    // a leak with nothing provisional has no link to an empty list
    expect(within(rows[1]!).queryByRole("link", { name: /provisional/ })).toBeNull();
  });

  it("is the second tab", async () => {
    serve();
    renderApp("/flows?industry=alpha_ops&period=2026-11");
    const nav = await screen.findByRole("navigation", { name: "Sections" });
    const tabs = within(nav)
      .getAllByRole("link")
      .map((a) => a.textContent);
    expect(tabs.slice(0, 2)).toEqual(["Overview", "Flows"]);
  });

  it("has empty and error states", async () => {
    serve(flows({ rows: [], provisional: 0 }));
    renderApp("/flows?industry=alpha_ops&period=2026-11");
    expect(await screen.findByText("No transactions in November")).toBeInTheDocument();
    expect(screen.getByText("Nothing lost money in this period")).toBeInTheDocument();
  });

  it("says when the flows fail to load, with a retry", async () => {
    serve({ detail: "boom" }, 500);
    renderApp("/flows?industry=alpha_ops&period=2026-11");
    expect(await screen.findByText("Flows didn’t load")).toBeInTheDocument();
    expect(screen.getByText("Leaks didn’t load")).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "Try again" })).toHaveLength(2);
  });
});
