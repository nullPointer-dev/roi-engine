import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";

import { API, dataQuality, reconciliation, shellHandlers, totals } from "../test/fixtures";
import { renderApp } from "../test/render";
import { server } from "../test/server";

function serve(posts: { url: URL; body: unknown }[] = []) {
  const recon = reconciliation(["2026-11", "2026-12"]);
  const december = recon.periods[1];
  if (december)
    december.pools = december.pools.map((p) => ({
      ...p,
      actual: null,
      idle: null,
      coverage: null,
    }));
  server.use(
    ...shellHandlers({ recon }),
    http.get(`${API}/roi/teams`, () =>
      HttpResponse.json({
        industry: "alpha_ops",
        currency: "INR",
        split: "cost_share",
        rows: [
          { team: "team_l1", totals: totals({ infra: 0, labour: 261000, value: 184000 }) },
          { team: "team_ops", totals: totals({ infra: 136000, labour: 0, value: 652000 }) },
        ],
        total: totals({ infra: 136000, labour: 261000, value: 836000 }),
      }),
    ),
    http.get(`${API}/data-quality`, () => HttpResponse.json(dataQuality())),
    http.post(`${API}/actuals`, async ({ request }) => {
      posts.push({ url: new URL(request.url), body: await request.json() });
      return HttpResponse.json([recon], { status: 201 });
    }),
    http.post(`${API}/reconciliation/true-up`, ({ request }) => {
      posts.push({ url: new URL(request.url), body: null });
      return HttpResponse.json(recon);
    }),
  );
  return posts;
}

describe("costs", () => {
  it("reconciles the period's bills with idle capacity on its own line", async () => {
    serve();
    renderApp("/costs?industry=alpha_ops&period=2026-11");
    const heading = await screen.findByRole("heading", { name: /is idle capacity$/ });
    expect(heading).toHaveTextContent("₹500.00 of Team L1 payroll is idle capacity");
    const recon = screen.getByRole("region", { name: heading.textContent ?? "" });
    expect(within(recon).getByText("Final, reconciled to bills")).toBeInTheDocument();
    expect(within(recon).getByText("capacity, by Team L1 time")).toBeInTheDocument();
    expect(within(recon).getByText("Idle capacity")).toBeInTheDocument();
    expect(
      screen.getByText(/November is final; December is estimated until its bills arrive/),
    ).toBeInTheDocument();
  });

  it("says an estimated month is estimated, not that it matches a bill", async () => {
    serve();
    renderApp("/costs?industry=alpha_ops&period=2026-12");
    expect(await screen.findByText(/Estimated until the bills arrive/)).toBeInTheDocument();
    expect(
      screen.queryByText(/Allocated plus idle always equals the bill/),
    ).not.toBeInTheDocument();
  });

  it("states the team value split and links each team to its transactions", async () => {
    serve();
    renderApp("/costs?industry=alpha_ops&period=2026-11");
    expect(
      await screen.findByRole("heading", {
        name: "Team L1 carries 66% of the cost and loses money on it",
      }),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/shared across its teams in proportion to their cost/),
    ).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Team L1" })).toHaveAttribute(
      "href",
      "/transactions?industry=alpha_ops&period=2026-11&team=team_l1",
    );
    expect(
      screen.getByRole("heading", { name: "99.2% of transactions fully costed" }),
    ).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "96" })).toHaveAttribute(
      "href",
      "/transactions?industry=alpha_ops&period=2026-11&status=needs_review",
    );
  });

  it("runs a true-up on the stored bills without posting them again", async () => {
    const posts = serve();
    renderApp("/costs?industry=alpha_ops&period=2026-11");
    await userEvent.click(await screen.findByRole("button", { name: "Run true-up" }));
    await waitFor(() => expect(posts).toHaveLength(1));
    expect(posts[0]?.url.pathname).toBe("/api/reconciliation/true-up");
    expect(Object.fromEntries(posts[0]?.url.searchParams ?? [])).toEqual({
      industry: "alpha_ops",
      period: "2026-11",
      on: "true",
    });
  });

  it("uploads bills for the period on screen", async () => {
    const posts = serve();
    renderApp("/costs?industry=alpha_ops&period=2026-11");
    await userEvent.click(await screen.findByRole("button", { name: "Upload bills" }));
    const dialog = await screen.findByRole("dialog", { name: "Upload bills" });
    await userEvent.type(
      within(dialog).getByLabelText("Or paste them"),
      "pool,amount{enter}team_l1_payroll,310000",
    );
    await userEvent.click(within(dialog).getByRole("button", { name: "Record bills" }));
    expect(await within(dialog).findByRole("status")).toHaveTextContent("1 bill recorded.");
    expect(posts[0]?.body).toEqual([
      {
        industry: "alpha_ops",
        period: "2026-11",
        pool: "team_l1_payroll",
        amount: 310000,
        currency: null,
        capacity_units: null,
      },
    ]);
  });

  it("lists every problem the API reports", async () => {
    serve();
    server.use(
      http.post(`${API}/actuals`, () =>
        HttpResponse.json(
          { detail: "bad bills", problems: ["[0] unknown pool 'x'"] },
          { status: 422 },
        ),
      ),
    );
    renderApp("/costs?industry=alpha_ops&period=2026-11");
    await userEvent.click(await screen.findByRole("button", { name: "Upload bills" }));
    const dialog = await screen.findByRole("dialog", { name: "Upload bills" });
    await userEvent.type(within(dialog).getByLabelText("Or paste them"), "pool,amount{enter}x,1");
    await userEvent.click(within(dialog).getByRole("button", { name: "Record bills" }));
    expect(await within(dialog).findByRole("alert")).toHaveTextContent("[0] unknown pool 'x'");
  });
});
