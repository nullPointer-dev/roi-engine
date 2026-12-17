import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";

import { API, config, dimensions, shellHandlers } from "../test/fixtures";
import { renderApp, search } from "../test/render";
import { server } from "../test/server";

describe("shell", () => {
  it("lists industries from the config store and defaults to the latest billed month", async () => {
    server.use(...shellHandlers());
    const { router } = renderApp("/");
    const industry = await screen.findByRole("combobox", { name: "Industry" });
    expect(
      within(industry)
        .getAllByRole("option")
        .map((o) => o.textContent),
    ).toEqual(["Alpha ops", "Beta ops"]);
    // December has data but no bills yet, so November is the default.
    await waitFor(() => expect(search(router).get("period")).toBe("2026-11"));
    expect(search(router).get("industry")).toBe("alpha_ops");
    const period = screen.getByRole("combobox", { name: "Period" });
    expect(period).toHaveDisplayValue("November 2026");
  });

  it("labels a month that ends early as month to date, and ends its range there", async () => {
    server.use(...shellHandlers());
    renderApp("/?industry=alpha_ops&period=2026-12");
    const period = await screen.findByRole("combobox", { name: "Period" });
    expect(
      within(period)
        .getAllByRole("option")
        .map((o) => o.textContent),
    ).toEqual(["December to date", "November 2026", "October 2026"]);
    expect(await screen.findByText(/transactions from 1 to 15 December 2026/)).toBeInTheDocument();
  });

  it("keeps the global filters on every tab and marks the current one", async () => {
    server.use(...shellHandlers());
    renderApp("/costs?industry=alpha_ops&period=2026-10");
    await screen.findByRole("combobox", { name: "Industry" });
    const nav = screen.getByRole("navigation", { name: "Sections" });
    const costs = within(nav).getByRole("link", { name: "Costs" });
    expect(costs).toHaveAttribute("aria-current", "page");
    expect(within(nav).getByRole("link", { name: "Overview" })).toHaveAttribute(
      "href",
      "/?industry=alpha_ops&period=2026-10",
    );
  });

  it("drops page filters when the industry changes", async () => {
    server.use(...shellHandlers());
    const { router } = renderApp(
      "/transactions?industry=alpha_ops&period=2026-11&journey=journey_a",
    );
    const industry = await screen.findByRole("combobox", { name: "Industry" });
    await userEvent.selectOptions(industry, "beta_ops");
    await waitFor(() => expect(search(router).get("industry")).toBe("beta_ops"));
    expect(search(router).get("journey")).toBeNull();
  });

  it("shows the empty state when no industry is published", async () => {
    server.use(...shellHandlers({ configs: [config({ published: false })] }));
    renderApp("/");
    expect(await screen.findByText("No industries configured yet")).toBeInTheDocument();
  });

  it("shows the error state with a retry when the API is down", async () => {
    server.use(
      http.get(`${API}/configs`, () => HttpResponse.json({ detail: "boom" }, { status: 500 })),
    );
    renderApp("/");
    const alert = await screen.findByRole("alert");
    expect(within(alert).getByText("Industries didn’t load")).toBeInTheDocument();
    expect(within(alert).getByRole("button", { name: "Try again" })).toBeInTheDocument();
  });

  it("disables the period select for an industry with no data yet", async () => {
    server.use(...shellHandlers({ dims: dimensions({ months: [] }) }));
    renderApp("/");
    const period = await screen.findByRole("combobox", { name: "Period" });
    expect(period).toBeDisabled();
  });
});
