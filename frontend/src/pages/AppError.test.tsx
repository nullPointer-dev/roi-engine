import { render, screen, waitFor } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router";
import { describe, expect, it, vi } from "vitest";

import { isDay } from "../lib/dates";
import { API, receipt, row, shellHandlers } from "../test/fixtures";
import { renderApp, search } from "../test/render";
import { server } from "../test/server";
import { AppError } from "./AppError";
import { http, HttpResponse } from "msw";

describe("malformed URLs and the error page", () => {
  it("knows a real day", () => {
    expect(isDay("2026-11-30")).toBe(true);
    expect(isDay("2026-13-45")).toBe(false);
    expect(isDay("2026-02-30")).toBe(false);
    expect(isDay("soon")).toBe(false);
  });

  it("drops a malformed date from the URL instead of crashing", async () => {
    const seen: URLSearchParams[] = [];
    server.use(
      ...shellHandlers(),
      http.get(`${API}/transactions`, ({ request }) => {
        seen.push(new URL(request.url).searchParams);
        return HttpResponse.json({ items: [row("t-1")], total: 1, next_cursor: null });
      }),
      http.get(`${API}/transactions/:id`, ({ params }) =>
        HttpResponse.json(receipt(String(params.id))),
      ),
    );
    const { router } = renderApp("/transactions?industry=alpha_ops&period=2026-11&from=2026-13-45");
    expect(await screen.findByRole("button", { name: "t-1" })).toBeInTheDocument();
    await waitFor(() => expect(search(router).get("from")).toBeNull());
    expect(seen.every((q) => q.get("from") !== "2026-13-45")).toBe(true);
    expect(screen.queryByText(/Also filtered by/)).not.toBeInTheDocument();
  });

  it("catches anything that escapes a page with a Coral error page, not a stack trace", async () => {
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    function Broken(): never {
      throw new RangeError("Invalid time value");
    }
    const router = createMemoryRouter([
      { path: "/", element: <Broken />, errorElement: <AppError /> },
    ]);
    render(<RouterProvider router={router} />);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("This page couldn’t be shown");
    expect(alert).toHaveTextContent("Invalid time value");
    expect(screen.getByRole("link", { name: "Go to the overview" })).toHaveAttribute("href", "/");
    expect(screen.queryByText(/at Broken/)).not.toBeInTheDocument();
  });
});
