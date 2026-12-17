import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";

import { API, dataQuality, mlMetrics, reviewQueue, shellHandlers } from "../test/fixtures";
import { renderApp } from "../test/render";
import { server } from "../test/server";

function serve(posts: { url: string; body: unknown }[] = [], metrics = mlMetrics()) {
  server.use(
    ...shellHandlers(),
    http.get(`${API}/ml/metrics`, () => HttpResponse.json(metrics)),
    http.get(`${API}/review`, () => HttpResponse.json(reviewQueue())),
    http.get(`${API}/data-quality`, () => HttpResponse.json(dataQuality({ needs_review: 2 }))),
    http.post(`${API}/review/:id`, async ({ request }) => {
      posts.push({ url: request.url, body: await request.json() });
      return HttpResponse.json({});
    }),
  );
  return posts;
}

describe("review", () => {
  it("shows who decided, the hardest class and the costliest mistake", async () => {
    serve();
    renderApp("/review?industry=alpha_ops&period=2026-11");
    expect(await screen.findByText("94.3%")).toBeInTheDocument();
    expect(screen.getByText("86.4%")).toBeInTheDocument(); // 864 of 1,000 decided by a rule
    expect(
      screen.getByRole("heading", { name: "Wrong is the hardest outcome to catch" }),
    ).toBeInTheDocument();
    const cm = screen.getByRole("region", {
      name: "22 transactions that ended wrong were scored as success",
    });
    expect(within(cm).getByText("22")).toHaveClass("cm-flag");
    expect(within(cm).getByText("788")).toHaveClass("cm-4");
  });

  it("labels a decision from the queue, and counts what waits on the tab", async () => {
    const posts = serve();
    renderApp("/review?industry=alpha_ops&period=2026-11");
    const queue = await screen.findByRole("region", { name: "Waiting for a person" });
    expect(
      await within(queue).findByText(/2 transactions under the 0.60 confidence line/),
    ).toBeInTheDocument();
    expect(within(queue).getByText(/412 labels so far/)).toBeInTheDocument();
    await userEvent.click(within(queue).getAllByRole("button", { name: "Mark success" })[0]!);
    await waitFor(() => expect(posts).toHaveLength(1));
    expect(posts[0]?.url).toContain("/review/r-1");
    expect(posts[0]?.body).toEqual({ outcome: "success", tenant: "default" });
    const tab = screen.getByRole("link", { name: /Review/ });
    expect(within(tab).getByLabelText("2 waiting")).toBeInTheDocument();
  });

  it("says so when no classifier has been evaluated", async () => {
    serve([], mlMetrics({ evaluation: null }));
    renderApp("/review?industry=alpha_ops&period=2026-11");
    expect(
      (await screen.findAllByText("No classifier evaluated for Alpha ops yet")).length,
    ).toBeGreaterThan(0);
  });
});
