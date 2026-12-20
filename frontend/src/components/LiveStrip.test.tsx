import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  API,
  dataQuality,
  insights,
  outcomes,
  shellHandlers,
  summary,
  timeseries,
} from "../test/fixtures";
import { renderApp, search } from "../test/render";
import { server } from "../test/server";

/** A stand-in for the browser's EventSource: the test sends the server's events. */
class FakeSource {
  static all: FakeSource[] = [];
  url: string;
  closed = false;
  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;
  private handlers = new Map<string, ((e: MessageEvent<string>) => void)[]>();
  constructor(url: string) {
    this.url = url;
    FakeSource.all.push(this);
  }
  addEventListener(name: string, fn: (e: MessageEvent<string>) => void) {
    this.handlers.set(name, [...(this.handlers.get(name) ?? []), fn]);
  }
  close() {
    this.closed = true;
  }
  send(name: string, data: unknown) {
    for (const fn of this.handlers.get(name) ?? [])
      fn(new MessageEvent(name, { data: JSON.stringify(data) }));
  }
}

function txn(id: string, net: number, status = "final", outcome = "success") {
  return {
    transaction_id: id,
    industry: "alpha_ops",
    ts: "2026-12-18T09:00:00+00:00",
    outcome,
    custom_label: null,
    status,
    method: "rule",
    cost_to_serve: 20,
    net_value: net,
    roi: net / 20,
    currency: "INR",
  };
}

let summaries = 0;

function serve() {
  summaries = 0;
  server.use(
    ...shellHandlers(),
    http.get(`${API}/roi/summary`, () => {
      summaries += 1;
      return HttpResponse.json(summary());
    }),
    http.get(`${API}/roi/outcomes`, () => HttpResponse.json(outcomes())),
    http.get(`${API}/roi/timeseries`, () => HttpResponse.json(timeseries())),
    http.get(`${API}/data-quality`, () => HttpResponse.json(dataQuality())),
    http.get(`${API}/insights`, () => HttpResponse.json(insights())),
  );
}

describe("live mode", () => {
  beforeEach(() => {
    FakeSource.all = [];
    vi.stubGlobal("EventSource", FakeSource);
    vi.useFakeTimers({ shouldAdvanceTime: true, now: new Date("2026-12-18T09:00:00Z") });
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("is a top-bar toggle kept across tabs, which opens the industry's stream", async () => {
    serve();
    const { router } = renderApp("/?industry=alpha_ops&period=2026-11");
    const live = await screen.findByRole("button", { name: "Live" });
    expect(live).toHaveAttribute("aria-pressed", "false");
    expect(FakeSource.all).toHaveLength(0);
    await userEvent.click(live);
    expect(search(router).get("live")).toBe("1");
    expect(screen.getByRole("button", { name: "Live" })).toHaveAttribute("aria-pressed", "true");
    await waitFor(() => expect(FakeSource.all).toHaveLength(1));
    expect(FakeSource.all[0]!.url).toBe("/api/stream?industry=alpha_ops");
    const nav = screen.getByRole("navigation", { name: "Sections" });
    expect(within(nav).getByRole("link", { name: "Flows" }).getAttribute("href")).toContain(
      "live=1",
    );
    await userEvent.click(screen.getByRole("button", { name: "Live" }));
    expect(FakeSource.all[0]!.closed).toBe(true);
  });

  it("shows this session's live transactions on Overview and says where they count", async () => {
    serve();
    renderApp("/?industry=alpha_ops&period=2026-11&live=1");
    expect(
      await screen.findByRole("heading", {
        name: "Live: waiting for Alpha ops’s first transaction",
      }),
    ).toBeInTheDocument();
    await waitFor(() => expect(FakeSource.all).toHaveLength(1));
    const source = FakeSource.all[0]!;
    act(() => {
      source.onopen?.();
      source.send("transaction", txn("live-a", 30));
      source.send("transaction", txn("live-b", -50, "needs_review", "wrong"));
    });
    const strip = await screen.findByRole("region", {
      name: "Live: 2 transactions this session, −₹20.00 net return",
    });
    expect(
      within(strip).getByText(/Live transactions are dated now, so they count in December/),
    ).toBeInTheDocument();
    expect(within(strip).getByRole("link", { name: "Show December" })).toBeInTheDocument();
    expect(within(strip).getByText("−50%")).toBeInTheDocument(); // −20 over 40: ROI
    const latest = within(strip).getByRole("list", { name: "Latest live transactions" });
    const first = within(latest).getAllByRole("link")[0]!;
    expect(first).toHaveTextContent("Wrong, waiting for the judge or a person");
    expect(first.getAttribute("href")).toContain("txn=live-b");
    expect(first.getAttribute("href")).toContain("period=2026-12");
    // the judge decides it while we watch: the strip changes from waiting to decided
    act(() => source.send("update", { ...txn("live-b", 10, "final", "wrong"), method: "judge" }));
    expect(await within(strip).findByText("Wrong, decided by the judge")).toBeInTheDocument();
  });

  it("says when the demo clock stamps live transactions on the seeded last day", async () => {
    serve();
    renderApp("/?industry=alpha_ops&period=2026-12&live=1");
    await waitFor(() => expect(FakeSource.all).toHaveLength(1));
    const source = FakeSource.all[0]!;
    act(() => {
      source.send("hello", { industry: "alpha_ops", rate: 0.3, demo_day: "2026-12-15" });
      source.send("transaction", txn("live-a", 30));
    });
    expect(
      await screen.findByText(
        /stamped on 15 December at the current time of day \(the demo clock\), so they count in December, the period shown here/,
      ),
    ).toBeInTheDocument();
  });

  it("refetches the page's figures at most every 5 seconds while transactions arrive", async () => {
    serve();
    renderApp("/?industry=alpha_ops&period=2026-11&live=1");
    await screen.findByRole("heading", { name: /Live: waiting/ });
    await waitFor(() => expect(summaries).toBeGreaterThan(0));
    const before = summaries;
    const source = FakeSource.all[0]!;
    act(() => source.send("transaction", txn("live-1", 5)));
    await waitFor(() => expect(summaries).toBeGreaterThan(before)); // the first refetches
    const once = summaries;
    act(() => {
      source.send("transaction", txn("live-2", 5));
      source.send("transaction", txn("live-3", 5));
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1000);
    });
    expect(summaries).toBe(once); // not yet: within 5 s of the last refetch
    await act(async () => {
      await vi.advanceTimersByTimeAsync(4500);
    });
    await waitFor(() => expect(summaries).toBeGreaterThan(once)); // one more, after 5 s
  });
});
