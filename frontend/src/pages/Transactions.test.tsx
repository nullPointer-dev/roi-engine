import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { delay, http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";

import { MINUS } from "../lib/format";
import { API, receipt, row, shellHandlers } from "../test/fixtures";
import { renderApp, search } from "../test/render";
import { server } from "../test/server";

function bandsOut() {
  const band = (lo: number, outcome: string, count: number, net: number) => ({
    lo,
    hi: lo + 10,
    count,
    net,
    by_outcome: { [outcome]: { count, net } },
    open_low: false,
    open_high: false,
  });
  return {
    industry: "alpha_ops",
    currency: "INR",
    width: 10,
    bands: [
      band(-100, "looped", 40, -3800),
      band(-10, "no_answer", 5, -20),
      band(0, "success", 0, 0),
      band(60, "success", 90, 5600),
    ],
    made: { count: 90, net: 5600, successes: 90 },
    lost: { count: 45, net: -3820, successes: 0 },
    leak: { outcome: "looped", net: -3800, share: 0.995 },
    net: 1780,
    cost: 900,
    roi: 1.98,
    p1: -100,
    p99: 70,
  };
}

/** The receipt's step for one decider (Rules, Classifier, Judge, Person), as its text. */
async function stepText(title: string): Promise<string> {
  const steps = await screen.findByRole("list", { name: "How it was decided" });
  const item = within(steps)
    .getAllByRole("listitem")
    .find((li) => li.querySelector(".step__h")?.firstChild?.textContent === title);
  return item?.textContent ?? "";
}

function serve(seen: URLSearchParams[] = []) {
  server.use(
    ...shellHandlers(),
    http.get(`${API}/transactions`, async ({ request }) => {
      const q = new URL(request.url).searchParams;
      seen.push(q);
      if (q.get("journey") === "journey_b") {
        return HttpResponse.json({ items: [], total: 0, next_cursor: null });
      }
      if (q.get("outcome") === "looped") {
        // slower than the list on screen, as a real filter change can be
        await delay(150);
        return HttpResponse.json({
          items: [row("t-loop-1", { outcome: "looped" })],
          total: 1,
          next_cursor: null,
        });
      }
      const page = q.get("cursor") ? 2 : 1;
      return HttpResponse.json({
        items: [
          row(`t-${page}-1`),
          row(`t-${page}-2`, {
            outcome: "success",
            status: "needs_review",
            method: "ml",
            roi: 5.77,
            cost_to_serve: 6.2,
            outcome_value: 42,
            net_value: 35.8,
          }),
        ],
        total: 25,
        next_cursor: page === 1 ? "MTA=" : null,
      });
    }),
    http.get(`${API}/transactions/bands`, () => HttpResponse.json(bandsOut())),
    http.get(`${API}/transactions/:id`, ({ params }) =>
      HttpResponse.json(receipt(String(params.id))),
    ),
  );
  return seen;
}

describe("transactions", () => {
  it("lists transactions in a full-width ledger, and opens a receipt in place under its row", async () => {
    serve();
    const { router } = renderApp("/transactions?industry=alpha_ops&period=2026-11");
    const row = await screen.findByRole("button", { name: /^t-1-1,/ });
    const heads = [...document.querySelectorAll(".lg__cols span")].map((h) => h.textContent);
    expect(heads).toEqual([
      "Time",
      "Transaction",
      "Journey, channel",
      "Ended as",
      "Decided by",
      "Worth, cost and net",
      "Net",
      "ROI",
      "",
    ]);
    expect(row).toHaveTextContent(`${MINUS}412%`);
    expect(screen.getByRole("button", { name: /^t-1-2,/ })).toHaveTextContent("Needs the judge");
    // no receipt opens by itself, and there is no side dock
    expect(search(router).get("txn")).toBeNull();
    expect(row).toHaveAttribute("aria-expanded", "false");
    await userEvent.click(row);
    await waitFor(() => expect(search(router).get("txn")).toBe("t-1-1"));
    const rcpt = await screen.findByRole("region", { name: "Receipt for t-1-1" });
    expect(row).toHaveAttribute("aria-expanded", "true");
    expect(rcpt.closest("li.slip")).toHaveClass("is-open");
    expect(rcpt.closest("ol.lg__rows")).not.toBeNull(); // in place, inside the list
    expect(document.querySelector(".dock, .dock-wrap")).toBeNull();
    // the band: net return, ROI, cost to serve, value or penalty; then the meta
    const band = rcpt.querySelector(".rcpt__band")!;
    expect(band).toHaveTextContent(`${MINUS}₹158.48`);
    expect(within(rcpt).getByText("30 November 2026 at 18:42")).toBeInTheDocument();
    // where the money went: the value rule, each cost line, then net return
    const wf = within(rcpt).getByRole("region", { name: "Where the money went" });
    expect(within(wf).getByText("Any type, looped, on Phone")).toBeInTheDocument();
    expect(within(wf).getByText("Handle time")).toBeInTheDocument();
    expect(
      within(wf).getByText("3.2 min × ₹8.40; labour, allocated; owned by Team L1"),
    ).toBeInTheDocument();
    expect(within(wf).getByText("Model tokens")).toBeInTheDocument();
    expect(within(wf).getByText("Net return")).toBeInTheDocument();
    expect(within(wf).getByText("Waste: ₹19.70 spent after the loop began.")).toBeInTheDocument();
    expect(await stepText("Rules")).toMatch(
      /Score: 0.91 \(at least 0.85 needed\)\. Rule 2 of 6, repeat_rule\. It closed on its terminal event\./,
    );
    // every signal, collapsed; lists stay out
    expect(within(rcpt).getByText(/^All signals \(\d+\)$/)).toBeInTheDocument();
    expect(within(rcpt).getByText("handle_minutes")).toBeInTheDocument();
    expect(within(rcpt).queryByText("turns")).not.toBeInTheDocument();
    expect(within(rcpt).getByText(/sha a91f2c3, on _shared\/prices@v1/)).toBeInTheDocument();
    expect(within(rcpt).getByText("Ingest: looped, v2")).toBeInTheDocument();
  });

  it("sends the filters to the API with the period, and maps needs review to status", async () => {
    const seen = serve();
    const { router } = renderApp("/transactions?industry=alpha_ops&period=2026-11");
    await screen.findByRole("button", { name: /^t-1-1,/ });
    await userEvent.selectOptions(
      screen.getByRole("combobox", { name: "Ended as" }),
      "needs_review",
    );
    await waitFor(() => expect(search(router).get("status")).toBe("needs_review"));
    const last = seen.at(-1);
    expect(last?.get("status")).toBe("needs_review");
    expect(last?.get("outcome")).toBeNull();
    expect(last?.get("from")).toBe("2026-11-01");
    expect(last?.get("to")).toBe("2026-11-30");
  });

  it("states drill-down filters the bar does not show", async () => {
    serve();
    renderApp(
      "/transactions?industry=alpha_ops&period=2026-11&handling_mode=ai_only&week=2026-11-09",
    );
    expect(
      await screen.findByText(/Also filtered by handled by AI only, week of 9 November/),
    ).toBeInTheDocument();
  });

  it("states the outcome when a drill-down asks for provisional ones of it", async () => {
    const seen: URLSearchParams[] = [];
    serve(seen);
    renderApp(
      "/transactions?industry=alpha_ops&period=2026-11&journey=journey_a&outcome=looped&status=needs_review",
    );
    expect(await screen.findByText(/Also filtered by ended as Looped/)).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Ended as" })).toHaveValue("needs_review");
    await waitFor(() => expect(seen.length).toBeGreaterThan(0));
    const last = seen.at(-1)!;
    expect([last.get("outcome"), last.get("status")]).toEqual(["looped", "needs_review"]);
  });

  it("closes the receipt when a filter changes", async () => {
    serve();
    const { router } = renderApp("/transactions?industry=alpha_ops&period=2026-11&txn=t-1-1");
    await screen.findByRole("region", { name: "Receipt for t-1-1" });
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Ended as" }), "looped");
    await waitFor(() => expect(search(router).get("txn")).toBeNull());
    expect(screen.queryByRole("complementary", { name: "Receipt" })).toBeNull();
  });

  it("opens from the URL, swaps on another row, and closes with Esc or the close button", async () => {
    serve();
    const { router } = renderApp("/transactions?industry=alpha_ops&period=2026-11&txn=t-1-1");
    await screen.findByRole("region", { name: "Receipt for t-1-1" });
    // one open at a time: another row swaps it
    const other = await screen.findByRole("button", { name: /^t-1-2,/ });
    await userEvent.click(other);
    await screen.findByRole("region", { name: "Receipt for t-1-2" });
    expect(screen.queryByRole("region", { name: "Receipt for t-1-1" })).toBeNull();
    expect(other).toHaveAttribute("aria-expanded", "true");
    // Esc closes it, and focus goes back to the row
    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(search(router).get("txn")).toBeNull());
    expect(screen.queryByRole("region", { name: /^Receipt for/ })).toBeNull();
    await waitFor(() => expect(screen.getByRole("button", { name: /^t-1-2,/ })).toHaveFocus());
    // a second click on the open row, and the receipt's Close, close it too
    await userEvent.click(screen.getByRole("button", { name: /^t-1-1,/ }));
    await screen.findByRole("region", { name: "Receipt for t-1-1" });
    await userEvent.click(screen.getByRole("button", { name: /^t-1-1,/ }));
    await waitFor(() => expect(search(router).get("txn")).toBeNull());
    await userEvent.click(screen.getByRole("button", { name: /^t-1-1,/ }));
    await screen.findByRole("region", { name: "Receipt for t-1-1" });
    await userEvent.click(screen.getByRole("button", { name: "Close" }));
    await waitFor(() => expect(search(router).get("txn")).toBeNull());
  });

  it("lists a band's transactions when a band of the money strip is clicked", async () => {
    const seen: URLSearchParams[] = [];
    serve(seen);
    const { router } = renderApp("/transactions?industry=alpha_ops&period=2026-11");
    const strip = await screen.findByRole("region", { name: /money was made and lost$/ });
    expect(within(strip).getByText("Made money")).toBeInTheDocument();
    expect(within(strip).getAllByText(/^Looped alone: /).length).toBeGreaterThan(0);
    const loop = within(strip).getByRole("button", { name: /^−₹100 to −₹90: 40 transactions/ });
    await userEvent.click(loop);
    await waitFor(() => expect(search(router).get("net_min")).toBe("-100"));
    expect(search(router).get("net_max")).toBe("-90");
    expect(loop).toHaveAttribute("aria-pressed", "true");
    await waitFor(() =>
      expect(seen.some((q) => q.get("net_min") === "-100" && q.get("net_max") === "-90")).toBe(
        true,
      ),
    );
    expect(screen.getByText("Net −₹100 to −₹90")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Clear the band filter" }));
    await waitFor(() => expect(search(router).get("net_min")).toBeNull());
  });

  it("orders the ledger from the order control, by the list API's sort", async () => {
    const seen: URLSearchParams[] = [];
    serve(seen);
    const { router } = renderApp("/transactions?industry=alpha_ops&period=2026-11");
    await screen.findByRole("button", { name: /^t-1-1,/ });
    expect(screen.getByRole("heading", { name: "Newest first" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Biggest losses" }));
    await waitFor(() => expect(search(router).get("sort")).toBe("net"));
    expect(
      await screen.findByRole("heading", { name: "Biggest losses first" }),
    ).toBeInTheDocument();
    await waitFor(() => expect(seen.some((q) => q.get("sort") === "net")).toBe(true));
    await userEvent.click(screen.getByRole("button", { name: "Biggest returns" }));
    await waitFor(() => expect(search(router).get("sort")).toBe("-net"));
  });

  it("drops a deep-linked selection that the new filters leave out", async () => {
    serve();
    const { router } = renderApp("/transactions?industry=alpha_ops&period=2026-11&txn=t-1-2");
    const outcome = await screen.findByRole("combobox", { name: "Ended as" });
    await screen.findByRole("region", { name: "Receipt for t-1-2" });
    expect(search(router).get("txn")).toBe("t-1-2"); // kept on first load
    await userEvent.selectOptions(outcome, "looped");
    await waitFor(() => expect(search(router).get("txn")).toBeNull());
  });

  it("shows n/a, never None, for an ROI with no cost", async () => {
    serve();
    server.use(
      http.get(`${API}/transactions`, () =>
        HttpResponse.json({
          items: [row("t-free", { cost_to_serve: 0, roi: null, net_value: 0, outcome_value: 0 })],
          total: 1,
          next_cursor: null,
        }),
      ),
      http.get(`${API}/transactions/:id`, ({ params }) =>
        HttpResponse.json({ ...receipt(String(params.id)), roi: null }),
      ),
    );
    renderApp("/transactions?industry=alpha_ops&period=2026-11");
    const cell = await screen.findByRole("button", { name: /^t-free,/ });
    expect(cell).toHaveTextContent("n/a");
    await userEvent.click(cell);
    const rcpt = await screen.findByRole("region", { name: "Receipt for t-free" });
    expect(screen.queryByText("None")).toBeNull();
    const roi = [...rcpt.querySelectorAll(".rcpt__fig")].find(
      (d) => d.querySelector(".note")?.textContent === "ROI",
    );
    expect(roi?.querySelector(".fig")?.textContent).toBe("n/a");
  });

  it("states a day or a range in plain words, and counts one transaction in the singular", async () => {
    serve();
    server.use(
      http.get(`${API}/transactions`, () =>
        HttpResponse.json({ items: [row("t-only")], total: 1, next_cursor: null }),
      ),
    );
    const { unmount } = renderApp(
      "/transactions?industry=alpha_ops&period=2026-11&from=2026-11-22&to=2026-11-22",
    );
    expect(await screen.findByText(/^Also filtered to 22 November\.$/)).toBeInTheDocument();
    expect(await screen.findByText("1 of 1 transaction")).toBeInTheDocument();
    unmount();
    renderApp("/transactions?industry=alpha_ops&period=2026-11&from=2026-11-22&to=2026-11-25");
    expect(
      await screen.findByText(/^Also filtered from 22 November to 25 November\.$/),
    ).toBeInTheDocument();
  });

  it("asks the judge now for a transaction in the band, and shows who judged and when", async () => {
    serve();
    let judged = false;
    server.use(
      http.get(`${API}/transactions/:id`, ({ params }) =>
        HttpResponse.json({
          ...receipt(String(params.id)),
          ...(judged
            ? {
                status: "final",
                method: "judge",
                judge: {
                  model: "vendor/judge:free",
                  at: "2026-12-22T08:32:10+00:00",
                  live: true,
                  latency_s: 3.42,
                },
              }
            : { status: "needs_review", method: "ml", judge: null, judge_available: true }),
        }),
      ),
      http.post(`${API}/transactions/:id/judge`, () => {
        judged = true;
        return HttpResponse.json({ status: "judged", detail: null, receipt: null });
      }),
    );
    renderApp("/transactions?industry=alpha_ops&period=2026-11&txn=t-1-1");
    await screen.findByRole("button", { name: /^t-1-2,/ }); // the list, then its receipt
    await userEvent.click(await screen.findByRole("button", { name: "Ask the judge now" }));
    expect(
      await screen.findByText("Judged live on 22 Dec at 14:02 by vendor/judge:free in 3.4 s."),
    ).toBeInTheDocument();
    expect(screen.getByText(/^Decided by the judge, confidence/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Ask the judge now" })).toBeNull();
  });

  it("says a batch verdict came from the batch, and keeps waiting when the judge cannot answer", async () => {
    serve();
    server.use(
      http.get(`${API}/transactions/:id`, ({ params }) =>
        HttpResponse.json({
          ...receipt(String(params.id)),
          status: params.id === "t-1-1" ? "final" : "needs_review",
          method: params.id === "t-1-1" ? "judge" : "ml",
          judge:
            params.id === "t-1-1"
              ? { model: "vendor/judge:free", at: "2026-12-20", live: false, latency_s: null }
              : null,
          judge_available: true,
        }),
      ),
      http.post(`${API}/transactions/:id/judge`, () =>
        HttpResponse.json({
          status: "waiting",
          detail: "only 3 free requests left today (reserve 3)",
          receipt: null,
        }),
      ),
    );
    const { unmount } = renderApp("/transactions?industry=alpha_ops&period=2026-11&txn=t-1-1");
    await screen.findByRole("button", { name: /^t-1-2,/ });
    expect(
      await screen.findByText("Judged in the 20 Dec batch by vendor/judge:free."),
    ).toBeInTheDocument();
    unmount();
    renderApp("/transactions?industry=alpha_ops&period=2026-11&txn=t-1-2");
    await screen.findByRole("button", { name: /^t-1-1,/ });
    await userEvent.click(await screen.findByRole("button", { name: "Ask the judge now" }));
    expect(
      await screen.findByText(
        "Still waiting for the judge or a person: only 3 free requests left today (reserve 3).",
      ),
    ).toBeInTheDocument();
  });

  it("offers no Ask button where no judge can be asked, and disables it with the reason when paused", async () => {
    serve();
    server.use(
      http.get(`${API}/transactions/:id`, ({ params }) =>
        HttpResponse.json({
          ...receipt(String(params.id)),
          status: "needs_review",
          method: "ml",
          judge: null,
          // t-1-1 was scored by a config version without a judge: it waits for a person
          judge_available: params.id !== "t-1-1",
          outcome: "wrong",
          p_wrong: 0.45,
        }),
      ),
      http.get(`${API}/judge/status`, () =>
        HttpResponse.json({
          live: true,
          key_set: true,
          remaining: 3,
          limit: 50,
          used: 47,
          reserve: 3,
          max_per_hour: 20,
          sent_last_hour: 0,
          failed_last_hour: 0,
          pending: 0,
          stopped: "only 3 free requests left today (reserve 3)",
          ask_blocked: "only 3 free requests left today (reserve 3)",
        }),
      ),
    );
    const { unmount } = renderApp("/transactions?industry=alpha_ops&period=2026-11&txn=t-1-1");
    await screen.findByRole("button", { name: /^t-1-2,/ });
    // a leaning, not a decision: never "Decided by the ML classifier, confidence 0.45"
    expect(
      await screen.findByText(
        "Not decided yet: the ML classifier leans wrong (chance of wrong 0.45), so it waits for a person.",
      ),
    ).toBeInTheDocument();
    expect(screen.queryByText(/Decided by the ML classifier/)).toBeNull();
    expect(screen.queryByRole("button", { name: "Ask the judge now" })).toBeNull();
    unmount();
    renderApp("/transactions?industry=alpha_ops&period=2026-11&txn=t-1-2");
    await screen.findByRole("button", { name: /^t-1-1,/ });
    const ask = await screen.findByRole("button", { name: "Ask the judge now" });
    await waitFor(() => expect(ask).toBeDisabled());
    expect(
      screen.getByText(
        "Not decided yet: the ML classifier leans wrong (chance of wrong 0.45), so it waits for the judge or a person.",
      ),
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        "The judge cannot be asked now: only 3 free requests left today (reserve 3).",
      ),
    ).toBeInTheDocument();
  });

  it("traces the decision: the rule, the classifier, the judge and a person, and shows what was said", async () => {
    serve();
    server.use(
      http.get(`${API}/transactions/:id`, ({ params }) =>
        HttpResponse.json({
          ...receipt(String(params.id)),
          status: "final",
          method: "human",
          outcome: "success",
          rule: {
            id: "bot_answered",
            text: "a reply exists",
            condition: "response_text exists",
            position: 6,
            of: 7,
            evidence: [],
          },
          trail: {
            rule_decided: false,
            hands_over: true,
            classifier: {
              p_wrong: 0.45,
              lo: 0.07,
              hi: 0.72,
              share: 0.045,
              automatic_wrong: false,
              decided: false,
              leans: "wrong",
              model_version: "lrA-0224b403",
              model_hash: "98a1b4e66f76db75",
              thresholds_known: true,
            },
            judge: {
              model: "vendor/judge:free",
              at: "2026-12-20T18:36:23+00:00",
              live: true,
              latency_s: 8.61,
              label: "wrong",
              confidence: 0.8,
              reason: "it answers a different question.",
              agreed: true,
            },
            person: {
              label: "success",
              source: "review",
              author: "asha",
              at: "2026-12-21T05:00:00+00:00",
              reason: "it did help",
            },
            fallback: false,
            waiting_for: null,
          },
          exchange: {
            request_field: "turns",
            request: "Where is my refund?",
            context: [],
            reply_field: "response_text",
            reply: "Your password was reset.",
          },
          judge: {
            model: "vendor/judge:free",
            at: "2026-12-20T18:36:23+00:00",
            live: true,
            latency_s: 8.61,
          },
        }),
      ),
    );
    renderApp("/transactions?industry=alpha_ops&period=2026-11&txn=t-1-1");
    await screen.findByRole("button", { name: /^t-1-2,/ }); // the list, then its receipt
    expect(await stepText("Classifier")).toContain(
      "The classifier puts the chance of wrong at 0.45, at 4.5% of replies wrong. It calls a reply a success below 0.07 and never calls wrong on its own. That is in between, so it leans wrong and passes it on.",
    );
    const judge = await stepText("Judge");
    expect(judge).toContain(
      "The judge reads it as wrong (confidence 0.80). It agrees with the classifier, so it decided.",
    );
    expect(judge).toContain("“it answers a different question.”");
    expect(judge).toContain("Judged live on 21 Dec at 00:06 by vendor/judge:free in 8.6 s.");
    expect(await stepText("Person")).toContain(
      "A person (asha) labelled it success on 21 December 2026 at 10:30: it did help.",
    );
    expect(await stepText("Rules")).toMatch(
      /Rule 6 of 7, bot_answered, matched: a reply exists\. It hands the reply to the classifier\./,
    );
    // what was said, as the customer's turns and the bot's reply
    const said = screen.getByRole("region", { name: "What was said" });
    expect(within(said).getByText("Customer")).toBeInTheDocument();
    expect(within(said).getByText("Where is my refund?")).toBeInTheDocument();
    expect(within(said).getByText("Bot")).toBeInTheDocument();
    expect(within(said).getByText("Your password was reset.")).toBeInTheDocument();
  });

  it("books a disagreement as the judge's verdict until a person decides", async () => {
    serve();
    server.use(
      http.get(`${API}/transactions/:id`, ({ params }) =>
        HttpResponse.json({
          ...receipt(String(params.id)),
          status: "needs_review",
          method: "judge",
          outcome: "success",
          confidence: 0.95,
          trail: {
            rule_decided: false,
            hands_over: true,
            classifier: null,
            judge: {
              model: "vendor/judge:free",
              at: "2026-12-20",
              live: false,
              latency_s: null,
              label: "success",
              confidence: 0.95,
              reason: "it answers the question",
              agreed: false,
            },
            person: null,
            fallback: false,
            waiting_for: "person",
          },
        }),
      ),
    );
    renderApp("/transactions?industry=alpha_ops&period=2026-11&txn=t-1-1");
    await screen.findByRole("button", { name: /^t-1-2,/ });
    expect(
      await screen.findByText(
        "Booked as the judge’s verdict (success, 0.95) until a person decides.",
      ),
    ).toBeInTheDocument();
    expect(screen.queryByText(/^Decided by the judge/)).toBeNull();
  });

  it("prints three decimals when the chance and a threshold would read the same, and says why it waits for a person", async () => {
    serve();
    server.use(
      http.get(`${API}/transactions/:id`, ({ params }) =>
        HttpResponse.json({
          ...receipt(String(params.id)),
          status: "needs_review",
          method: "ml",
          outcome: "wrong",
          p_wrong: 0.0712,
          judge_available: false,
          trail: {
            rule_decided: false,
            hands_over: true,
            classifier: {
              p_wrong: 0.0712,
              lo: 0.0704,
              hi: 0.72,
              share: 0.045,
              automatic_wrong: false,
              decided: false,
              leans: "wrong",
              model_version: "m1",
              model_hash: "abc1234",
              thresholds_known: true,
            },
            judge: null,
            person: null,
            fallback: false,
            waiting_for: "person",
          },
        }),
      ),
    );
    renderApp("/transactions?industry=alpha_ops&period=2026-11&txn=t-1-1");
    await screen.findByRole("button", { name: /^t-1-2,/ });
    expect(await stepText("Classifier")).toMatch(
      /chance of wrong at 0\.071, .*a success below 0\.070 and never calls wrong/,
    );
    expect(await stepText("Person")).toMatch(/It waits for a person: \S+ v\d+ has no judge\./);
  });

  it.each([
    [
      "success",
      0.07,
      0.0723,
      "0.070 is below its 0.072 success line, but only because of how the customer behaved afterwards. Read on its own, the text is less sure, and behaviour never decides alone, so it passes it on, leaning success (0.77).",
    ],
    [
      "wrong",
      0.81,
      0.8,
      "0.81 is above its 0.80 wrong line, but only because of how the customer behaved afterwards. Read on its own, the text is less sure, and behaviour never decides alone, so it passes it on, leaning success (0.77).",
    ],
  ])(
    "says plainly when the guard blocked a call over the %s line",
    async (crossed, p, line, said) => {
      serve();
      server.use(
        http.get(`${API}/transactions/:id`, ({ params }) =>
          HttpResponse.json({
            ...receipt(String(params.id)),
            status: "needs_review",
            method: "ml",
            outcome: "success",
            confidence: 0.77,
            p_wrong: p,
            judge_available: true,
            trail: {
              rule_decided: false,
              hands_over: true,
              classifier: {
                p_wrong: p,
                lo: crossed === "success" ? line : 0.05,
                hi: crossed === "wrong" ? line : 1.5,
                share: 0.045,
                automatic_wrong: crossed === "wrong",
                decided: false,
                leans: "success",
                model_version: "m1",
                model_hash: "abc1234",
                thresholds_known: true,
                guard: {
                  crossed,
                  line,
                  text_p: 0.55,
                  text_prime: 0.23,
                  leans: "success",
                  text_side: 0.77,
                },
              },
              judge: null,
              person: null,
              fallback: false,
              waiting_for: "judge_or_person",
            },
          }),
        ),
      );
      renderApp("/transactions?industry=alpha_ops&period=2026-11&txn=t-1-1");
      await screen.findByRole("button", { name: /^t-1-2,/ });
      const first = await stepText("Classifier");
      expect(first).toContain(said);
      expect(first).not.toMatch(/in between/);
      // the waiting line leans by the same figure Review's queue shows
      expect(
        screen.getByText(
          /^Not decided yet: the ML classifier leans success \(0\.77(00)?, as the text alone reads it\)/,
        ),
      ).toBeInTheDocument();
    },
  );

  it("pages forward and back", async () => {
    serve();
    renderApp("/transactions?industry=alpha_ops&period=2026-11");
    await screen.findByRole("button", { name: /^t-1-1,/ });
    expect(screen.getByText("Page 1 of 2")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(await screen.findByRole("button", { name: /^t-2-1,/ })).toBeInTheDocument();
    expect(screen.getByText("Page 2 of 2")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Previous" }));
    expect(await screen.findByRole("button", { name: /^t-1-1,/ })).toBeInTheDocument();
  });

  it("shows the empty state with one action", async () => {
    serve();
    const { router } = renderApp(
      "/transactions?industry=alpha_ops&period=2026-11&journey=journey_b",
    );
    expect(await screen.findByText("No transactions match these filters")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Clear filters" }));
    await waitFor(() => expect(search(router).get("journey")).toBeNull());
    expect(search(router).get("period")).toBe("2026-11");
  });
});
