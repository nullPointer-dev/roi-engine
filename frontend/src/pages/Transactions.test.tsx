import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { delay, http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";

import { MINUS } from "../lib/format";
import { API, receipt, row, shellHandlers } from "../test/fixtures";
import { renderApp, search } from "../test/render";
import { server } from "../test/server";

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
    http.get(`${API}/transactions/:id`, ({ params }) =>
      HttpResponse.json(receipt(String(params.id))),
    ),
  );
  return seen;
}

describe("transactions", () => {
  it("lists transactions with an ROI column, and opens a receipt from a row", async () => {
    serve();
    const { router } = renderApp("/transactions?industry=alpha_ops&period=2026-11");
    const table = await screen.findByRole("table", { name: "" });
    const heads = within(table)
      .getAllByRole("columnheader")
      .map((h) => h.textContent);
    expect(heads).toEqual([
      "Transaction",
      "Journey",
      "Channel",
      "Ended as",
      "Decided by",
      "Cost",
      "Value",
      "Net",
      "ROI",
    ]);
    expect(within(table).getByText(`${MINUS}412%`)).toBeInTheDocument();
    expect(within(table).getByText("+577%")).toBeInTheDocument();
    expect(within(table).getByText("Review")).toBeInTheDocument();
    // the table has the page: no receipt opens by itself
    expect(search(router).get("txn")).toBeNull();
    expect(screen.queryByRole("complementary", { name: "Receipt" })).toBeNull();
    await userEvent.click(within(table).getByRole("button", { name: "t-1-1" }));
    await waitFor(() => expect(search(router).get("txn")).toBe("t-1-1"));
    const aside = await screen.findByRole("complementary", { name: "Receipt" });
    expect(await within(aside).findByText("30 November 2026 at 18:42")).toBeInTheDocument();
    // the summary row: ended as, net return, ROI, cost to serve
    const sum = aside.querySelector(".receipt__sum")!;
    expect([...sum.querySelectorAll("dt")].map((d) => d.textContent)).toEqual([
      "Ended as",
      "Net return",
      "ROI",
      "Cost to serve",
    ]);
    expect(within(aside).getAllByText(`${MINUS}₹158.48`).length).toBeGreaterThan(0);
    // each cost line on one row, with what it measured, its source and owner beneath
    expect(within(aside).getByText("Handle time")).toBeInTheDocument();
    expect(
      within(aside).getByText("3.2 min × ₹8.40; labour, allocated; owned by Team L1"),
    ).toBeInTheDocument();
    expect(within(aside).getByText("Model tokens")).toBeInTheDocument();
    expect(
      within(aside).getByText(/^6,840 tokens at ₹0\.60 per thousand; infra, measured; owned by/),
    ).toBeInTheDocument();
    expect(within(aside).getByText("Type")).toBeInTheDocument();
    expect(within(aside).getByText("Type a")).toBeInTheDocument();
    expect(within(aside).getByText("Any type, looped, on Phone")).toBeInTheDocument();
    expect(
      within(aside).getByText(
        /Score: 0.91 \(at least 0.85 needed\)\. Rule 2 of 6, repeat_rule\. It closed on its terminal event\./,
      ),
    ).toBeInTheDocument();
    expect(
      within(aside).getByText("Waste: ₹19.70 spent after the loop began."),
    ).toBeInTheDocument();
    // Scalar signals only, collapsed under a count; lists stay out of the receipt.
    const signals = aside.querySelector("details.receipt__signals")!;
    expect(signals).not.toHaveAttribute("open");
    expect(within(aside).getByText(/^Signals \(\d+\)$/)).toBeInTheDocument();
    expect(within(aside).getByText("handle_minutes")).toBeInTheDocument();
    expect(within(aside).queryByText("turns")).not.toBeInTheDocument();
    expect(
      within(aside).getByText(/sha a91f2c3, extending _shared\/prices@v1/),
    ).toBeInTheDocument();
    expect(within(aside).getByText("Ingest: looped, v2")).toBeInTheDocument();
  });

  it("sends the filters to the API with the period, and maps needs review to status", async () => {
    const seen = serve();
    const { router } = renderApp("/transactions?industry=alpha_ops&period=2026-11");
    await screen.findByRole("button", { name: "t-1-1" });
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
    await screen.findByText("t-1-1", { selector: ".receipt__id" });
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Ended as" }), "looped");
    await waitFor(() => expect(search(router).get("txn")).toBeNull());
    expect(screen.queryByRole("complementary", { name: "Receipt" })).toBeNull();
  });

  it("opens from the URL, swaps on another row, and closes with Esc or the close button", async () => {
    serve();
    const { router } = renderApp("/transactions?industry=alpha_ops&period=2026-11&txn=t-1-1");
    await screen.findByText("t-1-1", { selector: ".receipt__id" });
    const heading = screen.getByRole("heading", { name: "Receipt", level: 2 });
    await waitFor(() => expect(heading).toHaveFocus()); // focus moves to the receipt
    // not modal: another row swaps the receipt, and its row is the highlighted one
    const other = await screen.findByRole("button", { name: "t-1-2" });
    await userEvent.click(other);
    await screen.findByText("t-1-2", { selector: ".receipt__id" });
    expect(other.closest("tr")).toHaveClass("is-selected");
    expect(other).toHaveAttribute("aria-pressed", "true");
    // Esc closes it, and focus goes back to the row
    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(search(router).get("txn")).toBeNull());
    expect(screen.queryByRole("complementary", { name: "Receipt" })).toBeNull();
    await waitFor(() => expect(screen.getByRole("button", { name: "t-1-2" })).toHaveFocus());
    // the close button closes it too
    await userEvent.click(screen.getByRole("button", { name: "t-1-1" }));
    await screen.findByText("t-1-1", { selector: ".receipt__id" });
    await userEvent.click(screen.getByRole("button", { name: "Close the receipt" }));
    await waitFor(() => expect(search(router).get("txn")).toBeNull());
    await waitFor(() => expect(screen.getByRole("button", { name: "t-1-1" })).toHaveFocus());
  });

  it("drops a deep-linked selection that the new filters leave out", async () => {
    serve();
    const { router } = renderApp("/transactions?industry=alpha_ops&period=2026-11&txn=t-1-2");
    const outcome = await screen.findByRole("combobox", { name: "Ended as" });
    await screen.findByText("t-1-2", { selector: ".receipt__id" });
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
    const cell = await screen.findByRole("button", { name: "t-free" });
    expect(cell.closest("tr")).toHaveTextContent("n/a");
    await userEvent.click(cell);
    await screen.findByText("t-free", { selector: ".receipt__id" });
    expect(screen.queryByText("None")).toBeNull();
    const roi = [...document.querySelectorAll(".receipt__sum dt")].find(
      (d) => d.textContent === "ROI",
    );
    expect(roi?.nextElementSibling?.textContent).toBe("n/a");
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
    await screen.findByRole("button", { name: "t-1-2" }); // the list, then its receipt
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
    await screen.findByRole("button", { name: "t-1-2" });
    expect(
      await screen.findByText("Judged in the 20 Dec batch by vendor/judge:free."),
    ).toBeInTheDocument();
    unmount();
    renderApp("/transactions?industry=alpha_ops&period=2026-11&txn=t-1-2");
    await screen.findByRole("button", { name: "t-1-1" });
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
    await screen.findByRole("button", { name: "t-1-2" });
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
    await screen.findByRole("button", { name: "t-1-1" });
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
    await screen.findByRole("button", { name: "t-1-2" }); // the list, then its receipt
    const steps = await screen.findByRole("list", { name: "How it was decided" });
    const items = within(steps)
      .getAllByRole("listitem")
      .map((li) => li.textContent);
    expect(items[0]).toMatch(
      /^The classifier puts the chance of wrong at 0\.45, at 4\.5% of replies wrong\. It calls a reply a success below 0\.07 and never calls wrong on its own\. That is in between, so it leans wrong and passes it on\. Model lrA-0224b403, sha 98a1b4e\.$/,
    );
    expect(items[1]).toMatch(
      /^The judge reads it as wrong \(confidence 0\.80\): it answers a different question\. It agrees with the classifier, so it decided\. Judged live on 21 Dec at 00:06 by vendor\/judge:free in 8\.6 s\.$/,
    );
    expect(items[2]).toMatch(
      /^A person \(asha\) labelled it success on 21 December 2026 at 10:30: it did help\.$/,
    );
    expect(
      screen.getByText(
        /Rule 6 of 7, bot_answered, matched: a reply exists\. It hands the reply to the classifier\./,
      ),
    ).toBeInTheDocument();
    // what was asked and what came back, under the config's field names
    expect(screen.getByRole("heading", { name: "What was asked (turns)" })).toBeInTheDocument();
    expect(screen.getByText("Where is my refund?")).toBeInTheDocument();
    expect(
      screen.getByRole("heading", { name: "What came back (response_text)" }),
    ).toBeInTheDocument();
    expect(screen.getByText("Your password was reset.")).toBeInTheDocument();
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
    await screen.findByRole("button", { name: "t-1-2" });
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
    await screen.findByRole("button", { name: "t-1-2" });
    const steps = await screen.findByRole("list", { name: "How it was decided" });
    const items = within(steps)
      .getAllByRole("listitem")
      .map((li) => li.textContent);
    expect(items[0]).toMatch(
      /chance of wrong at 0\.071, .*a success below 0\.070 and never calls wrong/,
    );
    expect(items[1]).toMatch(/^It waits for a person: \S+ v\d+ has no judge\.$/);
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
      await screen.findByRole("button", { name: "t-1-2" });
      const steps = await screen.findByRole("list", { name: "How it was decided" });
      const first = within(steps).getAllByRole("listitem")[0]!.textContent!;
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
    await screen.findByRole("button", { name: "t-1-1" });
    expect(screen.getByText("Page 1 of 3")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(await screen.findByRole("button", { name: "t-2-1" })).toBeInTheDocument();
    expect(screen.getByText("Page 2 of 3")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Previous" }));
    expect(await screen.findByRole("button", { name: "t-1-1" })).toBeInTheDocument();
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
