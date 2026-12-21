import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";

import { API, dataQuality, mlMetrics, reviewQueue, shellHandlers } from "../test/fixtures";
import { renderApp } from "../test/render";
import { server } from "../test/server";

function serve(
  posts: { url: string; body: unknown }[] = [],
  metrics = mlMetrics(),
  status: Record<string, unknown> = {},
  queue = reviewQueue(),
) {
  server.use(
    ...shellHandlers(),
    http.get(`${API}/ml/metrics`, () => HttpResponse.json(metrics)),
    http.get(`${API}/review`, () => HttpResponse.json(queue)),
    http.get(`${API}/judge/status`, () =>
      HttpResponse.json({
        live: true,
        key_set: true,
        remaining: 17,
        limit: 50,
        used: 33,
        reserve: 3,
        max_per_hour: 20,
        sent_last_hour: 2,
        failed_last_hour: 0,
        pending: 0,
        stopped: null,
        ...status,
      }),
    ),
    http.get(`${API}/data-quality`, () => HttpResponse.json(dataQuality({ needs_review: 2 }))),
    http.get(`${API}/configs/alpha_ops/:v`, ({ params }) =>
      HttpResponse.json({
        version: Number(params.v),
        status: "published",
        effective_from: "2026-11-01",
        hash: "h",
        author: null,
        change_note: null,
        rolled_back_from: null,
        created_at: "2026-12-01T00:00:00Z",
        live: true,
        industry: "alpha_ops",
        yaml: "version: 2\n",
        resolved: {
          classification: {
            ml: {
              judge: { models: ["a:free", "b:free"], batch_size: 15, price_in: 0, price_out: 0 },
            },
          },
        },
        lineage: ["alpha_ops@v2"],
        price_changes: [],
        inherited_drivers: [],
      }),
    ),
    http.post(`${API}/review/:id`, async ({ request }) => {
      posts.push({ url: request.url, body: await request.json() });
      return HttpResponse.json({});
    }),
  );
  return posts;
}

/** The classifier's figures, the per-class table and the matrix sit behind a button. */
async function openFull() {
  await userEvent.click(await screen.findByRole("button", { name: "Show the full evaluation" }));
}

describe("review", () => {
  it("draws who settled each outcome as a funnel", async () => {
    serve();
    renderApp("/review?industry=alpha_ops&period=2026-11");
    const fun = await screen.findByRole("region", {
      name: "How 1,000 November transactions got their outcome",
    });
    const stage = (name: string) =>
      within(fun).getByRole("heading", { name }).closest(".stage") as HTMLElement;
    // rules 864 of 1,000; 136 go on; the classifier settles 80 - 30 waiting = 50
    expect(stage("Rules")).toHaveTextContent("86486%");
    expect(stage("Classifier")).toHaveTextContent("505%");
    // 30 waiting + 49 the judge read; it settled 49 - 1 disputed = 48
    expect(await within(stage("LLM judge")).findByText(/^48$/)).toBeInTheDocument();
    expect(stage("LLM judge")).toHaveTextContent(
      "Two free models read the unsure replies, 15 at a time. Of 49 read, 1 disagreed with the classifier.",
    );
    expect(stage("LLM judge")).toHaveTextContent("95.0% right with the judge");
    expect(stage("LLM judge")).toHaveTextContent("92.0% settled without a person, at ₹1,870");
    const hands = [...fun.querySelectorAll(".hand b")].map((b) => b.textContent);
    expect(hands).toEqual(["136", "79", "3"]);
    expect(stage("Classifier")).toHaveTextContent("Drift: 7.1% look wrong, 4.5% assumed");
    expect(stage("You")).toHaveTextContent("1 the judge disputes, 2 it hasn’t read yet.");
    expect(stage("You")).toHaveTextContent("₹321.0 of net rides on them");
    expect(stage("You")).toHaveTextContent("about ₹107 each");
    expect(within(fun).getByText(/Labelled by a person 7/)).toBeInTheDocument();
  });

  it("says when the API can't read today's allowance", async () => {
    serve([], mlMetrics(), {
      remaining: null,
      limit: null,
      used: null,
      stopped: "can't reach OpenRouter to read today's allowance",
      ask_blocked: "can't reach OpenRouter to read today's allowance",
    });
    renderApp("/review?industry=alpha_ops&period=2026-11");
    await openFull();
    const line = await screen.findByLabelText("The judge's budget");
    expect(line).toHaveTextContent(
      /^Live judging has paused: can't reach OpenRouter to read today's allowance; new band items wait/,
    );
    expect(line).not.toHaveTextContent(/requests left today/);
  });

  it("says when live judging backs off after failures, and that failures count", async () => {
    serve([], mlMetrics(), {
      failed_last_hour: 2,
      stopped: "backing off after a failed request: next try in 120 s",
    });
    renderApp("/review?industry=alpha_ops&period=2026-11");
    await openFull();
    expect(
      await screen.findByText(
        /Live judging has paused: backing off after a failed request: next try in 120 s;.*2 requests failed in the last hour; failures count against the day too\./,
      ),
    ).toBeInTheDocument();
  });

  it("shows the wrong share's estimate without the warning where EM is known to miss", async () => {
    const m = mlMetrics();
    m.prior = m.prior.map((p) => ({ ...p, differs: false, checked: false }));
    serve([], m);
    renderApp("/review?industry=alpha_ops&period=2026-11");
    await openFull();
    expect(
      await screen.findByText(
        /suggest about 7.1% are wrong.*misses the true share here by more than 2 points, so it never warns/,
      ),
    ).toBeInTheDocument();
    expect(screen.queryByText(/may need a new config version/)).toBeNull();
  });

  it("says automatic wrong calls are off, with the nested precision, not a threshold above 1", async () => {
    const m = mlMetrics();
    m.classifier = {
      ...m.classifier!,
      lo: 0.07,
      hi: 1.000001,
      automatic_wrong: false,
      precision_exact: { value: null, low: 0, high: 1 },
      nested: {
        precision: 0.37,
        recall: 0.12,
        calls: 363,
        right_calls: 336,
        min_precision: 0.8,
        on: false,
      },
    };
    serve([], m);
    renderApp("/review?industry=alpha_ops&period=2026-11");
    await openFull();
    // the thresholds in their own sentences, then the calibration in another
    expect(
      await screen.findByText(
        /It calls a reply a success below 0.07\. Automatic wrong calls are off: on templates it never saw, 37% of its wrong calls were right at 4.5% wrong, below the 80% it needs\. Its probabilities come from Platt scaling/,
      ),
    ).toBeInTheDocument();
    expect(screen.getByText(/automatic wrong calls are off/)).toBeInTheDocument();
    expect(screen.queryByText(/wrong from/)).toBeNull();
    expect(screen.queryByText(/automatic wrong calls were right \(95% Wilson/)).toBeNull();
    // no calls, so nothing to bound: "off", never "None", and no exact interval
    const clf = screen.getByRole("region", { name: /automatic wrong calls are off/ });
    const row = within(clf)
      .getByRole("rowheader", { name: "Precision of its automatic wrong calls" })
      .closest("tr")!;
    expect(row.textContent).toBe("Precision of its automatic wrong callsoff");
    expect(within(clf).queryByText(/None/)).toBeNull();
    expect(within(clf).queryByText(/exact interval/)).toBeNull();
  });

  it("shows one ribbon per outcome, then the hardest class and the costliest mistake", async () => {
    serve();
    renderApp("/review?industry=alpha_ops&period=2026-11");
    const acc = await screen.findByRole("region", { name: "How often the machine is right" });
    await within(acc).findByRole("img", { name: /^Wrong:/ });
    const rib = (name: string) => within(acc).getByRole("img", { name: new RegExp(`^${name}:`) });
    // the diagonal is right, the rest of the row missed; the lowest recall is marked
    const wrong = rib("Wrong");
    expect(wrong).toHaveAccessibleName("Wrong: 98 of 126 caught");
    expect((wrong.querySelector(".rib__ok") as HTMLElement).style.flexGrow).toBe("98");
    expect((wrong.querySelector(".rib__miss") as HTMLElement).style.flexGrow).toBe("28");
    expect(within(acc).getByText("98 of 126 caught")).toHaveClass("is-hi");
    expect(
      within(acc).getByText(/main miss: 22 wrong replies scored as answered\.$/),
    ).toBeInTheDocument();
    expect(within(acc).getByText("94.3%")).toBeInTheDocument();
    expect(within(acc).getByText("17 of 50")).toBeInTheDocument();
    // the full evaluation stays shut until asked for
    expect(screen.queryByRole("heading", { name: /hardest outcome/ })).toBeNull();
    await openFull();
    expect(
      screen.getByRole("heading", { name: "Wrong is the hardest outcome to catch" }),
    ).toBeInTheDocument();
    const cm = screen.getByRole("region", {
      name: "22 transactions that ended wrong were scored as success",
    });
    expect(within(cm).getByText("22")).toHaveClass("cm-flag");
    expect(within(cm).getByText("788")).toHaveClass("cm-4");
  });

  it("shows the judge's share and cost, and the classifier's held-out figures with intervals", async () => {
    serve();
    renderApp("/review?industry=alpha_ops&period=2026-11");
    await openFull();
    // the headline is the automatic calls' precision on simulated traffic, with its interval
    const clf = await screen.findByRole("region", {
      name: "With about 4.5% of replies wrong, as in normal traffic, the classifier’s automatic wrong calls are right 88% of the time (85% to 91%)",
    });
    const row = (name: string) =>
      within(clf).getByRole("rowheader", { name }).closest("tr")!.textContent!.replace(/\s+/g, " ");
    expect(row("PR-AUC at 4.5% wrong")).toContain("0.890.82 to 0.95");
    expect(row("ROC-AUC, any share of wrong replies")).toContain("0.96");
    // the test split's precision carries its exact interval, the same one the note gives
    expect(row("Precision of its automatic wrong calls")).toContain("0.970.42 to 1.00");
    expect(
      within(clf).getByText(/Platt scaling with the label noise modelled/),
    ).toBeInTheDocument();
    // the source is named: simulated traffic first, the test split's exact interval second
    expect(
      within(clf).getByText(
        /On held-out simulated traffic, at its own share of wrong replies: 361 of 410.*exact interval is 42% to 100%/,
      ),
    ).toBeInTheDocument();
    // this month's replies against the assumption, flagged when over 2 points apart
    expect(
      within(clf).getByText(
        /In November, the 1,200 replies it read suggest about 7.1% are wrong \(6.6% to 7.6%\); the config assumes 4.5%. The assumption is more than 2 points outside that range/,
      ),
    ).toBeInTheDocument();
    // money misattributed twice: automatic decisions only, and with the band's leanings
    expect(row("Money misattributed per 1,000, automatic decisions")).toContain("₹6,081.00");
    expect(
      row("Money misattributed per 1,000, including the band’s provisional leanings"),
    ).toContain("₹9,120.00");
    expect(within(clf).getByText(/19 reply templates it never saw/)).toBeInTheDocument();
    expect(within(clf).getByText(/below 0.15 and wrong from 0.72/)).toBeInTheDocument();
    // the per-class table names its source and ranks only classes with enough examples
    const cls = screen.getByRole("region", { name: /hardest outcome to catch/ });
    expect(
      within(cls).getByText(/On simulated traffic held out from training/),
    ).toBeInTheDocument();
    // shares to one decimal
    expect(
      within(clf).getByText(
        /92\.0% is decided without a person at 95\.0% accuracy, and 8\.0% goes to review/,
      ),
    ).toBeInTheDocument();
  });

  it("never rounds a judge's accuracy up to 100%, and says a zero cost is free models", async () => {
    const m = mlMetrics();
    m.classifier!.judge = {
      ...m.classifier!.judge!,
      automatic_with_judge: 0.988,
      accuracy_with_judge: 0.9984,
      review_share: 0.012,
    };
    m.judge_cost = 0;
    serve([], m);
    renderApp("/review?industry=alpha_ops&period=2026-11");
    const judge = (await screen.findByRole("heading", { name: "LLM judge" })).closest(".stage")!;
    expect(judge).toHaveTextContent("99.8% right with the judge");
    expect(judge).toHaveTextContent("98.8% settled without a person, at ₹0");
    await openFull();
    expect(
      await screen.findByText(
        /98\.8% is decided without a person at 99\.8% accuracy, and 1\.2% goes to review/,
      ),
    ).toBeInTheDocument();
  });

  it("prints 100% accuracy only when the judge was right n of n times", async () => {
    const m = mlMetrics();
    m.classifier!.judge = { ...m.classifier!.judge!, accuracy_with_judge: 1 };
    serve([], m);
    renderApp("/review?industry=alpha_ops&period=2026-11");
    await openFull();
    expect(await screen.findByText(/at 100% accuracy/)).toBeInTheDocument();
  });

  it("says when no classifier has been evaluated", async () => {
    serve([], mlMetrics({ classifier: null }));
    renderApp("/review?industry=alpha_ops&period=2026-11");
    await openFull();
    const clf = await screen.findByRole("region", {
      name: "The wrong classifier on held-out templates",
    });
    expect(await within(clf).findByText(/No classifier evaluated/)).toBeInTheDocument();
  });

  it("shows one card with what was said, both opinions and what each answer is worth", async () => {
    serve();
    renderApp("/review?industry=alpha_ops&period=2026-11");
    const card = await screen.findByRole("article", { name: "r-1" });
    const talk = within(card).getByRole("list", { name: "What was said" });
    expect([...talk.querySelectorAll(".msg__who")].map((w) => w.textContent)).toEqual([
      "Customer",
      "Customer",
      "Bot",
    ]);
    expect(within(talk).getByText("Your order was delivered on 28 Nov.")).toBeInTheDocument();
    expect(within(card).getByText("The judge and the classifier disagree")).toHaveClass("is-split");
    // the classifier leaned wrong at 0.82; the judge says it answered, in its own words
    expect(within(card).getByText("0.82 wrong")).toBeInTheDocument();
    expect(within(card).getByText("Leans wrong")).toBeInTheDocument();
    expect(within(card).getByText("Says it answered")).toBeInTheDocument();
    expect(within(card).getByText("Gives the delivery date")).toBeInTheDocument();
    expect(within(card).getByRole("button", { name: /Yes, it answered\+₹62/ })).toBeInTheDocument();
    expect(within(card).getByRole("button", { name: /No, it’s wrong−₹45/ })).toBeInTheDocument();
    expect(within(card).getByText("₹107")).toBeInTheDocument(); // the swing
    // up next: the other two, with the judge's word or "not read"
    const next = screen.getAllByRole("button", { name: /^r-[23]/ });
    expect(next.map((n) => n.textContent)).toEqual([
      expect.stringContaining("not read"),
      expect.stringContaining("not read"),
    ]);
  });

  it("answering posts the label and says what it moved", async () => {
    const posts = serve();
    renderApp("/review?industry=alpha_ops&period=2026-11");
    const card = await screen.findByRole("article", { name: "r-1" });
    await userEvent.click(within(card).getByRole("button", { name: /No, it’s wrong/ }));
    await waitFor(() => expect(posts).toHaveLength(1));
    expect(posts[0]?.url).toContain("/review/r-1");
    expect(posts[0]?.body).toEqual({ outcome: "wrong", tenant: "default" });
    // it counted as a success (+62); wrong is −45, so net return moves −107
    const done = await screen.findByRole("status");
    expect(done).toHaveTextContent("r-1 labelled wrong. November’s net return −₹107.");
    // Undo deletes the label and brings the card back
    const undone: string[] = [];
    server.use(
      http.delete(`${API}/review/:id`, ({ request }) => {
        undone.push(request.url);
        return HttpResponse.json({});
      }),
    );
    await userEvent.click(within(done).getByRole("button", { name: "Undo" }));
    await waitFor(() => expect(undone).toHaveLength(1));
    expect(undone[0]).toContain("/review/r-1?tenant=default");
    await waitFor(() => expect(screen.queryByRole("status")).toBeNull());
  });

  it("says when a label changes nothing, and keys answer inside the card", async () => {
    const posts = serve();
    renderApp("/review?industry=alpha_ops&period=2026-11");
    const card = await screen.findByRole("article", { name: "r-1" });
    within(card).getByRole("button", { name: "Skip" }).focus();
    await userEvent.keyboard("y");
    await waitFor(() => expect(posts).toHaveLength(1));
    expect(posts[0]?.body).toEqual({ outcome: "success", tenant: "default" });
    expect(await screen.findByRole("status")).toHaveTextContent(
      "r-1 labelled answered. It already counted that way, so net return holds.",
    );
  });

  it("Skip moves the card to the end, and a row in Up next opens its card", async () => {
    serve();
    renderApp("/review?industry=alpha_ops&period=2026-11");
    const card = await screen.findByRole("article", { name: "r-1" });
    await userEvent.click(within(card).getByRole("button", { name: "Skip" }));
    expect(await screen.findByRole("article", { name: "r-2" })).toBeInTheDocument();
    const order = screen
      .getAllByRole("button", { name: /^r-\d/ })
      .map((b) => b.textContent!.slice(0, 3));
    expect(order).toEqual(["r-3", "r-1"]);
    await userEvent.click(screen.getByRole("button", { name: /^r-3/ }));
    expect(await screen.findByRole("article", { name: "r-3" })).toBeInTheDocument();
  });

  it("the tabs set kind in the URL and ask the API for it", async () => {
    const asked: (string | null)[] = [];
    serve();
    server.use(
      http.get(`${API}/review`, ({ request }) => {
        asked.push(new URL(request.url).searchParams.get("kind"));
        return HttpResponse.json(reviewQueue());
      }),
    );
    const { router } = renderApp("/review?industry=alpha_ops&period=2026-11");
    const tabs = await screen.findByRole("group", { name: "Show" });
    expect(within(tabs).getByRole("button", { name: /^All/ })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    await userEvent.click(within(tabs).getByRole("button", { name: /The judge disagreed/ }));
    await waitFor(() => expect(asked).toContain("disagreed"));
    expect(new URLSearchParams(router.state.location.search).get("kind")).toBe("disagreed");
    await userEvent.click(within(tabs).getByRole("button", { name: /The judge hasn’t read/ }));
    await waitFor(() => expect(asked).toContain("not_read"));
  });

  it("says so when no classifier has been evaluated", async () => {
    serve([], mlMetrics({ evaluation: null }));
    renderApp("/review?industry=alpha_ops&period=2026-11");
    expect(
      (await screen.findAllByText("No classifier evaluated for Alpha ops yet")).length,
    ).toBeGreaterThan(0);
  });
});
