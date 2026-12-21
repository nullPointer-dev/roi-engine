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
    http.post(`${API}/review/:id`, async ({ request }) => {
      posts.push({ url: request.url, body: await request.json() });
      return HttpResponse.json({});
    }),
  );
  return posts;
}

describe("review", () => {
  it("says what the queue holds, and shows both opinions where the judge disagreed", async () => {
    const queue = reviewQueue();
    queue.items[0] = {
      ...queue.items[0]!,
      method: "judge",
      outcome: "success",
      confidence: 0.9,
      classifier_leaned: "wrong",
      p_wrong: 0.52,
    };
    serve(
      [],
      mlMetrics(),
      {},
      {
        ...queue,
        total: 2_625,
        not_read: 457,
        judge_disagreed: 229,
        without_judge: 1_297,
        fallback: 642,
      },
    );
    renderApp("/review?industry=alpha_ops&period=2026-11");
    expect(
      await screen.findByText(
        /^2,625 transactions wait for a person: 457 the judge has not read yet, 229 it read and disagreed with the classifier, 1,297 scored by a config version with no judge, which only a person can settle, 642 the rules left to the fallback\./,
      ),
    ).toBeInTheDocument();
    const row = screen.getByRole("rowheader", { name: /r-1/ }).closest("tr")!;
    expect(row).toHaveTextContent(/Judge: success 0\.90/);
    expect(row).toHaveTextContent(/Classifier: leaned wrong \(chance of wrong 0\.52\)/);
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

  it("shows the judge's share and cost, and the classifier's held-out figures with intervals", async () => {
    serve();
    renderApp("/review?industry=alpha_ops&period=2026-11");
    const who = await screen.findByRole("region", { name: "Who decided November’s outcomes" });
    // two labelled groups: the month's live counts, and the held-out accuracy
    const held = await within(who).findByRole("region", { name: "Held-out test set" });
    expect(within(held).getByText("94.3%")).toBeInTheDocument();
    const live = within(who).getByRole("region", { name: "November’s transactions" });
    // the judge's 49: 40 from batch runs, 9 live
    expect(within(live).getByText("Decided by the judge, in batch runs")).toBeInTheDocument();
    expect(within(live).getByText("4.0%")).toBeInTheDocument();
    expect(within(live).getByText("Decided by the judge, live")).toBeInTheDocument();
    expect(within(live).getByText("0.9%")).toBeInTheDocument();
    expect(
      await within(live).findByText(/Judge requests left today: 17\. Live judging is on/),
    ).toBeInTheDocument();
    // the classifier's 80: 50 decided on its own, 30 provisional leanings waiting
    expect(within(live).getByText("Decided by the classifier on its own")).toBeInTheDocument();
    expect(within(live).getByText("5.0%")).toBeInTheDocument();
    expect(
      within(live).getByText("Leaning, waiting for the judge or a person"),
    ).toBeInTheDocument();
    expect(within(live).getByText("3.0%")).toBeInTheDocument();
    expect(within(live).getByText("The judge’s own cost")).toBeInTheDocument();
    expect(within(live).getByText("₹1,870.00")).toBeInTheDocument();
    expect(within(live).queryByText("Accuracy")).toBeNull();
    // the headline is the automatic calls' precision on simulated traffic, with its interval
    const clf = screen.getByRole("region", {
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
    expect(
      await screen.findByText(
        /98\.8% is decided without a person at 99\.8% accuracy, and 1\.2% goes to review/,
      ),
    ).toBeInTheDocument();
    expect(screen.getByText("The judge’s own cost, free models")).toBeInTheDocument();
    expect(screen.getByText("₹0.00")).toBeInTheDocument();
  });

  it("prints 100% accuracy only when the judge was right n of n times", async () => {
    const m = mlMetrics();
    m.classifier!.judge = { ...m.classifier!.judge!, accuracy_with_judge: 1 };
    serve([], m);
    renderApp("/review?industry=alpha_ops&period=2026-11");
    expect(await screen.findByText(/at 100% accuracy/)).toBeInTheDocument();
  });

  it("says when no classifier has been evaluated", async () => {
    serve([], mlMetrics({ classifier: null }));
    renderApp("/review?industry=alpha_ops&period=2026-11");
    const clf = await screen.findByRole("region", {
      name: "The wrong classifier on held-out templates",
    });
    expect(await within(clf).findByText(/No classifier evaluated/)).toBeInTheDocument();
  });

  it("labels a decision from the queue, and counts what waits on the tab", async () => {
    const posts = serve();
    renderApp("/review?industry=alpha_ops&period=2026-11");
    const queue = await screen.findByRole("region", { name: "Waiting for a person" });
    expect(
      await within(queue).findByText(
        /^2 transactions wait for a person: 2 the judge has not read yet\./,
      ),
    ).toBeInTheDocument();
    expect(within(queue).getByText(/412 labels so far/)).toBeInTheDocument();
    // the message the reply answers, then the person's later messages as context
    expect(within(queue).getAllByText("“It says delivered but I do not have it”")).toHaveLength(2);
    expect(within(queue).getAllByText("Then said: “Still nothing today”")).toHaveLength(2);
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
