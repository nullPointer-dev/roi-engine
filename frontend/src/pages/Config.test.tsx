import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";

import { API, shellHandlers, summary, totals } from "../test/fixtures";
import { renderApp, search } from "../test/render";
import { server } from "../test/server";
import { MINUS } from "../lib/format";

const YAML =
  "version: 2\neffective_from: 2026-11-01\nvalue_rules:\n  - {id: loop, outcome: looped, value: -90}\n";

function version(v: number, over = {}) {
  return {
    version: v,
    status: "published",
    effective_from: "2026-11-01",
    hash: "h",
    author: "seed",
    change_note: `note ${v}`,
    rolled_back_from: null,
    created_at: "2026-12-01T00:00:00Z",
    live: v === 2,
    ...over,
  };
}

function serve(posts: { path: string; body: unknown }[] = []) {
  server.use(
    ...shellHandlers(),
    http.get(`${API}/configs/alpha_ops/versions`, () =>
      HttpResponse.json([version(2), version(1)]),
    ),
    http.get(`${API}/configs/alpha_ops/value-rules`, () =>
      HttpResponse.json([
        {
          id: "loop",
          type: "*",
          outcome: "looped",
          channel: null,
          journey: null,
          modality: null,
          value: -90,
          constant: true,
          count: 100,
          total: -9000,
        },
        {
          id: "margin",
          type: "type_a",
          outcome: "success",
          channel: null,
          journey: null,
          modality: null,
          value: "basket * 0.03",
          constant: false,
          count: 50,
          total: 900,
        },
      ]),
    ),
    http.get(`${API}/configs/alpha_ops/diff`, () =>
      HttpResponse.json({
        industry: "alpha_ops",
        a: 1,
        b: 2,
        text: "--- a\n+++ b\n@@ -1,1 +1,1 @@\n-version: 1\n+version: 2",
        changes: [],
      }),
    ),
    http.get(`${API}/configs/alpha_ops/:v`, ({ params }) =>
      HttpResponse.json({
        ...version(Number(params.v)),
        industry: "alpha_ops",
        yaml: YAML,
        resolved: {
          cost_drivers: [{ name: "handle_time", label: "Handle time" }],
          value_rules: [],
        },
        lineage: ["_shared/prices@v1", "alpha_ops@v2"],
      }),
    ),
    http.get(`${API}/roi/summary`, () =>
      HttpResponse.json(
        summary({
          total: totals({ value: 50000, infra: 10000, labour: 30000, penalties: -20000 }),
        }),
      ),
    ),
    http.post(`${API}/configs`, async ({ request }) => {
      const body = (await request.json()) as { name: string; yaml: string };
      posts.push({ path: "/configs", body });
      if (body.yaml.includes("broken")) {
        return HttpResponse.json(
          { detail: "invalid config", problems: ["currency: required"] },
          { status: 422 },
        );
      }
      return HttpResponse.json(version(3, { status: "draft", live: false }), { status: 201 });
    }),
    http.post(`${API}/configs/:name/preview`, async ({ request }) => {
      posts.push({ path: "preview", body: await request.json() });
      return HttpResponse.json({
        industry: "alpha_ops",
        draft_version: 3,
        date_from: "2026-11-01",
        date_to: "2026-11-30",
        current: totals(),
        draft: totals({ value: 47000, infra: 10000, labour: 30000 }),
        changed: 100,
        by_outcome: [],
      });
    }),
    http.post(`${API}/configs/:name/publish`, async ({ request, params }) => {
      posts.push({ path: `publish ${String(params.name)}`, body: await request.json() });
      return HttpResponse.json({ ...version(3), rescored: 100 });
    }),
  );
  return posts;
}

describe("config", () => {
  it("shows what the live version defines, its history and the diff", async () => {
    serve();
    renderApp("/config?industry=alpha_ops&period=2026-11");
    expect(await screen.findByText("What live v2 defines")).toBeInTheDocument();
    const versions = screen.getByRole("region", { name: "Alpha ops config" });
    expect(await within(versions).findByText("note 1")).toBeInTheDocument();
    expect(within(versions).getByRole("button", { name: "Roll back to v1" })).toBeInTheDocument();
    const diff = await screen.findByRole("region", { name: "Changes from v1 to v2" });
    expect(within(diff).getByText("version: 2").closest(".ln")).toHaveClass("ln--add");
  });

  it("moves net return by count x change on the slider, then checks and publishes", async () => {
    const posts = serve();
    renderApp("/config?industry=alpha_ops&period=2026-11");
    const slider = await screen.findByLabelText("Any type, looped");
    expect(screen.getByRole("combobox", { name: "Value or penalty" })).toHaveDisplayValue(
      "Any type, looped",
    );
    // Smallest penalty on the left, largest on the right: the slider runs on its size.
    expect(slider).toHaveAttribute("min", "45");
    expect(slider).toHaveAttribute("max", "225");
    const ends = slider.parentElement!.querySelectorAll(".panel__head .note.fig");
    expect([...ends].map((e) => e.textContent)).toEqual([`${MINUS}₹45.00`, `${MINUS}₹225.00`]);
    fireEvent.change(slider, { target: { value: "120" } });
    expect(slider).toHaveAttribute("aria-valuetext", `${MINUS}₹120.00`);
    // 100 loops x 30 more each: net return 10,000 falls to 7,000
    const table = screen.getByRole("table");
    expect(within(table).getAllByRole("row")[1]).toHaveTextContent("₹10,000.00₹7,000.00");
    await userEvent.click(
      screen.getByRole("button", { name: "Check v3 against every transaction" }),
    );
    await waitFor(() => expect(posts.some((p) => p.path === "preview")).toBe(true));
    // the check previews the edited YAML and saves nothing
    const checked = posts.find((p) => p.path === "preview")?.body as { yaml: string };
    expect(checked.yaml).toContain("version: 3");
    expect(checked.yaml).toContain("{id: loop, outcome: looped, value: -120}");
    expect(posts.some((p) => p.path === "/configs")).toBe(false);
    expect(await screen.findByText(/It agrees with the slider/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Publish v3" }));
    // publishing saves the draft, then publishes it
    await waitFor(() => expect(posts.some((p) => p.path === "/configs")).toBe(true));
    const draft = posts.find((p) => p.path === "/configs")?.body as { yaml: string };
    expect(draft.yaml).toBe(checked.yaml);
    await waitFor(() => expect(posts.some((p) => p.path === "publish alpha_ops")).toBe(true));
    expect(posts.find((p) => p.path === "publish alpha_ops")?.body).toMatchObject({
      version: 3,
      rescore: true,
    });
    expect(await screen.findByText(/100 transactions re-scored/)).toBeInTheDocument();
  });

  it("shows what any earlier version changed, from the list or the URL", async () => {
    serve();
    const asked: string[] = [];
    server.use(
      http.get(`${API}/configs/alpha_ops/versions`, () =>
        HttpResponse.json([version(3), version(2), version(1)]),
      ),
      http.get(`${API}/configs/alpha_ops/diff`, ({ request }) => {
        const q = new URL(request.url).searchParams;
        asked.push(`${q.get("a")}-${q.get("b")}`);
        return HttpResponse.json({
          industry: "alpha_ops",
          a: Number(q.get("a")),
          b: Number(q.get("b")),
          text: "--- a\n+++ b\n@@ -1,1 +1,1 @@\n-  - {id: loop, value: -6}\n+  - {id: loop, value: -9}",
          changes: [],
        });
      }),
    );
    const { router } = renderApp("/config?industry=alpha_ops&period=2026-11&diff=2");
    expect(
      await screen.findByRole("region", { name: "Changes from v1 to v2" }),
    ).toBeInTheDocument();
    expect(asked).toContain("1-2");
    // from the list: what v3 changed
    await userEvent.click(await screen.findByRole("button", { name: "Show what v3 changed" }));
    expect(
      await screen.findByRole("region", { name: "Changes from v2 to v3" }),
    ).toBeInTheDocument();
    expect(search(router).get("diff")).toBe("3");
  });

  it("a check that is discarded leaves the versions as they were", async () => {
    const posts = serve();
    renderApp("/config?industry=alpha_ops&period=2026-11");
    const slider = await screen.findByLabelText("Any type, looped");
    fireEvent.change(slider, { target: { value: "120" } });
    await userEvent.click(
      screen.getByRole("button", { name: "Check v3 against every transaction" }),
    );
    expect(await screen.findByText(/It agrees with the slider/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Discard" }));
    // nothing saved: no draft, no publish, and the next check is still v3
    expect(posts.map((p) => p.path)).toEqual(["preview"]);
    fireEvent.change(slider, { target: { value: "150" } });
    expect(
      screen.getByRole("button", { name: "Check v3 against every transaction" }),
    ).toBeInTheDocument();
  });

  it("adds an industry from YAML: problems first, then a draft to publish", async () => {
    const posts = serve();
    renderApp("/config?industry=alpha_ops&period=2026-11");
    await userEvent.click(await screen.findByRole("button", { name: "New industry from YAML" }));
    const dialog = await screen.findByRole("dialog", { name: "New industry from YAML" });
    await userEvent.type(within(dialog).getByLabelText("Industry name"), "gamma_ops");
    fireEvent.change(within(dialog).getByLabelText("Or paste it"), {
      target: { value: "broken: yes" },
    });
    await userEvent.click(within(dialog).getByRole("button", { name: "Validate and save draft" }));
    expect(await within(dialog).findByRole("alert")).toHaveTextContent("currency: required");
    fireEvent.change(within(dialog).getByLabelText("Or paste it"), { target: { value: YAML } });
    await userEvent.click(within(dialog).getByRole("button", { name: "Validate and save draft" }));
    expect(await within(dialog).findByText("Valid. Saved as draft v3.")).toBeInTheDocument();
    await userEvent.click(within(dialog).getByRole("button", { name: "Publish v3" }));
    expect(
      await within(dialog).findByText(/gamma_ops is in the industry select now/),
    ).toBeInTheDocument();
    expect(posts.some((p) => p.path === "publish gamma_ops")).toBe(true);
  });
});
