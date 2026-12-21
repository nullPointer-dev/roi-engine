/* global document */
// The README's screenshots (make screenshots): every tab at 1280x800 and Overview at 390
// px wide, from a running app, into docs/screenshots/. Playwright here is only a capture
// tool, driving the installed Chrome: there are no assertions and CI does not run it.
//
//   node scripts/screenshots.mjs [base URL] [industry] [period]
//
// scripts/screenshots.sh starts what it captures: the self-contained keyless image (the
// Dockerfile's deploy stage, seeded with the committed judge cache) behind vite preview.
import { mkdir } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { chromium } from "playwright";

const here = dirname(fileURLToPath(import.meta.url));
const out = resolve(here, "../../docs/screenshots");
const base = (process.argv[2] ?? "http://localhost:4173").replace(/\/$/, "");
const industry = process.argv[3] ?? "chatbot";
const period = process.argv[4] ?? "2026-11";
const query = `industry=${encodeURIComponent(industry)}&period=${encodeURIComponent(period)}`;

// SHOTS_TXN: a receipt to open on Transactions (a judge-decided one shows the whole
// decision trail); SHOTS_DIFF: the version whose changes Config shows (one that changes a
// value or penalty); SHOTS_ONLY: a comma-separated subset of the names below.
const txn = process.env.SHOTS_TXN;
const diff = process.env.SHOTS_DIFF;
const only = (process.env.SHOTS_ONLY ?? "").split(",").filter(Boolean);

/** Config: move the looped penalty's slider a few steps, so the impact preview shows a
 * change. Client-side only: nothing is checked or published. */
async function moveSlider(page) {
  const rule = page.getByLabel("Value or penalty");
  const options = await rule.locator("option").allTextContents();
  const looped = options.find((o) => /looped/i.test(o));
  if (looped) await rule.selectOption({ label: looped });
  const slider = page.locator("#ruleValue");
  await slider.focus();
  for (let i = 0; i < 4; i++) await page.keyboard.press("ArrowRight");
}

/** Transactions: bring the receipt's decision trail into view, so the judge's step shows. */
async function showTrail(page) {
  const trail = page.getByRole("list", { name: "How it was decided" });
  if (await trail.count()) await trail.scrollIntoViewIfNeeded();
}

const TABS = [
  ["1-overview", "/"],
  ["2-flows", "/flows"],
  ["3-compare", "/compare"],
  ["4-transactions", "/transactions", txn ? `&txn=${encodeURIComponent(txn)}` : "", showTrail],
  ["5-costs", "/costs"],
  ["6-config", "/config", diff ? `&diff=${encodeURIComponent(diff)}` : "", moveSlider],
  ["7-review", "/review"],
];

/** Wait until the page has its data: no request in flight, no skeleton, fonts loaded. */
async function settled(page) {
  await page.waitForLoadState("networkidle");
  await page.waitForFunction(
    () =>
      document.fonts.status === "loaded" &&
      !document.querySelector('[aria-busy="true"], .skeleton, [class*="skeleton"]'),
    null,
    { timeout: 60_000 },
  );
  await page.waitForTimeout(500); // charts finish their first paint
}

async function capture(browser, name, path, viewport, extra = "", prepare = null) {
  const page = await browser.newPage({ viewport, reducedMotion: "reduce", deviceScaleFactor: 1 });
  await page.goto(`${base}${path}?${query}${extra}`);
  await settled(page);
  if (prepare) {
    await prepare(page);
    await settled(page);
  }
  const file = resolve(out, `${name}.png`);
  await page.screenshot({ path: file });
  await page.close();
  console.log(`wrote ${file}`);
}

await mkdir(out, { recursive: true });
const browser = await chromium.launch({ channel: "chrome" });
try {
  for (const [name, path, extra, prepare] of TABS) {
    if (only.length && !only.includes(name)) continue;
    await capture(browser, name, path, { width: 1280, height: 800 }, extra, prepare);
  }
  if (!only.length || only.includes("overview-390")) {
    await capture(browser, "overview-390", "/", { width: 390, height: 844 });
  }
} finally {
  await browser.close();
}
