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

const TABS = [
  ["overview", "/"],
  ["flows", "/flows"],
  ["compare", "/compare"],
  ["transactions", "/transactions"],
  ["costs", "/costs"],
  ["config", "/config"],
  ["review", "/review"],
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

async function capture(browser, name, path, viewport) {
  const page = await browser.newPage({ viewport, reducedMotion: "reduce", deviceScaleFactor: 1 });
  await page.goto(`${base}${path}?${query}`);
  await settled(page);
  const file = resolve(out, `${name}.png`);
  await page.screenshot({ path: file });
  await page.close();
  console.log(`wrote ${file}`);
}

await mkdir(out, { recursive: true });
const browser = await chromium.launch({ channel: "chrome" });
try {
  for (const [i, [name, path]] of TABS.entries()) {
    await capture(browser, `${i + 1}-${name}`, path, { width: 1280, height: 800 });
  }
  await capture(browser, "overview-390", "/", { width: 390, height: 844 });
} finally {
  await browser.close();
}
