/**
 * Chart colours and fonts, read from the theme's tokens at runtime (never literals).
 * --viz-hi is the one series that argues (losses, loops, penalties); everything
 * else stays in the neutral ramp.
 */

const cache = new Map<string, string>();

/** Resolve any CSS colour to an RGBA string through a 1px canvas, so ECharts can parse oklch tokens. */
function toRgba(colour: string): string | null {
  if (typeof document === "undefined" || navigator.userAgent.includes("jsdom")) return null;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 1;
  let ctx: CanvasRenderingContext2D | null = null;
  try {
    ctx = canvas.getContext("2d", { willReadFrequently: true });
  } catch {
    return null; // no canvas (tests)
  }
  if (!ctx) return null;
  ctx.fillStyle = colour;
  ctx.fillRect(0, 0, 1, 1);
  const [r, g, b, a] = ctx.getImageData(0, 0, 1, 1).data;
  return `${"rgba"}(${r}, ${g}, ${b}, ${(a ?? 255) / 255})`;
}

export function token(name: string): string {
  const hit = cache.get(name);
  if (hit) return hit;
  const raw =
    typeof document === "undefined"
      ? ""
      : getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const value = (name.startsWith("--font") ? raw : toRgba(raw)) ?? raw;
  if (value) cache.set(name, value);
  return value;
}

export type Viz = {
  main: string;
  hi: string;
  ctx: string;
  grid: string;
  base: string;
  label: string;
  halo: string;
  ink: string;
  font: string;
};

export function viz(): Viz {
  return {
    main: token("--viz-main"),
    hi: token("--viz-hi"),
    ctx: token("--viz-ctx"),
    grid: token("--viz-grid"),
    base: token("--viz-base"),
    label: token("--viz-label"),
    halo: token("--halo"),
    ink: token("--color-ink"),
    font: token("--font-body"),
  };
}
