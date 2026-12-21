/**
 * A small typed client. Response types are generated from the API's OpenAPI
 * document (npm run gen:api), so a renamed field fails the type check.
 */
import type { components } from "./schema.gen";

export type S = components["schemas"];

export const API_BASE: string = import.meta.env.VITE_API_BASE ?? "/api";

/**
 * Where Live mode opens its event stream. On the deploy, the API's own URL
 * (VITE_STREAM_BASE): the static site's /api rewrite is not relied on for a long-lived
 * response. Behind nginx (docker compose), same-origin like every other call.
 */
export const STREAM_BASE: string = import.meta.env.VITE_STREAM_BASE ?? API_BASE;

export type Params = Record<string, string | number | boolean | null | undefined>;

export class ApiError extends Error {
  readonly status: number;
  readonly problems: string[];

  constructor(status: number, detail: string, problems: string[] = []) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.problems = problems;
  }
}

export function query(params: Params = {}): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== "") q.set(k, String(v));
  }
  const s = q.toString();
  return s ? `?${s}` : "";
}

async function parse<T>(res: Response): Promise<T> {
  const body: unknown = await res.json().catch(() => null);
  if (!res.ok) {
    const b = (body ?? {}) as { detail?: unknown; problems?: unknown };
    const detail = typeof b.detail === "string" ? b.detail : res.statusText || "request failed";
    const problems = Array.isArray(b.problems) ? b.problems.map(String) : [];
    throw new ApiError(res.status, detail, problems);
  }
  return body as T;
}

export async function get<T>(path: string, params?: Params, signal?: AbortSignal): Promise<T> {
  return parse<T>(await fetch(`${API_BASE}${path}${query(params)}`, { signal }));
}

export async function post<T>(path: string, body: unknown, params?: Params): Promise<T> {
  return parse<T>(
    await fetch(`${API_BASE}${path}${query(params)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  );
}

export async function del<T>(path: string, params?: Params): Promise<T> {
  return parse<T>(await fetch(`${API_BASE}${path}${query(params)}`, { method: "DELETE" }));
}
