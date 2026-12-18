import { http, HttpResponse } from "msw";
import { setupServer } from "msw/node";

import { API_BASE } from "../api/client";

/** The mock API for tests. Each test adds the handlers it needs; the server is always
 * awake, so the gate that waits for a sleeping server opens at once. */
export const server = setupServer(
  http.get(`*${API_BASE}/health`, () => HttpResponse.json({ status: "ok" })),
);
