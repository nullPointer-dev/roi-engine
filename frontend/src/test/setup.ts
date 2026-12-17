import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { createElement } from "react";
import { afterAll, afterEach, beforeAll, vi } from "vitest";

import { server } from "./server";

beforeAll(() => server.listen({ onUnhandledFrame: "error" }));
afterEach(() => {
  cleanup();
  server.resetHandlers();
});
afterAll(() => server.close());

// jsdom has no canvas: charts render as a stub that exposes their option, so tests
// can check what a chart would draw.
vi.mock("echarts-for-react/lib/core", () => ({
  default: (props: { option: unknown }) =>
    createElement("div", { "data-testid": "chart", "data-option": JSON.stringify(props.option) }),
}));
