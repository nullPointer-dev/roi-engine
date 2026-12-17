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
// can check what a chart would draw, and two buttons that fire the clicks ECharts
// would: one on the first point of the series, one on a mark point.
type StubProps = {
  option: unknown;
  onEvents?: { click?: (p: { componentType: string; dataIndex: number }) => void };
};
vi.mock("echarts-for-react/lib/core", () => ({
  default: (props: StubProps) =>
    createElement(
      "div",
      { "data-testid": "chart", "data-option": JSON.stringify(props.option) },
      createElement(
        "button",
        {
          type: "button",
          onClick: () => props.onEvents?.click?.({ componentType: "series", dataIndex: 0 }),
        },
        "Click the first point",
      ),
      createElement(
        "button",
        {
          type: "button",
          onClick: () => props.onEvents?.click?.({ componentType: "markPoint", dataIndex: 0 }),
        },
        "Click the marked point",
      ),
    ),
}));
