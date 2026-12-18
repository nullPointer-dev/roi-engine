import { act, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { ServerGate } from "./ServerGate";

describe("server gate", () => {
  it("shows the app at once when the server answers", async () => {
    render(
      <ServerGate probe={() => Promise.resolve(true)}>
        <p>the app</p>
      </ServerGate>,
    );
    expect(await screen.findByText("the app")).toBeInTheDocument();
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
  });

  it("says the server is waking after 3 seconds, never an error, then opens", async () => {
    vi.useFakeTimers();
    let up = false;
    const probe = vi.fn(() => Promise.resolve(up));
    render(
      <ServerGate probe={probe} delays={[1000]}>
        <p>the app</p>
      </ServerGate>,
    );
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2900);
    });
    expect(screen.queryByRole("status")).not.toBeInTheDocument(); // nothing for 3 s
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });
    expect(screen.getByRole("status")).toHaveTextContent(
      "The demo server sleeps when nobody is using it. Waking it takes about a minute.",
    );
    expect(screen.queryByText(/error/i)).not.toBeInTheDocument();
    up = true;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1100);
    });
    expect(screen.getByText("the app")).toBeInTheDocument();
    expect(probe.mock.calls.length).toBeGreaterThan(2); // it kept retrying
    vi.useRealTimers();
  });
});
