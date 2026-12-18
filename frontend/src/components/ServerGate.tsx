/**
 * Holds the app until the API answers. The free deploy's server sleeps after 15 idle
 * minutes and takes about a minute to wake. For the first 3 seconds nothing changes;
 * after that a calm notice says what is happening, and the health check keeps being
 * retried with backoff. Waking is never shown as an error.
 */
import { useEffect, useState, type ReactNode } from "react";

import { API_BASE } from "../api/client";

/** Shown wherever the demo runs on a server that forgets: set at build time. */
export const RESETS = import.meta.env.VITE_DEMO_RESETS === "1";

const DELAYS = [1000, 2000, 4000, 8000, 10000];

async function healthy(): Promise<boolean> {
  try {
    const res = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(10000) });
    return res.ok;
  } catch {
    return false;
  }
}

export function ServerGate({
  children,
  probe = healthy,
  delays = DELAYS,
  patience = 3000,
}: {
  children: ReactNode;
  probe?: () => Promise<boolean>;
  delays?: number[];
  patience?: number;
}) {
  const [state, setState] = useState<"checking" | "waking" | "up">("checking");

  useEffect(() => {
    let cancelled = false;
    const slow = setTimeout(() => {
      if (!cancelled) setState((s) => (s === "checking" ? "waking" : s));
    }, patience);
    void (async () => {
      for (let i = 0; !cancelled; i++) {
        if (await probe()) {
          if (!cancelled) setState("up");
          return;
        }
        await new Promise((r) => setTimeout(r, delays[Math.min(i, delays.length - 1)]));
      }
    })();
    return () => {
      cancelled = true;
      clearTimeout(slow);
    };
  }, [probe, delays, patience]);

  if (state === "up") return children;
  return (
    <div className="app t-coral">
      <header className="topbar">
        <div className="topbar__in">
          <span className="brand">ROI Engine</span>
        </div>
      </header>
      <main className="page">
        {state === "waking" && (
          <section className="panel" aria-label="Waking the demo server">
            <div className="state" role="status">
              <h3>Waking the demo server</h3>
              <p className="prose">
                The demo server sleeps when nobody is using it. Waking it takes about a minute.
              </p>
              <p className="note">This page opens on its own as soon as it is ready.</p>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}

/** One quiet line on a demo that resets: what is changed here is not kept. */
export function ResetNote() {
  if (!RESETS) return null;
  return (
    <p className="note page-note">
      This is a demo. Anything you change here resets when its server restarts.
    </p>
  );
}
