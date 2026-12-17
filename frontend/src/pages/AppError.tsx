/**
 * The app-level error page, in the Coral style: anything that escapes a page lands
 * here with a plain message and a way back, never a raw stack trace.
 */
import { isRouteErrorResponse, Link, useRouteError } from "react-router";

function describe(error: unknown): string {
  if (isRouteErrorResponse(error)) return `${error.status} ${error.statusText}`.trim();
  if (error instanceof Error && error.message) return error.message;
  return "An unexpected error.";
}

export function AppError() {
  const error = useRouteError();
  return (
    <div className="app t-coral">
      <header className="topbar">
        <div className="topbar__in">
          <Link className="brand" to="/" aria-label="ROI Engine, overview">
            ROI Engine
          </Link>
        </div>
      </header>
      <main className="page">
        <section className="panel" aria-labelledby="app-error">
          <div className="state" role="alert">
            <h2 id="app-error">This page couldn’t be shown</h2>
            <p className="prose">
              {describe(error)} Your data is safe. Go back to the overview, or reload to try again;
              if a link brought you here, its address may be malformed.
            </p>
            <div className="tools">
              <Link className="btn btn--primary" to="/">
                Go to the overview
              </Link>
              <button className="btn" type="button" onClick={() => window.location.reload()}>
                Reload
              </button>
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}
