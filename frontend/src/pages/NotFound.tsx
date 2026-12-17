import { Link } from "react-router";

import { PageHead } from "../components/PageHead";
import { EmptyState } from "../components/states";
import { useGlobal } from "../lib/global";

export function NotFoundPage() {
  const { linkTo } = useGlobal();
  return (
    <main className="page">
      <PageHead title="Not found" />
      <section className="panel" aria-label="Not found">
        <EmptyState
          title="There is no page at this address"
          action={
            <Link className="btn" to={linkTo("/")}>
              Go to the overview
            </Link>
          }
        />
      </section>
    </main>
  );
}
