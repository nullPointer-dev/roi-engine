/** Loading, empty and error states (design/Coral-States.dc.html). */
import type { ReactNode } from "react";

import { ApiError } from "../api/client";

const WIDTHS = ["sk--w80", "sk--w60", "sk--w40", "sk--w60", "sk--w25"];

/** A skeleton in the shape of the rows that are coming. */
export function SkeletonRows({ columns = 5, rows = 5 }: { columns?: number; rows?: number }) {
  return (
    <table className="tbl" aria-hidden="true">
      <tbody>
        {Array.from({ length: rows }, (_, r) => (
          <tr key={r}>
            {Array.from({ length: columns }, (_, c) => (
              <td key={c}>
                <span className={`sk ${WIDTHS[c % WIDTHS.length]}`} />
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function SkeletonBlock({ lines = 4 }: { lines?: number }) {
  return (
    <div className="flex flex-col gap-sm" aria-hidden="true">
      {Array.from({ length: lines }, (_, i) => (
        <span key={i} className={`sk ${WIDTHS[i % WIDTHS.length]}`} />
      ))}
    </div>
  );
}

/** What belongs here, and the one action that fills it. */
export function EmptyState({
  title,
  children,
  action,
}: {
  title: string;
  children?: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div className="state">
      <h3>{title}</h3>
      {children && <p className="prose">{children}</p>}
      {action}
    </div>
  );
}

function explain(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status >= 500) return "The scoring service hit an error.";
    return error.message.charAt(0).toUpperCase() + error.message.slice(1) + ".";
  }
  return "The scoring service didn't answer.";
}

/** What broke, and what to do next. */
export function ErrorState({
  what,
  error,
  onRetry,
}: {
  what: string;
  error: unknown;
  onRetry?: () => void;
}) {
  return (
    <div className="state" role="alert">
      <h3>{what} didn’t load</h3>
      <p className="prose">
        {explain(error)} Your filters are kept. Try again, or check that the API is running if this
        keeps happening.
      </p>
      {onRetry && (
        <button className="btn btn--primary" type="button" onClick={onRetry}>
          Try again
        </button>
      )}
    </div>
  );
}

type QueryLike<T> = {
  data: T | undefined;
  isPending: boolean;
  isError: boolean;
  error: unknown;
  refetch: () => unknown;
};

/**
 * Every region that loads data goes through here: a skeleton while loading, the
 * error state with a retry, the empty state, or the content.
 */
export function Region<T>({
  query,
  what,
  skeleton = <SkeletonRows />,
  isEmpty,
  empty,
  children,
}: {
  query: QueryLike<T>;
  what: string;
  skeleton?: ReactNode;
  isEmpty?: (data: T) => boolean;
  empty?: ReactNode;
  children: (data: T) => ReactNode;
}) {
  if (query.isPending) return <div aria-busy="true">{skeleton}</div>;
  if (query.isError || query.data === undefined) {
    return <ErrorState what={what} error={query.error} onRetry={() => void query.refetch()} />;
  }
  if (isEmpty?.(query.data)) {
    return <>{empty ?? <EmptyState title={`No ${what.toLowerCase()} in this period`} />}</>;
  }
  return <>{children(query.data)}</>;
}
