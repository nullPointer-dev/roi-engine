import type { ReactNode } from "react";

export function PageHead({
  title,
  sub,
  tools,
}: {
  title: string;
  sub?: ReactNode;
  tools?: ReactNode;
}) {
  return (
    <div className="head">
      <div>
        <h1>{title}</h1>
        {sub && <p className="sub">{sub}</p>}
      </div>
      {tools}
    </div>
  );
}
