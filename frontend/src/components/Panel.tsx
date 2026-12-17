import type { ReactNode } from "react";

/** The one container recipe: a titled panel. Titles state the insight, not the metric. */
export function Panel({
  id,
  title,
  note,
  tools,
  className = "",
  as: Tag = "section",
  children,
}: {
  id: string;
  title: ReactNode;
  note?: ReactNode;
  tools?: ReactNode;
  className?: string;
  as?: "section" | "aside";
  children: ReactNode;
}) {
  return (
    <Tag className={`panel ${className}`.trim()} aria-labelledby={id}>
      <div className="panel__head">
        <div>
          <h2 id={id}>{title}</h2>
          {note && <p className="note">{note}</p>}
        </div>
        {tools}
      </div>
      {children}
    </Tag>
  );
}
