/**
 * "Ask the judge now": one free-model request for one waiting transaction. Disabled,
 * with the reason, when asking cannot work (off, or paused at the day's limit, the
 * reserve or the hourly cap).
 */
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import { post, type S } from "../api/client";
import { useJudgeStatus } from "../api/queries";

export function AskJudge({ id, tenant }: { id: string; tenant: string }) {
  const client = useQueryClient();
  // off or paused (the day's limit, the reserve, the hourly cap): the button cannot
  // work, so it is disabled with the reason instead of failing on a click
  const blocked = useJudgeStatus().data?.ask_blocked ?? null;
  const [state, setState] = useState<"idle" | "asking" | "waiting">("idle");
  const [detail, setDetail] = useState<string | null>(null);
  const ask = async () => {
    setState("asking");
    setDetail(null);
    try {
      const out = await post<S["JudgeNowOut"]>(
        `/transactions/${encodeURIComponent(id)}/judge?tenant=${encodeURIComponent(tenant)}`,
        {},
      );
      if (out.status === "judged") {
        setState("idle");
        await client.invalidateQueries();
        return;
      }
      setState("waiting");
      setDetail(out.detail ?? null);
    } catch {
      setState("waiting");
      setDetail("the judge did not answer");
    }
  };
  return (
    <div className="tools">
      <button
        className="btn"
        type="button"
        disabled={state === "asking" || blocked != null}
        aria-describedby={blocked ? `ask-blocked-${id}` : undefined}
        onClick={() => void ask()}
      >
        {state === "asking" ? "Asking the judge" : "Ask the judge now"}
      </button>
      {blocked && state !== "waiting" && (
        <p className="note" id={`ask-blocked-${id}`}>
          {`The judge cannot be asked now: ${blocked}.`}
        </p>
      )}
      {state === "waiting" && (
        <p className="note" role="status">
          Still waiting for the judge or a person{detail ? `: ${detail}` : ""}.
        </p>
      )}
    </div>
  );
}
