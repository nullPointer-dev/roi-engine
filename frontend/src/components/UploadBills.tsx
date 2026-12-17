/**
 * Upload a period's bills (POST /actuals): a CSV with a header row, or a JSON list.
 * Every transaction in the period is re-allocated against them.
 */
import * as Dialog from "@radix-ui/react-dialog";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import { ApiError, post, type S } from "../api/client";
import { parseBills } from "../lib/bills";

export function UploadBills({
  industry,
  period,
  periodName,
  pools,
}: {
  industry: string;
  period: string;
  periodName: string;
  pools: string[];
}) {
  const client = useQueryClient();
  const [open, setOpen] = useState(false);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState<string | null>(null);
  const [problems, setProblems] = useState<string[]>([]);

  const send = async () => {
    setBusy(true);
    setProblems([]);
    setDone(null);
    try {
      const bills = parseBills(text, industry, period);
      const out = await post<S["ReconciliationOut"][]>("/actuals", bills);
      await client.invalidateQueries();
      const periods = out.flatMap((r) => r.periods.map((p) => p.period));
      setDone(
        `${bills.length} ${bills.length === 1 ? "bill" : "bills"} recorded. ${periods.join(" and ")} re-allocated.`,
      );
    } catch (e) {
      if (e instanceof ApiError) setProblems(e.problems.length ? e.problems : [e.message]);
      else setProblems([e instanceof Error ? e.message : "upload failed"]);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog.Root
      open={open}
      onOpenChange={(o) => {
        setOpen(o);
        if (!o) {
          setText("");
          setDone(null);
          setProblems([]);
        }
      }}
    >
      <Dialog.Trigger asChild>
        <button className="btn btn--primary" type="button">
          Upload bills
        </button>
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="dialog__overlay" />
        <Dialog.Content className="panel dialog">
          <Dialog.Title asChild>
            <h2>Upload bills</h2>
          </Dialog.Title>
          <Dialog.Description className="prose">
            One row per bill: pool and amount, and optionally currency, capacity_units and period.
            The period defaults to {periodName}. Every transaction in the period is re-allocated,
            and unused capacity stays on its own line.
          </Dialog.Description>
          {pools.length > 0 && <p className="note">Pools: {pools.join(", ")}</p>}
          <label className="field" htmlFor="bills-file">
            <span>File</span>
          </label>
          <input
            id="bills-file"
            className="input"
            type="file"
            accept=".csv,.json,text/csv,application/json"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void file.text().then(setText);
            }}
          />
          <label className="field" htmlFor="bills-text">
            <span>Or paste them</span>
          </label>
          <textarea
            id="bills-text"
            className="input code"
            rows={5}
            value={text}
            placeholder={"pool,amount,currency\n"}
            onChange={(e) => setText(e.target.value)}
          />
          {problems.length > 0 && (
            <div className="callout" role="alert">
              <p>The bills were not recorded:</p>
              <ul>
                {problems.map((p) => (
                  <li key={p}>{p}</li>
                ))}
              </ul>
            </div>
          )}
          {done && (
            <p className="callout" role="status">
              {done}
            </p>
          )}
          <div className="tools">
            <Dialog.Close asChild>
              <button className="btn" type="button">
                {done ? "Done" : "Cancel"}
              </button>
            </Dialog.Close>
            <button
              className="btn btn--primary"
              type="button"
              disabled={!text.trim() || busy}
              onClick={() => void send()}
            >
              {busy ? "Recording" : "Record bills"}
            </button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
