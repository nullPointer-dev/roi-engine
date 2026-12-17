/** Upload a CSV or JSON-lines file of events: POST /transactions/upload. */
import * as Dialog from "@radix-ui/react-dialog";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import { API_BASE, ApiError, type S } from "../api/client";
import { count } from "../lib/format";

async function upload(file: File): Promise<S["IngestResponse"]> {
  const body = new FormData();
  body.append("file", file);
  const res = await fetch(`${API_BASE}/transactions/upload`, { method: "POST", body });
  const data: unknown = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = (data as { detail?: unknown } | null)?.detail;
    throw new ApiError(res.status, typeof detail === "string" ? detail : "upload failed");
  }
  return data as S["IngestResponse"];
}

export function UploadEvents({ locale, primary }: { locale: string; primary?: boolean }) {
  const client = useQueryClient();
  const [open, setOpen] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<S["IngestResponse"] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const send = async () => {
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      setResult(await upload(file));
      await client.invalidateQueries();
    } catch (e) {
      setError(e instanceof Error ? e.message : "upload failed");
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
          setFile(null);
          setResult(null);
          setError(null);
        }
      }}
    >
      <Dialog.Trigger asChild>
        <button className={primary ? "btn btn--primary" : "btn"} type="button">
          Upload a CSV
        </button>
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="dialog__overlay" />
        <Dialog.Content className="panel dialog">
          <Dialog.Title asChild>
            <h2>Upload events</h2>
          </Dialog.Title>
          <Dialog.Description className="prose">
            A CSV, or JSON lines with one event per line. Events already stored are ignored, so
            uploading the same file twice counts nothing twice.
          </Dialog.Description>
          <input
            className="input"
            type="file"
            accept=".csv,.jsonl,.json,text/csv"
            aria-label="Events file"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />
          {error && (
            <p className="callout" role="alert">
              {error}
            </p>
          )}
          {result && (
            <p className="callout" role="status">
              {count(result.accepted, locale)} events stored, {count(result.duplicates, locale)}{" "}
              already known, {count(result.transactions, locale)} transactions scored
              {result.rejected.length
                ? `, ${count(result.rejected.length, locale)} lines rejected`
                : ""}
              .
            </p>
          )}
          <div className="tools">
            <Dialog.Close asChild>
              <button className="btn" type="button">
                {result ? "Done" : "Cancel"}
              </button>
            </Dialog.Close>
            <button
              className="btn btn--primary"
              type="button"
              disabled={!file || busy}
              onClick={() => void send()}
            >
              {busy ? "Uploading" : "Upload"}
            </button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
