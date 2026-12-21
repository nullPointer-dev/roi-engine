/**
 * New industry from YAML: paste or upload a config, validate it into a draft, then
 * publish. The industry appears in the top-bar select without a restart.
 */
import * as Dialog from "@radix-ui/react-dialog";
import { useQueryClient } from "@tanstack/react-query";
import { useState, type ReactNode } from "react";
import { Link } from "react-router";

import { ApiError, post, type S } from "../api/client";

export function NewIndustry({ trigger }: { trigger?: ReactNode } = {}) {
  const client = useQueryClient();
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  const [yaml, setYaml] = useState("");
  const [draft, setDraft] = useState<S["VersionInfo"] | null>(null);
  const [published, setPublished] = useState(false);
  const [problems, setProblems] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);

  const reset = () => {
    setName("");
    setYaml("");
    setDraft(null);
    setPublished(false);
    setProblems([]);
  };

  const fail = (e: unknown) =>
    setProblems(
      e instanceof ApiError
        ? e.problems.length
          ? e.problems
          : [e.message]
        : ["something went wrong"],
    );

  const validate = async () => {
    setBusy(true);
    setProblems([]);
    try {
      setDraft(
        await post<S["VersionInfo"]>("/configs", {
          name: name.trim(),
          yaml,
          change_note: "Added from YAML",
        }),
      );
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
    }
  };

  const publish = async () => {
    if (!draft) return;
    setBusy(true);
    try {
      await post(`/configs/${encodeURIComponent(name.trim())}/publish`, {
        version: draft.version,
        change_note: "Added from YAML",
      });
      setPublished(true);
      await client.invalidateQueries();
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog.Root
      open={open}
      onOpenChange={(o) => {
        setOpen(o);
        if (!o) reset();
      }}
    >
      <Dialog.Trigger asChild>
        {trigger ?? (
          <button className="btn" type="button">
            New industry from YAML
          </button>
        )}
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="dialog__overlay" />
        <Dialog.Content className="panel dialog">
          <Dialog.Title asChild>
            <h2>New industry from YAML</h2>
          </Dialog.Title>
          <Dialog.Description className="prose">
            Paste or upload a config. It is validated and saved as a draft; publish it and the
            industry joins the select at the top, with no restart and no code.
          </Dialog.Description>
          <label className="field" htmlFor="industry-name">
            <span>Industry name</span>
          </label>
          <input
            id="industry-name"
            className="input"
            value={name}
            placeholder="lower_case_with_underscores"
            onChange={(e) => setName(e.target.value)}
            disabled={Boolean(draft)}
          />
          <label className="field" htmlFor="industry-file">
            <span>YAML file</span>
          </label>
          <input
            id="industry-file"
            className="input"
            type="file"
            accept=".yaml,.yml,text/yaml"
            disabled={Boolean(draft)}
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (!file) return;
              void file.text().then(setYaml);
              if (!name) setName(file.name.replace(/\.(ya?ml)$/i, "").replace(/^v\d+$/, ""));
            }}
          />
          <label className="field" htmlFor="industry-yaml">
            <span>Or paste it</span>
          </label>
          <textarea
            id="industry-yaml"
            className="input code"
            rows={10}
            value={yaml}
            disabled={Boolean(draft)}
            onChange={(e) => setYaml(e.target.value)}
          />
          {problems.length > 0 && (
            <div className="callout" role="alert">
              <p>The config is not valid yet:</p>
              <ul>
                {problems.map((p) => (
                  <li key={p}>{p}</li>
                ))}
              </ul>
            </div>
          )}
          {draft && !published && (
            <p className="callout" role="status">
              Valid. Saved as draft v{draft.version}.
            </p>
          )}
          {published && (
            <p className="callout" role="status">
              Published. {name} is in the industry select now.{" "}
              <Link
                to={`/?industry=${encodeURIComponent(name.trim())}`}
                onClick={() => setOpen(false)}
              >
                Open it
              </Link>
            </p>
          )}
          <div className="tools">
            <Dialog.Close asChild>
              <button className="btn" type="button">
                {published ? "Done" : "Cancel"}
              </button>
            </Dialog.Close>
            {!draft ? (
              <button
                className="btn btn--primary"
                type="button"
                disabled={busy || !name.trim() || !yaml.trim()}
                onClick={() => void validate()}
              >
                Validate and save draft
              </button>
            ) : (
              !published && (
                <button
                  className="btn btn--primary"
                  type="button"
                  disabled={busy}
                  onClick={() => void publish()}
                >
                  Publish v{draft.version}
                </button>
              )
            )}
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
