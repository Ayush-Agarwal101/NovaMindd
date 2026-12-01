import { useState } from "react";
import { api } from "../api/client";
import { IconAlert, IconCheck, IconDocument, IconDownload } from "./Icons";

export function ReportExportActions({ title, content }: { title: string; content: string }) {
  const [busy, setBusy] = useState<"pdf" | "docx" | "approve" | "">("");
  const [preview, setPreview] = useState<{
    approval_id: string;
    title: string;
    output_format: "pdf" | "docx";
    expires_in_seconds: number;
  } | null>(null);
  const [error, setError] = useState("");
  const [downloaded, setDownloaded] = useState("");

  if (!content.trim() || content.length > 120_000) return null;

  async function createPreview(format: "pdf" | "docx") {
    setBusy(format);
    setError("");
    setDownloaded("");
    try {
      setPreview(await api.prepareWorkspaceExport(title.trim().slice(0, 160), content, format));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not prepare the export.");
    } finally {
      setBusy("");
    }
  }

  async function approveAndDownload() {
    if (!preview || busy) return;
    setBusy("approve");
    setError("");
    try {
      await api.approve(preview.approval_id);
      const created = await api.renderWorkspaceExport(preview.approval_id);
      const response = await fetch(created.download_url);
      if (!response.ok) throw new Error("The export could not be downloaded.");
      const url = URL.createObjectURL(await response.blob());
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = created.filename;
      anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      setDownloaded(created.filename);
      setPreview(null);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not render the export.");
    } finally {
      setBusy("");
    }
  }

  return (
    <div className="workspace-export-actions">
      <div className="workflow-export-bar">
        <button type="button" className="btn btn-secondary btn-sm" disabled={Boolean(busy)} onClick={() => void createPreview("pdf")}>
          <IconDownload size={13} /> <span>{busy === "pdf" ? "Preparing…" : "Export PDF"}</span>
        </button>
        <button type="button" className="btn btn-secondary btn-sm" disabled={Boolean(busy)} onClick={() => void createPreview("docx")}>
          <IconDocument size={13} /> <span>{busy === "docx" ? "Preparing…" : "Export DOCX"}</span>
        </button>
      </div>
      {preview && (
        <div className="artifact-preview-box" role="group" aria-label="Review export">
          <strong>Review export</strong>
          <p className="field-hint">
            {preview.title} · {preview.output_format.toUpperCase()} · Expires in {preview.expires_in_seconds}s.
            Creating this file requires one-use approval.
          </p>
          <details>
            <summary className="details-summary">Review report contents</summary>
            <pre className="code-block export-content-preview">{content}</pre>
          </details>
          <button type="button" className="btn btn-primary btn-sm" disabled={Boolean(busy)} onClick={() => void approveAndDownload()}>
            {busy === "approve" ? "Creating…" : `Approve & Download ${preview.output_format.toUpperCase()}`}
          </button>
        </div>
      )}
      {error && <div className="notice-banner notice-danger" role="alert"><IconAlert size={14} /><span>{error}</span></div>}
      {downloaded && <div className="notice-banner notice-success" role="status"><IconCheck size={14} /><span>Downloaded <code>{downloaded}</code>.</span></div>}
    </div>
  );
}
