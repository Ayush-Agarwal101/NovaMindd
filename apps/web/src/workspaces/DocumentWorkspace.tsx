import { useState, type FormEvent } from "react";
import type { Answer, ArtifactPreview, DetailedCaptureMode, DocumentInfo } from "../types/api";
import {
  IconAlert,
  IconArrowRight,
  IconCheck,
  IconDocument,
  IconDownload,
  IconLock,
  IconTrash,
  IconUpload,
} from "../components/Icons";
import { EvidenceAccordion } from "../components/EvidenceAccordion";
import { MarkdownContent } from "../components/MarkdownContent";
import { ModelTracePanel } from "../components/ModelTracePanel";
import { ReportExportActions } from "../components/ReportExportActions";
import { formatDateTime } from "../components/StatusBadge";
import { reportCitations, reportText, sourceNameByDocumentId } from "./reportText";

export const MAX_DOCUMENT_SELECTION = 8;

export function toggleSelectedDocumentIds(
  current: string[],
  documentId: string,
  maxSelection = MAX_DOCUMENT_SELECTION,
): { next: string[]; limitReached: boolean } {
  if (current.includes(documentId)) {
    return { next: current.filter((id) => id !== documentId), limitReached: false };
  }
  if (current.length >= maxSelection) {
    return { next: current, limitReached: true };
  }
  return { next: [...current, documentId], limitReached: false };
}

export function DocumentWorkspace(props: {
  documents: DocumentInfo[];
  selectedId: string;
  selectedIds?: string[];
  selectedDocument?: DocumentInfo;
  answer: Answer | null;
  answerKind: "answer" | "summary";
  question: string;
  busyAction: string;
  detailedCaptureMode?: DetailedCaptureMode;
  artifactObjective: string;
  artifactFormat: "docx" | "xlsx" | "pptx";
  artifactPreview: ArtifactPreview | null;
  artifactLink: string;
  setSelectedId: (id: string) => void;
  setSelectedIds?: (ids: string[]) => void;
  setQuestion: (question: string) => void;
  setArtifactObjective: (objective: string) => void;
  setArtifactFormat: (format: "docx" | "xlsx" | "pptx") => void;
  upload: (file?: File) => Promise<DocumentInfo | undefined>;
  ask: (question: string, kind: "answer" | "summary", captureDetails?: boolean) => Promise<void>;
  prepareArtifact: (event: FormEvent<HTMLFormElement>) => Promise<void>;
  approveAndRender: () => void;
  removeDocument: (id: string) => void;
}) {
  const busy = Boolean(props.busyAction);
  const [captureDetails, setCaptureDetails] = useState(false);
  const [selectionNotice, setSelectionNotice] = useState("");
  const activeIds =
    props.selectedIds && props.selectedIds.length > 0
      ? props.selectedIds
      : props.selectedId
        ? [props.selectedId]
        : [];
  const docById = new Map(props.documents.map((doc) => [doc.document_id, doc]));
  const selectedDocuments = activeIds
    .map((id) => docById.get(id))
    .filter((doc): doc is DocumentInfo => Boolean(doc));
  const isMultiDocument = activeIds.length > 1;
  const primaryDocument = selectedDocuments[0] ?? props.selectedDocument;

  function handleToggleSelection(documentId: string) {
    if (!props.setSelectedIds) {
      props.setSelectedId(documentId);
      return;
    }
    const { next, limitReached } = toggleSelectedDocumentIds(activeIds, documentId);
    if (limitReached) {
      setSelectionNotice(`You can select up to ${MAX_DOCUMENT_SELECTION} documents per question.`);
      return;
    }
    setSelectionNotice("");
    props.setSelectedIds(next);
  }

  function askOnce(question: string, kind: "answer" | "summary") {
    const capture = captureDetails;
    setCaptureDetails(false);
    void props.ask(question, kind, capture);
  }

  return (
    <div className="document-workspace">
      <div className="document-studio">
        {/* Left Rail: Document Library */}
        <aside className="doc-library-pane" aria-label="Document Library">
          <div className="pane-header">
            <div>
              <h2>Document Library</h2>
            </div>
            {props.documents.length > 0 && (
              <span className="count-pill mono">
                {isMultiDocument
                  ? `${activeIds.length}/${MAX_DOCUMENT_SELECTION}`
                  : props.documents.length}
              </span>
            )}
          </div>

          <label className={`dropzone-compact ${busy ? "disabled" : ""}`}>
            <input
              type="file"
              accept="application/pdf,.pdf,image/png,.png,image/jpeg,.jpg,.jpeg,image/tiff,.tif,.tiff"
              disabled={busy}
              onChange={(event) => {
                void props.upload(event.target.files?.[0]);
                event.currentTarget.value = "";
              }}
            />
            <span className="dropzone-icon">
              {props.busyAction === "upload" ? <span className="spinner" /> : <IconUpload size={16} />}
            </span>
            <div className="dropzone-copy">
              <strong>
                {props.busyAction === "upload" ? "Uploading document…" : "Upload Document"}
              </strong>
              <span>PDF, PNG, JPEG, TIFF · max 25 MiB / 500 pages</span>
            </div>
          </label>

          <div className="doc-list">
            {props.documents.length === 0 ? (
              <div className="empty-panel compact">
                <strong>No documents uploaded</strong>
                <p>Upload a PDF or image to analyse it locally.</p>
              </div>
            ) : (
              props.documents.map((doc) => {
                const selected = activeIds.includes(doc.document_id);
                const ext = doc.filename.split(".").pop()?.slice(0, 4).toUpperCase() ?? "DOC";
                return (
                  <div
                    key={doc.document_id}
                    className={`doc-list-item ${selected ? "selected" : ""}`}
                    title={doc.filename}
                  >
                    {props.setSelectedIds && (
                      <input
                        type="checkbox"
                        className="doc-multi-checkbox"
                        checked={selected}
                        disabled={busy}
                        aria-label={`Include ${doc.filename} in selection`}
                        onChange={() => handleToggleSelection(doc.document_id)}
                      />
                    )}
                    <button
                      type="button"
                      className="doc-list-select filename-tooltip-host"
                      title={doc.filename}
                      data-fullname={doc.filename}
                      aria-label={`${doc.filename}, ${doc.page_count} pages`}
                      onClick={() => {
                        setSelectionNotice("");
                        props.setSelectedId(doc.document_id);
                      }}
                    >
                      <span className="doc-ext-badge mono">{ext}</span>
                      <span className="doc-item-info">
                        <strong>{doc.filename}</strong>
                        <span className="mono">
                          {doc.page_count} page{doc.page_count === 1 ? "" : "s"} ·{" "}
                          {doc.ingestion_status}
                        </span>
                      </span>
                    </button>
                    <button
                      type="button"
                      className="icon-btn doc-delete-btn"
                      onClick={() => props.removeDocument(doc.document_id)}
                      disabled={busy}
                      title={`Delete ${doc.filename}`}
                      aria-label={`Delete ${doc.filename}`}
                    >
                      <IconTrash size={14} />
                    </button>
                  </div>
                );
              })
            )}
          </div>

          <div className="pane-footer">Documents are stored locally on this device.</div>
        </aside>

        {/* Right Primary Analysis Workspace */}
        <section className="doc-analysis-pane">
          {selectionNotice && (
            <div className="notice-banner notice-warning" role="status">
              <IconAlert size={16} />
              <span>{selectionNotice}</span>
            </div>
          )}
          {activeIds.length === 0 || (!primaryDocument && selectedDocuments.length === 0) ? (
            <div className="empty-panel centered">
              <IconDocument size={28} />
              <h3>Select or upload a document</h3>
              <p>
                Upload a PDF or image to summarize its contents, ask questions with page references,
                and create reports locally.
              </p>
            </div>
          ) : (
            <>
              <header className="doc-active-bar">
                <div className="doc-active-info">
                  {isMultiDocument ? (
                    <>
                      <span className="eyebrow-label">
                        Selected Documents ({selectedDocuments.length || activeIds.length} / {MAX_DOCUMENT_SELECTION})
                      </span>
                      <h2>Multi-Document Intelligence</h2>
                      <div className="doc-selected-chips" aria-label="Selected documents">
                        {activeIds.map((docId) => {
                          const doc = docById.get(docId);
                          const label = doc?.filename ?? `Missing document (${docId.slice(0, 8)}…)`;
                          return (
                            <span
                              key={docId}
                              className={`doc-selected-chip ${doc ? "" : "missing"}`}
                              title={doc ? doc.filename : `Missing document ${docId}`}
                            >
                              <span>{label}</span>
                              <button
                                type="button"
                                className="doc-selected-chip-remove"
                                disabled={busy}
                                aria-label={`Remove ${label} from selection`}
                                onClick={() => handleToggleSelection(docId)}
                              >
                                ×
                              </button>
                            </span>
                          );
                        })}
                      </div>
                    </>
                  ) : (
                    <>
                      <span className="eyebrow-label">Selected Document</span>
                      <h2 title={primaryDocument!.filename}>{primaryDocument!.filename}</h2>
                      <div className="doc-active-meta">
                        <span>{primaryDocument!.page_count} pages</span>
                        <span>·</span>
                        <span>Added {formatDateTime(primaryDocument!.created_at)}</span>
                      </div>
                      <details className="doc-metadata-details">
                        <summary>Document Details</summary>
                        <dl className="doc-metadata-grid mono">
                          <div>
                            <dt>Filename</dt>
                            <dd>{primaryDocument!.filename}</dd>
                          </div>
                          <div>
                            <dt>Document ID</dt>
                            <dd>{primaryDocument!.document_id}</dd>
                          </div>
                          <div>
                            <dt>Status</dt>
                            <dd>{primaryDocument!.ingestion_status}</dd>
                          </div>
                        </dl>
                      </details>
                    </>
                  )}
                </div>
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={busy || isMultiDocument}
                  title={
                    isMultiDocument
                      ? "Full-document summary supports one document at a time."
                      : undefined
                  }
                  onClick={() =>
                    askOnce("Summarise what this document is trying to say.", "summary")
                  }
                >
                  {props.busyAction === "summarize" ? (
                    <>
                      <span className="spinner" />
                      <span>Summarizing…</span>
                    </>
                  ) : (
                    <>
                      <IconDocument size={15} />
                      <span>Summarize Document</span>
                    </>
                  )}
                </button>
              </header>

              {/* Primary Interaction: Ask a Question */}
              <form
                className="doc-question-box doc-question-primary"
                onSubmit={(event) => {
                  event.preventDefault();
                  askOnce(props.question, "answer");
                }}
              >
                <label className="field">
                  <span className="field-label">Ask a Question</span>
                  <textarea
                    className="textarea"
                    value={props.question}
                    onChange={(event) => props.setQuestion(event.target.value)}
                    maxLength={2000}
                    disabled={busy}
                    placeholder={
                      isMultiDocument
                        ? "Ask anything across the selected documents..."
                        : "Ask anything about this document..."
                    }
                  />
                </label>
                <div className="doc-question-footer">
                  <span className="field-hint">
                    Summaries cover the full document. Answers include relevant page references.
                  </span>
                  <label className="diagnostics-enable-option">
                    <input
                      type="checkbox"
                      checked={captureDetails || props.detailedCaptureMode === "always" || props.detailedCaptureMode === "next"}
                      disabled={busy || props.detailedCaptureMode === "always" || props.detailedCaptureMode === "next"}
                      onChange={(event) => setCaptureDetails(event.target.checked)}
                    />
                    <span>
                      {props.detailedCaptureMode === "always"
                        ? "Detailed execution capture enabled globally (Settings)"
                        : props.detailedCaptureMode === "next"
                          ? "Detailed execution capture armed for next run (Settings)"
                          : "Capture detailed execution for next run (Q&A or Summary)"}
                    </span>
                  </label>
                  <button
                    type="submit"
                    className="btn btn-primary"
                    disabled={!props.question.trim() || busy}
                  >
                    {props.busyAction === "answer" ? (
                      <>
                        <span className="spinner" />
                        <span>Answering…</span>
                      </>
                    ) : (
                      <>
                        <span>Ask Question</span>
                        <IconArrowRight size={14} />
                      </>
                    )}
                  </button>
                </div>
              </form>

              {props.answer?.status === "insufficient_evidence" && (
                <div className="notice-banner notice-warning" role="status">
                  <IconAlert size={16} />
                  <div>
                    <strong>Insufficient evidence:</strong>{" "}
                    {props.answer.message ??
                      "The document did not provide enough evidence to answer this question."}
                  </div>
                </div>
              )}

              {props.answer?.status === "answered" && (
                <section className="doc-answer-panel" aria-live="polite">
                  <div className="section-head">
                    <div>
                      <span className="eyebrow-label">
                        {props.answerKind === "summary" ? "Document Summary" : "Answer"}
                      </span>
                      <h3>
                        {props.answerKind === "summary"
                          ? "Full-document summary"
                          : "Answer with page references"}
                      </h3>
                    </div>
                    <span className="badge badge-info mono">
                      {
                        new Set(
                          props.answer.claims.flatMap((c) => c.citations.map((x) => x.page_number)),
                        ).size
                      }{" "}
                      Page Reference(s)
                    </span>
                  </div>

                  <div className="claims-stack">
                    {props.answer.claims.map((claim, idx) => (
                      <article className="claim-block" key={`${idx}-${claim.text.slice(0, 24)}`}>
                        <MarkdownContent content={claim.text} />
                      </article>
                    ))}
                  </div>

                  {(() => {
                    const seen = new Set<string>();
                    const uniqueCitations = props.answer.claims
                      .flatMap((claim) => claim.citations)
                      .filter((citation) => {
                        if (seen.has(citation.evidence_id)) return false;
                        seen.add(citation.evidence_id);
                        return true;
                      });
                    if (uniqueCitations.length === 0) return null;
                    return (
                      <EvidenceAccordion
                        countLabel={`${uniqueCitations.length} page reference${uniqueCitations.length === 1 ? "" : "s"}`}
                      >
                        <div className="citations-grid">
                          {uniqueCitations.map((citation) => {
                            const docLabel =
                              citation.document_name ??
                              docById.get(citation.document_id)?.filename ??
                              citation.document_id;
                            return (
                              <details className="citation-chip" key={citation.evidence_id}>
                                <summary>
                                  <span className="citation-source-meta">
                                    <strong className="citation-doc-name">{docLabel}</strong>
                                    <span className="mono">Page {citation.page_number}</span>
                                    {citation.section && (
                                      <span className="citation-section-badge">{citation.section}</span>
                                    )}
                                  </span>
                                  <span className="mono muted-text">
                                    View source excerpt ({citation.excerpt.length.toLocaleString()} chars)
                                  </span>
                                </summary>
                                <blockquote>{citation.excerpt}</blockquote>
                              </details>
                            );
                          })}
                        </div>
                      </EvidenceAccordion>
                    );
                  })()}

                  <details className="trace-accordion">
                    <summary className="details-summary">
                      Model Orchestration Trace ({props.answer.model_trace?.length ?? 0})
                    </summary>
                    <ModelTracePanel events={props.answer.model_trace ?? []} />
                  </details>

                  <p className="field-hint">
                    Page references link to extracted passages. Review answers against the cited
                    excerpts before relying on them.
                  </p>
                  <ReportExportActions
                    title={props.answerKind === "summary" ? "Document Summary" : "Document Q&A"}
                    content={reportText({
                      subject: props.selectedDocument?.filename ?? "Document",
                      findings: props.answer.claims.map((claim) => claim.text),
                      citations: reportCitations(
                        props.answer.claims.flatMap((claim) => claim.citations),
                        sourceNameByDocumentId(props.documents),
                      ),
                    })}
                  />
                </section>
              )}

              {/* Secondary Interaction: Create a Document */}
              <section className="artifact-panel artifact-panel-secondary">
                <div className="section-head">
                  <div>
                    <h3>Create a Document</h3>
                    <p className="section-subnote">
                      You can review the document before creating it.
                    </p>
                  </div>
                  <span className="badge badge-neutral">
                    <IconLock size={11} />
                    <span>Review before creating</span>
                  </span>
                </div>

                <form
                  className="artifact-form-grid"
                  onSubmit={(event) => void props.prepareArtifact(event)}
                >
                  <label className="field">
                    <span className="field-label">What should the document include?</span>
                    <textarea
                      className="textarea"
                      value={props.artifactObjective}
                      onChange={(event) => props.setArtifactObjective(event.target.value)}
                      maxLength={2000}
                      disabled={busy}
                      placeholder="Describe the sections, comparisons, or key points to include…"
                    />
                  </label>
                  <div className="artifact-controls-row">
                    <label className="artifact-format-select">
                      <span className="meta-label">Document Format</span>
                      <select
                        className="select"
                        aria-label="Document Format"
                        value={props.artifactFormat}
                        disabled={busy}
                        onChange={(event) =>
                          props.setArtifactFormat(event.target.value as "docx" | "xlsx" | "pptx")
                        }
                      >
                        <option value="docx">DOCX — Word Report</option>
                        <option value="xlsx">XLSX — Excel Workbook</option>
                        <option value="pptx">PPTX — Presentation Deck</option>
                      </select>
                    </label>
                    <button
                      type="submit"
                      className="btn btn-secondary"
                      disabled={!props.artifactObjective.trim() || busy}
                    >
                      {props.busyAction === "artifact" ? (
                        <>
                          <span className="spinner" />
                          <span>Preparing preview…</span>
                        </>
                      ) : (
                        <>
                          <span>Preview Document</span>
                          <IconArrowRight size={14} />
                        </>
                      )}
                    </button>
                  </div>
                </form>

                {props.artifactPreview && (
                  <div className="artifact-preview-box">
                    <div className="artifact-preview-head">
                      <div>
                        <span className="eyebrow-label">
                          Preview · Expires in {props.artifactPreview.expires_in_seconds}s
                        </span>
                        <h4>{props.artifactPreview.title}</h4>
                      </div>
                      <span className="badge badge-info mono">
                        {props.artifactPreview.output_format.toUpperCase()}
                      </span>
                    </div>

                    <div className="artifact-steps-list">
                      {props.artifactPreview.steps.map((step, idx) => (
                        <div className="artifact-step-item" key={step.step_id}>
                          <span className="mono muted-text">0{idx + 1}</span>
                          <div>
                            <strong>{step.purpose}</strong>
                            <span className="mono muted-text">
                              {step.evidence_ids.length} source reference(s)
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>

                    <details className="trace-accordion">
                      <summary className="details-summary">Inspect document contents</summary>
                      <pre className="code-block">
                        {JSON.stringify(props.artifactPreview.preview, null, 2)}
                      </pre>
                    </details>

                    <div className="artifact-approve-bar">
                      <span className="field-hint">
                        Creating the file consumes a one-use approval for this exact preview.
                      </span>
                      <button
                        type="button"
                        className="btn btn-primary"
                        disabled={busy}
                        onClick={props.approveAndRender}
                      >
                        {props.busyAction === "render" ? (
                          <>
                            <span className="spinner" />
                            <span>Creating…</span>
                          </>
                        ) : (
                          <>
                            <IconDownload size={14} />
                            <span>
                              Approve &amp; Create {props.artifactPreview.output_format.toUpperCase()}
                            </span>
                          </>
                        )}
                      </button>
                    </div>
                    <ReportExportActions
                      title={props.artifactPreview.title}
                      content={reportText({
                        subject: props.selectedDocument?.filename ?? "Document",
                        structuredAnalysis: props.artifactPreview.preview,
                        citations: props.artifactPreview.evidence.map((item) => ({
                          sourceName: props.selectedDocument?.filename ?? "Source",
                          pageNumber: item.page_number,
                        })),
                      })}
                    />
                  </div>
                )}

                {props.artifactLink && (
                  <div className="notice-banner notice-success" role="status">
                    <IconCheck size={15} />
                    <span>
                      Created and downloaded <code className="mono">{props.artifactLink}</code>.
                    </span>
                  </div>
                )}
              </section>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
