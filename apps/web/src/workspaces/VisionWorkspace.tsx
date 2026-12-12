import { useEffect, useMemo, useState, type FormEvent } from "react";
import type { DetailedCaptureMode, VisionBatchResult, VisionResult, VisionTaskKind } from "../types/api";
import {
  MAX_VISION_IMAGES,
  MAX_VISION_TOTAL_BYTES,
  formatBytes,
  mergeVisionImages,
} from "../utils/codingFiles";
import { EvidenceAccordion } from "../components/EvidenceAccordion";
import { MarkdownContent } from "../components/MarkdownContent";
import {
  IconAlert,
  IconArrowRight,
  IconClose,
  IconUpload,
  IconVision,
} from "../components/Icons";
import { ModelTracePanel } from "../components/ModelTracePanel";
import { formatVisionAnswer } from "./visionAnswer";

const VISION_MODES: { id: VisionTaskKind; label: string; hint: string }[] = [
  { id: "description", label: "Describe Image", hint: "General visual content summary" },
  { id: "visual_question", label: "Visual Q&A", hint: "Answer a targeted question" },
  {
    id: "diagram_interpretation",
    label: "Interpret Diagram",
    hint: "Components, flow & connections",
  },
  { id: "chart_interpretation", label: "Interpret Chart", hint: "Axes, trends & values" },
];

type DistinctFinding = {
  id: string;
  label?: string;
  text: string;
  meta?: string;
};

function normalizeText(value: string): string {
  return value
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function isNearDuplicate(candidate: string, existing: string[]): boolean {
  const norm = normalizeText(candidate);
  if (!norm) return true;
  for (const prev of existing) {
    if (norm === prev) return true;
    if (norm.length > 24 && prev.length > 24 && (prev.includes(norm) || norm.includes(prev))) {
      return true;
    }
  }
  return false;
}

function buildImageFindings(
  item: VisionResult,
  displayIndex: number,
  batch: VisionBatchResult,
): DistinctFinding[] {
  const findings: DistinctFinding[] = [];
  const seenNormalized: string[] = [];

  // 1. Validated supporting findings attributed to this image
  const supporting = (batch.supporting_findings ?? []).filter(
    (f) =>
      f.image_indices.includes(displayIndex) ||
      (item.source_ref && f.source_refs.includes(item.source_ref)),
  );
  for (const f of supporting) {
    const text = f.statement.trim();
    if (!isNearDuplicate(text, seenNormalized)) {
      seenNormalized.push(normalizeText(text));
      findings.push({
        id: f.finding_id,
        label: f.evidence_status.replaceAll("_", " "),
        text,
        meta: f.value ? `Value: ${f.value}` : undefined,
      });
    }
  }

  // 2. Per-image structured observations (deduplicated against supporting findings)
  for (let i = 0; i < item.observations.length; i += 1) {
    const obs = item.observations[i];
    const text = obs.description.trim();
    if (!isNearDuplicate(text, seenNormalized)) {
      seenNormalized.push(normalizeText(text));
      findings.push({
        id: `obs-${displayIndex}-${i}`,
        label: obs.kind,
        text,
        meta: obs.region ?? undefined,
      });
    }
  }

  return findings;
}

export function VisionWorkspace(props: {
  files: File[];
  taskKind: VisionTaskKind;
  question: string;
  result: VisionBatchResult | null;
  busy: boolean;
  detailedCaptureMode?: DetailedCaptureMode;
  setFiles: (files: File[]) => void;
  setTaskKind: (kind: VisionTaskKind) => void;
  setQuestion: (question: string) => void;
  submit: (event: FormEvent<HTMLFormElement>, captureDetails?: boolean) => Promise<void>;
}) {
  const [uploadError, setUploadError] = useState("");
  const [captureDetails, setCaptureDetails] = useState(false);

  // Preserve exact canonical upload order without sorting
  const previews = useMemo(
    () =>
      props.files.map((file, idx) => ({
        key: `${idx}-${file.name}-${file.size}-${file.lastModified}`,
        file,
        url: URL.createObjectURL(file),
      })),
    [props.files],
  );

  useEffect(() => {
    return () => {
      previews.forEach((item) => URL.revokeObjectURL(item.url));
    };
  }, [previews]);

  function handleAddFiles(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) return;
    const { files: merged, error } = mergeVisionImages(props.files, Array.from(fileList));
    setUploadError(error);
    if (!error) {
      props.setFiles(merged);
    }
  }

  function handleReplaceFile(index: number, replacement?: File) {
    if (!replacement) return;
    const candidate = props.files.map((item, idx) => (idx === index ? replacement : item));
    const totalBytes = candidate.reduce((sum, f) => sum + f.size, 0);
    if (replacement.size > MAX_VISION_TOTAL_BYTES || totalBytes > MAX_VISION_TOTAL_BYTES) {
      setUploadError(`Combined images (${formatBytes(totalBytes)}) exceed the 25 MiB upload limit.`);
      return;
    }
    setUploadError("");
    props.setFiles(candidate);
  }

  function handleRemoveFile(index: number) {
    setUploadError("");
    props.setFiles(props.files.filter((_, idx) => idx !== index));
  }

  // Order results strictly by canonical 1-based upload index
  const orderedResults = useMemo(() => {
    if (!props.result?.results.length) return [];
    return [...props.result.results].sort(
      (a, b) => (a.image_index ?? Number.MAX_SAFE_INTEGER) - (b.image_index ?? Number.MAX_SAFE_INTEGER),
    );
  }, [props.result]);

  const primaryAnswer = useMemo(() => {
    if (!props.result || orderedResults.length === 0) return "";
    let answer: string;
    if (props.result.final_answer && props.result.final_answer.trim()) {
      answer = props.result.final_answer.trim();
    } else if (orderedResults.length === 1) {
      const only = orderedResults[0];
      answer = only.answer?.trim() || only.description.trim();
    } else {
      answer = orderedResults
        .map((item, idx) => {
          const label = `Image ${item.image_index ?? idx + 1}`;
          const body = item.answer?.trim() || item.description.trim();
          return body ? `**${label}**\n\n${body}` : "";
        })
        .filter(Boolean)
        .join("\n\n");
    }
    return formatVisionAnswer(
      answer,
      orderedResults.length > 1 ? props.result.supporting_findings ?? [] : [],
    );
  }, [props.result, orderedResults]);

  const totalBytes = props.files.reduce((sum, f) => sum + f.size, 0);
  const asksQuestion = props.taskKind === "visual_question";
  const supportsQuestion = props.taskKind !== "description";
  const imageCount = props.files.length;
  const analysedCount = orderedResults.length;

  return (
    <div className="vision-studio">
      {/* Left: Image Canvas & Input */}
      <section className="vision-canvas-pane">
        <div className="pane-header">
          <div>
            <span className="eyebrow-label">Visual Input</span>
            <h2>
              Images ({imageCount} / {MAX_VISION_IMAGES})
            </h2>
          </div>
          {imageCount > 0 && (
            <div className="vision-header-actions">
              <span className="mono muted-text">{formatBytes(totalBytes)} / 25 MiB</span>
              {imageCount < MAX_VISION_IMAGES && (
                <label
                  className={`btn btn-secondary btn-sm upload-inline-btn ${props.busy ? "disabled" : ""}`}
                >
                  <IconUpload size={13} />
                  <span>Add images</span>
                  <input
                    type="file"
                    multiple
                    accept="image/png,.png,image/jpeg,.jpg,.jpeg,image/tiff,.tif,.tiff"
                    disabled={props.busy}
                    onChange={(event) => {
                      handleAddFiles(event.target.files);
                      event.currentTarget.value = "";
                    }}
                  />
                </label>
              )}
            </div>
          )}
        </div>

        {uploadError && (
          <div className="notice-banner notice-danger" role="alert" style={{ marginBottom: 12 }}>
            <IconAlert size={15} />
            <span>{uploadError}</span>
          </div>
        )}

        <div className="vision-stage">
          {previews.length > 0 ? (
            <div className={`vision-multi-grid ${previews.length === 1 ? "single" : ""}`}>
              {previews.map((item, idx) => (
                <div className="vision-preview-frame" key={item.key}>
                  <div className="vision-thumb-badge mono">Image {idx + 1}</div>
                  <img src={item.url} alt={`Image ${idx + 1}: ${item.file.name}`} />
                  <div className="vision-file-bar">
                    <div className="vision-file-meta">
                      <strong title={item.file.name}>{item.file.name}</strong>
                      <span className="mono muted-text">{formatBytes(item.file.size)}</span>
                    </div>
                    <div className="vision-slot-actions">
                      <label
                        className={`btn btn-secondary btn-sm upload-inline-btn ${props.busy ? "disabled" : ""}`}
                      >
                        <IconUpload size={12} />
                        <span>Replace</span>
                        <input
                          type="file"
                          accept="image/png,.png,image/jpeg,.jpg,.jpeg,image/tiff,.tif,.tiff"
                          disabled={props.busy}
                          onChange={(event) => {
                            handleReplaceFile(idx, event.target.files?.[0]);
                            event.currentTarget.value = "";
                          }}
                        />
                      </label>
                      <button
                        type="button"
                        className="icon-btn"
                        disabled={props.busy}
                        onClick={() => handleRemoveFile(idx)}
                        aria-label={`Remove ${item.file.name}`}
                        title={`Remove ${item.file.name}`}
                      >
                        <IconClose size={14} />
                      </button>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <label className="vision-dropzone">
              <input
                type="file"
                multiple
                accept="image/png,.png,image/jpeg,.jpg,.jpeg,image/tiff,.tif,.tiff"
                disabled={props.busy}
                onChange={(event) => {
                  handleAddFiles(event.target.files);
                  event.currentTarget.value = "";
                }}
              />
              <span className="vision-dropzone-icon">
                <IconVision size={24} />
              </span>
              <strong>Select up to {MAX_VISION_IMAGES} PNG, JPEG, or TIFF images</strong>
              <span>
                Up to 25 MiB combined · decoded and normalized locally in an isolated worker
              </span>
            </label>
          )}
        </div>

        <form className="vision-controls-form" onSubmit={(event) => {
          const capture = captureDetails;
          setCaptureDetails(false);
          void props.submit(event, capture);
        }}>
          <div className="field">
            <span className="field-label">Visual task mode</span>
            <div className="vision-mode-grid" role="radiogroup" aria-label="Visual task mode">
              {VISION_MODES.map((mode) => {
                const active = props.taskKind === mode.id;
                return (
                  <button
                    key={mode.id}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    disabled={props.busy}
                    className={`mode-tile ${active ? "active" : ""}`}
                    onClick={() => props.setTaskKind(mode.id)}
                  >
                    <strong>{mode.label}</strong>
                    <span>{mode.hint}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {supportsQuestion && (
            <label className="field">
              <span className="field-label">
                {asksQuestion ? "Visual question (required)" : "Focus question (optional)"}
              </span>
              <textarea
                className="textarea"
                value={props.question}
                disabled={props.busy}
                maxLength={1000}
                onChange={(event) => props.setQuestion(event.target.value)}
                placeholder={
                  props.taskKind === "chart_interpretation"
                    ? "Which series or period shows the highest peak?"
                    : "What components are connected by the return path?"
                }
              />
            </label>
          )}

          <div className="vision-submit-footer">
            <p className="field-hint">
              Runs locally through your configured Vision Model (separate from OCR). If no eligible
              Vision Model is installed or permitted within your resource budget, SovereignAI reports
              that clearly rather than falling back to external services.
            </p>
            <label className="diagnostics-enable-option">
              <input
                type="checkbox"
                checked={captureDetails || props.detailedCaptureMode === "always" || props.detailedCaptureMode === "next"}
                disabled={props.busy || props.detailedCaptureMode === "always" || props.detailedCaptureMode === "next"}
                onChange={(event) => setCaptureDetails(event.target.checked)}
              />
              <span>
                {props.detailedCaptureMode === "always"
                  ? "Detailed execution capture enabled globally (Settings)"
                  : props.detailedCaptureMode === "next"
                    ? "Detailed execution capture armed for next run (Settings)"
                    : "Capture detailed execution for next run"}
              </span>
            </label>
            <button
              type="submit"
              className="btn btn-primary"
              disabled={imageCount === 0 || props.busy || (asksQuestion && !props.question.trim())}
            >
              {props.busy ? (
                <>
                  <span className="spinner" />
                  <span>
                    Analyzing {imageCount === 1 ? "image" : `${imageCount} images`}…
                  </span>
                </>
              ) : (
                <>
                  <IconVision size={15} />
                  <span>Analyze {imageCount <= 1 ? "Image" : `${imageCount} Images`}</span>
                  <IconArrowRight size={14} />
                </>
              )}
            </button>
          </div>
        </form>
      </section>

      {/* Right: Clean Final Answer + Collapsible Evidence & References */}
      <section className="vision-output-pane" aria-live="polite">
        <div className="pane-header">
          <div>
            <span className="eyebrow-label">Visual Analysis Output</span>
            <h2>Analysis</h2>
          </div>
          {analysedCount > 0 && (
            <span className="badge badge-info">
              {analysedCount} {analysedCount === 1 ? "image" : "images"} analysed
            </span>
          )}
        </div>

        {!props.result || analysedCount === 0 ? (
          <div className="empty-panel centered">
            <IconVision size={26} />
            <h3>No visual analysis yet</h3>
            <p>
              Upload up to {MAX_VISION_IMAGES} images and choose a task mode to view the analysis,
              supporting evidence, and model trace here.
            </p>
          </div>
        ) : (
          <div className="vision-result-body">
            {/* Prominent Final Answer */}
            <section className="vision-final-answer" aria-label="Final Answer">
              <span className="meta-label">Final Answer</span>
              <MarkdownContent content={primaryAnswer} />
            </section>

            {/* Concise Conflict / Unresolved notices if present */}
            {(props.result.conflicts ?? []).length > 0 && (
              <div className="vision-uncertainty-box">
                <div className="vision-uncertainty-head">
                  <IconAlert size={15} />
                  <strong>Conflicting details observed</strong>
                </div>
                <ul className="ambiguity-list">
                  {props.result.conflicts?.map((conflict, idx) => (
                    <li key={`conflict-${idx}`}>{conflict.description}</li>
                  ))}
                </ul>
              </div>
            )}

            {(props.result.unresolved_information ?? []).length > 0 && (
              <div className="vision-uncertainty-box">
                <div className="vision-uncertainty-head">
                  <IconAlert size={15} />
                  <strong>Unresolved details</strong>
                </div>
                <ul className="ambiguity-list">
                  {props.result.unresolved_information?.map((item, idx) => (
                    <li key={`unresolved-${idx}`}>
                      {item.description}
                      {item.image_indices.length > 0 && (
                        <span className="mono muted-text">
                          {" "}
                          (Image {item.image_indices.join(", ")})
                        </span>
                      )}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {/* Single Collapsible Evidence & References Section (collapsed by default) */}
            <EvidenceAccordion
              countLabel={`${analysedCount} ${analysedCount === 1 ? "image" : "images"}`}
            >
              <div className="evidence-image-groups">
                {orderedResults.map((item, idx) => {
                  const displayIndex = item.image_index ?? idx + 1;
                  const matchedFile = props.files[displayIndex - 1];
                  const findings = buildImageFindings(item, displayIndex, props.result!);
                  const showDescription =
                    findings.length === 0 &&
                    item.description.trim().length > 0 &&
                    !isNearDuplicate(item.description, [normalizeText(primaryAnswer)]);

                  return (
                    <section
                      className="evidence-image-section"
                      key={item.task_id || `${displayIndex}-${item.source_ref}`}
                    >
                      <div className="evidence-image-head">
                        <strong>
                          Image {displayIndex}
                          {matchedFile ? ` — ${matchedFile.name}` : ""}
                        </strong>
                        <span className="mono muted-text">{item.source_ref}</span>
                      </div>

                      {findings.length > 0 && (
                        <ul className="evidence-findings-list">
                          {findings.map((finding) => (
                            <li key={finding.id}>
                              {finding.label && (
                                <span className="badge badge-neutral">{finding.label}</span>
                              )}
                              <MarkdownContent content={finding.text} />
                              {finding.meta && (
                                <span className="mono muted-text">({finding.meta})</span>
                              )}
                            </li>
                          ))}
                        </ul>
                      )}

                      {showDescription && (
                        <MarkdownContent content={item.description} />
                      )}

                      {item.ambiguities.length > 0 && (
                        <div className="evidence-ambiguities">
                          <span className="meta-label">Unclear or unreadable</span>
                          <ul className="ambiguity-list">
                            {item.ambiguities.map((amb, ambIdx) => (
                              <li key={`${ambIdx}-${amb}`}>{amb}</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      <details className="evidence-debug-details">
                        <summary>Technical details</summary>
                        <div className="mono muted-text evidence-debug-grid">
                          <span>Model: {item.model_id}</span>
                          <span>
                            Dimensions: {item.width} × {item.height} px
                          </span>
                          <span>Task: {item.task_kind.replaceAll("_", " ")}</span>
                          <span>Ref: {item.source_ref}</span>
                        </div>
                      </details>
                    </section>
                  );
                })}
              </div>
            </EvidenceAccordion>

            <p className="field-hint">
              Vision Model observations are unverified model output. Confirm critical measurements,
              labels, and relationships directly against the source images.
            </p>

            <details className="trace-accordion">
              <summary className="details-summary">
                Model Orchestration Trace ({props.result.model_trace.length})
              </summary>
              <ModelTracePanel events={props.result.model_trace} />
            </details>
          </div>
        )}
      </section>
    </div>
  );
}
