import { useEffect, useState } from "react";
import { api, ApiRequestError } from "../api/client";
import type {
  CodingOperation,
  CodingResult,
  DetailedCaptureMode,
  ModelTrace,
  PlatformModels,
  SessionExecutionRecord,
} from "../types/api";
import {
  MAX_CODING_FILES,
  codingFileTypeLabel,
  decodedBase64Size,
  downloadCodingOutputFile,
  encodeCodingFiles,
  formatBytes,
  mergeCodingFiles,
} from "../utils/codingFiles";
import {
  IconAlert,
  IconCheck,
  IconClose,
  IconCode,
  IconCopy,
  IconDownload,
  IconPlay,
  IconTerminal,
  IconUpload,
} from "../components/Icons";
import { ModelTracePanel } from "../components/ModelTracePanel";
import { StageStatusBadge } from "../components/StatusBadge";
import type { ConfirmRequest } from "../components/ConfirmDialog";

const CODE_FORMATS = [
  { label: "Python", extension: "py", mime: "text/x-python;charset=utf-8" },
  { label: "C++", extension: "cpp", mime: "text/x-c++src;charset=utf-8" },
  { label: "C", extension: "c", mime: "text/x-csrc;charset=utf-8" },
  { label: "Java", extension: "java", mime: "text/x-java-source;charset=utf-8" },
  { label: "JavaScript", extension: "js", mime: "text/javascript;charset=utf-8" },
  { label: "TypeScript", extension: "ts", mime: "text/typescript;charset=utf-8" },
  { label: "Rust", extension: "rs", mime: "text/plain;charset=utf-8" },
  { label: "Go", extension: "go", mime: "text/plain;charset=utf-8" },
  { label: "HTML", extension: "html", mime: "text/html;charset=utf-8" },
  { label: "CSS", extension: "css", mime: "text/css;charset=utf-8" },
  { label: "JSON", extension: "json", mime: "application/json;charset=utf-8" },
  { label: "Shell", extension: "sh", mime: "text/x-shellscript;charset=utf-8" },
] as const;

export function CodingWorkspace({
  incomingCode,
  incomingTask,
  onClearIncoming,
  inputFiles,
  setInputFiles,
  platformModels,
  detailedCaptureMode = "off",
  onCaptureConsumed,
  onRecordSession,
  onRequestConfirm,
}: {
  incomingCode: string;
  incomingTask: string;
  onClearIncoming: () => void;
  inputFiles: File[];
  setInputFiles: (files: File[]) => void;
  platformModels: PlatformModels | null;
  detailedCaptureMode?: DetailedCaptureMode;
  onCaptureConsumed?: () => void;
  onRecordSession: (record: Omit<SessionExecutionRecord, "id" | "timestamp">) => void;
  onRequestConfirm: (request: ConfirmRequest) => void;
}) {
  const [code, setCode] = useState("");
  const [task, setTask] = useState("");
  const [busyOp, setBusyOp] = useState<CodingOperation | "">("");
  const [error, setError] = useState("");
  const [fileError, setFileError] = useState("");
  const [errorTrace, setErrorTrace] = useState<ModelTrace[]>([]);
  const [result, setResult] = useState<CodingResult | null>(null);
  const [copied, setCopied] = useState(false);
  const [captureDetails, setCaptureDetails] = useState(false);
  const [sourceFormat, setSourceFormat] =
    useState<(typeof CODE_FORMATS)[number]["extension"]>("py");

  const [bufferState, setBufferState] = useState<{
    generated: boolean;
    syntaxValidated: "none" | "valid" | "invalid";
    executed: "none" | "completed" | "failed";
  }>({
    generated: false,
    syntaxValidated: "none",
    executed: "none",
  });

  useEffect(() => {
    if (incomingCode) {
      setCode(incomingCode);
      if (incomingTask) setTask(incomingTask);
      setBufferState({ generated: true, syntaxValidated: "none", executed: "none" });
      setResult(null);
      setError("");
      onClearIncoming();
    }
  }, [incomingCode, incomingTask, onClearIncoming]);

  function handleCodeChange(next: string) {
    setCode(next);
    setBufferState((prev) => ({
      generated: prev.generated,
      syntaxValidated: "none",
      executed: "none",
    }));
  }

  function handleAddInputFiles(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) return;
    const { files: merged, error: validationError } = mergeCodingFiles(
      inputFiles,
      Array.from(fileList),
    );
    setFileError(validationError);
    if (!validationError) {
      setInputFiles(merged);
    }
  }

  function handleRemoveInputFile(filename: string) {
    setFileError("");
    setInputFiles(inputFiles.filter((file) => file.name !== filename));
  }

  function submit(operation: CodingOperation) {
    if ((operation === "execute" || operation === "analyze") && !code.trim()) {
      return;
    }
    if ((operation === "explain" || operation === "review") && !code.trim()) {
      return;
    }

    const capture = captureDetails;
    setCaptureDetails(false);

    if (operation === "execute") {
      onRequestConfirm({
        title: "Approve Python execution?",
        description:
          "The current code will run in the isolated, network-disabled Python sandbox. The backend will issue a one-use approval bound to this exact code and input set.",
        detail: `${code.length.toLocaleString()} code characters · ${inputFiles.length} input file(s)`,
        confirmLabel: "Approve & Execute",
        tone: "danger",
        onConfirm: () => performTask(operation, true, capture),
      });
      return;
    }
    void performTask(operation, false, capture);
  }

  async function performTask(
    operation: CodingOperation,
    approveExecution = false,
    capture = false,
  ) {
    setBusyOp(operation);
    setError("");
    setErrorTrace([]);
    setResult(null);
    try {
      const encodedFiles =
        operation !== "analyze" && inputFiles.length > 0
          ? await encodeCodingFiles(inputFiles)
          : undefined;
      let approvalId: string | undefined;
      if (approveExecution) {
        const approval = await api.requestCodingExecutionApproval(
          code,
          task,
          encodedFiles,
          capture,
        );
        await api.approve(approval.approval_id);
        approvalId = approval.approval_id;
      }
      const response = await api.runCodingTask(
        operation,
        code,
        task,
        encodedFiles,
        approvalId,
        capture,
      );
      setResult(response);

      if (operation === "analyze") {
        setBufferState((prev) => ({
          ...prev,
          syntaxValidated: response.status === "completed" ? "valid" : "invalid",
        }));
      } else if (operation === "execute") {
        setBufferState((prev) => ({
          ...prev,
          executed:
            response.status === "completed" && response.exit_code === 0 ? "completed" : "failed",
        }));
      }

      onRecordSession({
        workspace: "coding",
        category: "coding",
        title: `Coding · ${operation}`,
        status: response.status,
        summary:
          operation === "execute"
            ? `Explicit execution finished (exit ${response.exit_code ?? "n/a"})${
                response.output_files?.length
                  ? ` · ${response.output_files.length} output file(s)`
                  : ""
              }`
            : operation === "analyze"
              ? `Static syntax check: ${response.status}`
              : response.model_id
                ? `Local model ${response.model_id} · ${response.status}`
                : response.status,
        request_id: response.execution_id ?? response.model_trace[0]?.request_id ?? null,
        model_trace: response.model_trace,
      });
    } catch (cause) {
      const msg = cause instanceof Error ? cause.message : "The coding task could not be completed.";
      setError(msg);
      if (cause instanceof ApiRequestError) {
        setErrorTrace(cause.detail.inference_trace ?? []);
      }
      onRecordSession({
        workspace: "coding",
        category: "coding",
        title: `Coding · ${operation}`,
        status: "failed",
        summary: msg,
        model_trace: cause instanceof ApiRequestError ? (cause.detail.inference_trace ?? []) : [],
      });
    } finally {
      setBusyOp("");
      onCaptureConsumed?.();
    }
  }

  function loadGeneratedIntoEditor(generated: string, validation?: "valid" | "invalid" | null) {
    setCode(generated);
    setBufferState({
      generated: true,
      syntaxValidated:
        validation === "valid" ? "valid" : validation === "invalid" ? "invalid" : "none",
      executed: "none",
    });
  }

  function copyEditorCode() {
    if (navigator.clipboard && code) {
      void navigator.clipboard.writeText(code).then(() => {
        setCopied(true);
        window.setTimeout(() => setCopied(false), 1800);
      });
    }
  }

  function downloadEditorCode() {
    if (!code.trim()) return;
    const format = CODE_FORMATS.find((item) => item.extension === sourceFormat) ?? CODE_FORMATS[0];
    const url = URL.createObjectURL(new Blob([code], { type: format.mime }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `workspace.${format.extension}`;
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  const hasCode = code.trim().length > 0;
  const lineCount = Math.max(12, code.split("\n").length);
  const busy = Boolean(busyOp);
  const codingDefault = platformModels?.defaults.coding ?? null;
  const totalInputBytes = inputFiles.reduce((sum, file) => sum + file.size, 0);
  const outputFiles = result?.output_files ?? [];

  return (
    <div className="coding-ide">
      {/* Top Operational Lifecycle Bar */}
      <div className="coding-status-strip">
        <div className="coding-state-badges">
          <span className={`badge ${bufferState.generated ? "badge-info" : "badge-neutral"}`}>
            {bufferState.generated ? "Generated" : "Manual"}
          </span>
          <span
            className={`badge ${
              bufferState.syntaxValidated === "valid"
                ? "badge-success"
                : bufferState.syntaxValidated === "invalid"
                  ? "badge-danger"
                  : "badge-neutral"
            }`}
          >
            Syntax:{" "}
            {bufferState.syntaxValidated === "none" ? "Not checked" : bufferState.syntaxValidated}
          </span>
          <span
            className={`badge ${
              bufferState.executed === "completed"
                ? "badge-success"
                : bufferState.executed === "failed"
                  ? "badge-danger"
                  : "badge-neutral"
            }`}
          >
            Execution:{" "}
            {bufferState.executed === "none" ? "Not executed" : bufferState.executed}
          </span>
        </div>
        <div className="coding-default-tag mono">
          Coding model: <strong>{codingDefault ?? "Not configured"}</strong>
        </div>
      </div>

      {/* Main Split IDE Layout */}
      <div className="coding-split">
        {/* Left: Task Prompt, Input Files & Code Editor */}
        <section className="coding-editor-pane">
          <div className="editor-toolbar">
            <div className="editor-file-tab mono">
              <IconCode size={14} />
              <span>workspace.{sourceFormat}</span>
              <span className="muted-text">({code.length.toLocaleString()} / 32,000 chars)</span>
            </div>
            <div className="editor-toolbar-actions">
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                disabled={!hasCode}
                onClick={copyEditorCode}
              >
                <IconCopy size={13} />
                <span>{copied ? "Copied" : "Copy"}</span>
              </button>
              <label className="meta-label code-format-select">
                <span className="sr-only">Download source format</span>
                <select
                  className="select select-sm"
                  aria-label="Download source format"
                  value={sourceFormat}
                  onChange={(event) =>
                    setSourceFormat(event.target.value as typeof sourceFormat)
                  }
                >
                  {CODE_FORMATS.map((format) => (
                    <option key={format.extension} value={format.extension}>
                      {format.label}
                    </option>
                  ))}
                </select>
              </label>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={!hasCode}
                onClick={downloadEditorCode}
              >
                <IconDownload size={13} />
                <span>Download</span>
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={busy || !hasCode}
                title={!hasCode ? "Enter or generate Python code before checking syntax" : undefined}
                onClick={() => void submit("analyze")}
              >
                {busyOp === "analyze" ? <span className="spinner" /> : <IconCheck size={13} />}
                <span>Analyze Syntax</span>
              </button>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                disabled={busy || !hasCode}
                title={!hasCode ? "Enter or load Python code to enable execution" : undefined}
                onClick={() => void submit("execute")}
              >
                {busyOp === "execute" ? <span className="spinner" /> : <IconPlay size={13} />}
                <span>Execute Python</span>
              </button>
            </div>
          </div>

          <div className="coding-prompt-bar">
            <label className="field">
              <span className="field-label">
                Task instruction (for Generate, Explain, or Review)
              </span>
              <textarea
                className="textarea coding-task-input"
                value={task}
                maxLength={2000}
                disabled={busy}
                onChange={(event) => setTask(event.target.value)}
                placeholder="Describe the Python script to generate, or add context for explanation and review…"
              />
            </label>
            <div className="model-ops-bar">
              <span className="meta-label">Local Coding Model Actions (never auto-executed)</span>
              <label className="diagnostics-enable-option">
                <input
                  type="checkbox"
                  checked={captureDetails || detailedCaptureMode === "always" || detailedCaptureMode === "next"}
                  disabled={busy || detailedCaptureMode === "always" || detailedCaptureMode === "next"}
                  onChange={(event) => setCaptureDetails(event.target.checked)}
                />
                <span>
                  {detailedCaptureMode === "always"
                    ? "Detailed execution capture enabled globally (Settings)"
                    : detailedCaptureMode === "next"
                      ? "Detailed execution capture armed for next run (Settings)"
                      : "Capture detailed execution for next run (Generate, Review, Analyze or Execute)"}
                </span>
              </label>
              <div className="model-ops-buttons">
                {(["generate", "explain", "review"] as const).map((op) => (
                  <button
                    key={op}
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={busy || (op === "generate" ? !task.trim() && !hasCode : !hasCode)}
                    onClick={() => void submit(op)}
                  >
                    {busyOp === op && <span className="spinner" />}
                    <span>{op[0].toUpperCase() + op.slice(1)}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* CSV / JSON Input Files Strip */}
          <div className="coding-files-bar">
            <div className="coding-files-head">
              <div className="coding-files-title">
                <span className="field-label">Input Data Files (CSV / JSON)</span>
                <span className="mono muted-text">
                  {inputFiles.length} / {MAX_CODING_FILES} · {formatBytes(totalInputBytes)} / 8 MiB
                </span>
              </div>
              <label
                className={`btn btn-secondary btn-sm upload-inline-btn ${
                  busy || inputFiles.length >= MAX_CODING_FILES ? "disabled" : ""
                }`}
              >
                <IconUpload size={13} />
                <span>Add CSV / JSON</span>
                <input
                  type="file"
                  multiple
                  accept=".csv,.json,text/csv,application/json"
                  disabled={busy || inputFiles.length >= MAX_CODING_FILES}
                  onChange={(event) => {
                    handleAddInputFiles(event.target.files);
                    event.currentTarget.value = "";
                  }}
                />
              </label>
            </div>

            {fileError && (
              <div className="notice-banner notice-danger" role="alert">
                <IconAlert size={14} />
                <span>{fileError}</span>
              </div>
            )}

            {inputFiles.length > 0 ? (
              <ul className="coding-file-list" aria-label="Attached coding input files">
                {inputFiles.map((file) => (
                  <li className="coding-file-pill" key={file.name} title={file.name}>
                    <span className="badge badge-neutral mono">
                      {codingFileTypeLabel(file.name)}
                    </span>
                    <span className="coding-file-name">{file.name}</span>
                    <span className="mono muted-text">{formatBytes(file.size)}</span>
                    <button
                      type="button"
                      className="icon-btn"
                      disabled={busy}
                      onClick={() => handleRemoveInputFile(file.name)}
                      aria-label={`Remove ${file.name}`}
                    >
                      <IconClose size={12} />
                    </button>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="coding-files-hint">
                Optional: attach up to 8 CSV or JSON files (8 MiB combined). Model actions receive
                file previews; explicit execution places them in the sandbox working directory.
              </p>
            )}
          </div>

          <div className="code-editor-frame">
            <div className="code-gutter mono" aria-hidden="true">
              {Array.from({ length: lineCount }, (_, idx) => (
                <span key={idx + 1}>{idx + 1}</span>
              ))}
            </div>
            <textarea
              className="code-editor-textarea mono"
              aria-label="Python code editor"
              value={code}
              maxLength={32000}
              spellCheck={false}
              disabled={busy}
              onChange={(event) => handleCodeChange(event.target.value)}
              placeholder={
                "# Write or paste Python here, or describe a task above and click Generate.\n# Syntax validation and execution are separate, explicit actions."
              }
            />
          </div>

          <div className="editor-footnote">
            <span>
              {!hasCode ? (
                <>
                  <strong>Editor empty:</strong> Enter Python code or generate a script above to
                  enable <em>Analyze Syntax</em> and <em>Execute Python</em>.
                </>
              ) : (
                <>
                  <strong>Execution boundary:</strong> Syntax validation checks Python parsing only
                  and does not prove runtime correctness. Code runs inside an isolated no-network
                  sandbox only when you explicitly click Execute Python.
                </>
              )}
            </span>
          </div>
        </section>

        {/* Right: Execution Output & Analysis Console */}
        <section className="coding-console-pane" aria-live="polite">
          <div className="console-header">
            <div className="console-title">
              <IconTerminal size={15} />
              <strong>Execution &amp; Analysis Output</strong>
            </div>
            {result && (
              <div className="console-badges">
                <span className="badge badge-neutral mono">{result.operation}</span>
                <StageStatusBadge status={result.status} />
                {result.exit_code !== null && (
                  <span
                    className={`badge mono ${
                      result.exit_code === 0 ? "badge-success" : "badge-danger"
                    }`}
                  >
                    exit {result.exit_code}
                  </span>
                )}
              </div>
            )}
          </div>

          <div className="console-body">
            {error && (
              <div className="notice-banner notice-danger" role="alert">
                <IconAlert size={15} />
                <div>
                  <strong>Request failed:</strong> {error}
                  {errorTrace.length > 0 && (
                    <details className="trace-accordion">
                      <summary className="details-summary">Model execution trace</summary>
                      <ModelTracePanel events={errorTrace} />
                    </details>
                  )}
                </div>
              </div>
            )}

            {!result && !error && (
              <div className="empty-panel centered">
                <IconTerminal size={26} />
                <h3>Sandbox console ready</h3>
                <p>
                  Enter Python in the editor or use <strong>Generate</strong> to draft a script.
                  Run <strong>Analyze Syntax</strong> for static AST checks, or{" "}
                  <strong>Execute Python</strong> to run code explicitly and inspect stdout, stderr,
                  exit code, and any generated output files here.
                </p>
              </div>
            )}

            {result && (
              <div className="console-result-stack">
                {result.model_id && (
                  <div className="console-meta-row mono">
                    <span>Local model:</span>
                    <code>{result.model_id}</code>
                  </div>
                )}

                {result.operation === "generate" && (
                  <div className="notice-banner notice-info">
                    <IconCode size={15} />
                    <div>
                      <strong>Generated (not executed)</strong> · Syntax check:{" "}
                      <strong>{result.validation_status ?? "not reported"}</strong>. Review the
                      code and load it into the editor before executing.
                    </div>
                  </div>
                )}

                {result.operation === "analyze" && (
                  <div
                    className={`notice-banner ${
                      result.status === "completed" ? "notice-success" : "notice-danger"
                    }`}
                  >
                    <IconCheck size={15} />
                    <div>
                      <strong>
                        {result.status === "completed"
                          ? "Syntax valid (AST parsed)"
                          : "Syntax check failed"}
                      </strong>{" "}
                      — Static syntax validation does not execute code or guarantee runtime
                      correctness.
                    </div>
                  </div>
                )}

                {result.message && (
                  <div className="notice-banner notice-danger">
                    <IconAlert size={15} />
                    <span>{result.message.replaceAll("_", " ")}</span>
                  </div>
                )}

                {result.diagnostics.length > 0 && (
                  <div className="console-block">
                    <span className="meta-label">Diagnostics</span>
                    <ul className="diagnostics-list mono">
                      {result.diagnostics.map((line, idx) => (
                        <li key={idx}>{line}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {result.explanation && (
                  <div className="console-block">
                    <span className="meta-label">
                      {result.operation === "review" ? "Code review" : "Explanation"}
                    </span>
                    <div className="explanation-box">{result.explanation}</div>
                  </div>
                )}

                {result.generated_code && (
                  <div className="console-block">
                    <div className="console-block-head">
                      <span className="meta-label">Generated Python</span>
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        onClick={() =>
                          loadGeneratedIntoEditor(
                            result.generated_code ?? "",
                            result.validation_status,
                          )
                        }
                      >
                        Load into Editor
                      </button>
                    </div>
                    <pre className="code-block">{result.generated_code}</pre>
                  </div>
                )}

                {result.original_generated_output && (
                  <details className="trace-accordion">
                    <summary className="details-summary">Inspect raw model output</summary>
                    <pre className="code-block">{result.original_generated_output}</pre>
                  </details>
                )}

                {(result.stdout || result.stderr) && (
                  <div className="console-streams">
                    {result.stdout && (
                      <div className="console-block">
                        <span className="meta-label">Standard Output (stdout)</span>
                        <pre className="code-block terminal-stdout">{result.stdout}</pre>
                      </div>
                    )}
                    {result.stderr && (
                      <div className="console-block">
                        <span className="meta-label">Standard Error (stderr)</span>
                        <pre className="code-block terminal-stderr">{result.stderr}</pre>
                      </div>
                    )}
                  </div>
                )}

                {outputFiles.length > 0 && (
                  <div className="console-block">
                    <div className="console-block-head">
                      <span className="meta-label">
                        Generated Output Files ({outputFiles.length})
                      </span>
                    </div>
                    <ul className="coding-output-list">
                      {outputFiles.map((outFile) => (
                        <li className="coding-output-row" key={outFile.filename}>
                          <div className="coding-output-meta">
                            <span className="badge badge-info mono">
                              {codingFileTypeLabel(outFile.filename)}
                            </span>
                            <code className="mono">{outFile.filename}</code>
                            <span className="mono muted-text">
                              {formatBytes(decodedBase64Size(outFile.content_base64))}
                            </span>
                          </div>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => downloadCodingOutputFile(outFile)}
                          >
                            <IconDownload size={13} />
                            <span>Download</span>
                          </button>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {result.operation === "execute" &&
                  !result.stdout &&
                  !result.stderr &&
                  outputFiles.length === 0 && (
                    <p className="empty-inline mono">
                      Process exited with code {result.exit_code ?? "n/a"} and no stdout, stderr, or
                      output files.
                    </p>
                  )}

                {result.code_sha256 && (
                  <div className="console-hash mono">
                    <span>SHA-256</span>
                    <code>{result.code_sha256}</code>
                  </div>
                )}

                <details className="trace-accordion">
                  <summary className="details-summary">
                    Model Orchestration Trace ({result.model_trace.length})
                  </summary>
                  <ModelTracePanel events={result.model_trace} />
                </details>
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
