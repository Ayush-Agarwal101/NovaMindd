import { useState, type FormEvent } from "react";
import { api } from "../api/client";
import type {
  PlatformModels,
  ProposedPlan,
  RuntimeSnapshot,
  SessionExecutionRecord,
  WorkflowRunResult,
  WorkspaceId,
} from "../types/api";
import {
  IconAlert,
  IconArrowRight,
  IconCheck,
  IconDocument,
  IconLock,
  IconPlay,
  IconReasoning,
  IconWorkflow,
} from "../components/Icons";
import { EvidenceAccordion } from "../components/EvidenceAccordion";
import { ModelTracePanel } from "../components/ModelTracePanel";
import { ReportExportActions } from "../components/ReportExportActions";
import { PipelineBadge, StageStatusBadge, StatusPill } from "../components/StatusBadge";
import { reportCitations, reportText, sourceNameByDocumentId } from "./reportText";

function asRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

export function ReasoningWorkspace({
  platformModels,
  runtimeSnapshot,
  sessionRecords,
  onNavigate,
  onRecordSession,
}: {
  platformModels: PlatformModels | null;
  runtimeSnapshot: RuntimeSnapshot | null;
  sessionRecords: SessionExecutionRecord[];
  onNavigate: (workspace: WorkspaceId) => void;
  onRecordSession: (record: Omit<SessionExecutionRecord, "id" | "timestamp">) => void;
}) {
  const [task, setTask] = useState("");
  const [busyMode, setBusyMode] = useState<"" | "planning" | "executing">("");
  const [error, setError] = useState("");
  const [proposed, setProposed] = useState<ProposedPlan | null>(null);
  const [runResult, setRunResult] = useState<WorkflowRunResult | null>(null);

  const reasoningDefault = platformModels?.defaults.reasoning ?? null;
  const reasoningModelInfo = platformModels?.models.find((m) => m.model_id === reasoningDefault);
  const isResident =
    runtimeSnapshot?.status === "available" &&
    reasoningDefault !== null &&
    runtimeSnapshot.models.some((m) => m.model_id === reasoningDefault);

  const latestWorkflowReasoning = sessionRecords
    .filter((record) => record.status === "completed" && record.workspace === "unified")
    .flatMap((record) => (record.stages ?? []).map((stage) => ({ record, stage })))
    .find(
      ({ stage }) => stage.pipeline === "reasoning" && stage.status === "completed" && stage.output,
    );
  const workflowOutputRecord = asRecord(latestWorkflowReasoning?.stage.output) ?? {};
  const workflowSources = latestWorkflowReasoning?.record.sourceDocuments ?? [];
  const workflowSubject =
    workflowSources.map((source) => source.filename).join(", ") || "Reasoning analysis";

  async function createReasoningPlan(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!task.trim() || busyMode) return;
    setBusyMode("planning");
    setError("");
    setProposed(null);
    setRunResult(null);
    try {
      const plan = await api.createWorkflowPlan(task.trim(), [], [], []);
      setProposed(plan);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not create reasoning plan.");
    } finally {
      setBusyMode("");
    }
  }

  async function approveAndRun() {
    if (!proposed || busyMode) return;
    setBusyMode("executing");
    setError("");
    try {
      await api.approve(proposed.approval_id);
      const outcome = await api.executeWorkflowPlan(proposed.plan_id);
      setRunResult(outcome);
      onRecordSession({
        workspace: "reasoning",
        category: "reasoning",
        title: proposed.plan.summary || "Standalone reasoning",
        status: outcome.status === "cancelled" ? "failed" : outcome.status,
        summary:
          outcome.status === "completed"
            ? "Completed standalone reasoning task"
            : `Reasoning ${outcome.status}`,
        request_id: outcome.inference_trace[0]?.request_id ?? null,
        model_trace: outcome.inference_trace,
        stages: outcome.stages,
      });
    } catch (cause) {
      const msg = cause instanceof Error ? cause.message : "Reasoning execution failed.";
      setError(msg);
      onRecordSession({
        workspace: "reasoning",
        category: "reasoning",
        title: proposed.plan.summary || "Standalone reasoning",
        status: "failed",
        summary: msg,
        model_trace: [],
      });
    } finally {
      setBusyMode("");
    }
  }

  async function cancelRun() {
    if (!proposed) return;
    try {
      const snapshot = await api.cancelWorkflowExecution(proposed.plan_id);
      if (snapshot.result) setRunResult(snapshot.result);
      setBusyMode("");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not cancel reasoning task.");
    }
  }

  const standaloneRecord = asRecord(runResult?.final_result) ?? {};
  const standaloneText =
    typeof standaloneRecord.result === "string"
      ? standaloneRecord.result
      : typeof runResult?.final_result === "string"
        ? runResult.final_result
        : null;

  return (
    <div className="reasoning-workspace">
      {/* Standalone Reasoning Composer + Model Card */}
      <section className="workspace-hero">
        <form className="reasoning-composer" onSubmit={(event) => void createReasoningPlan(event)}>
          <span className="eyebrow-label">Reasoning Workspace</span>
          <h2>Ask a standalone reasoning question</h2>
          <p>
            Run natural-language analysis directly without uploading documents. SovereignAI builds a
            single-stage reasoning plan for your approval before running locally.
          </p>

          <label className="field" style={{ marginTop: 14 }}>
            <span className="field-label">Reasoning task</span>
            <textarea
              className="textarea"
              required
              minLength={3}
              maxLength={4000}
              disabled={Boolean(busyMode)}
              value={task}
              onChange={(event) => setTask(event.target.value)}
              placeholder="Example: Explain why bounded execution is useful for local AI workflows, and compare trade-offs with unbounded execution…"
            />
          </label>

          <div className="hero-actions">
            <button
              type="submit"
              className="btn btn-primary"
              disabled={Boolean(busyMode) || task.trim().length < 3}
            >
              {busyMode === "planning" ? (
                <>
                  <span className="spinner" />
                  <span>Preparing plan…</span>
                </>
              ) : (
                <>
                  <IconReasoning size={15} />
                  <span>Prepare Reasoning Task</span>
                  <IconArrowRight size={14} />
                </>
              )}
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => onNavigate("unified")}
            >
              <IconWorkflow size={15} />
              <span>Multi-Input Workflow</span>
            </button>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={() => onNavigate("documents")}
            >
              <IconDocument size={15} />
              <span>Document Q&amp;A</span>
            </button>
          </div>
        </form>

        <div className="reasoning-model-card">
          <div className="reasoning-model-head">
            <IconReasoning size={16} />
            <span className="eyebrow-label">Configured Reasoning Model</span>
          </div>
          <code className="reasoning-model-name">
            {reasoningDefault ?? "No default assigned"}
          </code>
          <div className="reasoning-model-stats">
            <div>
              <span className="meta-label">Installation</span>
              <StatusPill
                state={
                  reasoningModelInfo?.installed
                    ? "connected"
                    : platformModels
                      ? "disconnected"
                      : "checking"
                }
                label={
                  reasoningModelInfo?.installed
                    ? "Installed"
                    : platformModels
                      ? "Not installed"
                      : "Checking"
                }
              />
            </div>
            <div>
              <span className="meta-label">Memory Status</span>
              <StatusPill
                state={
                  runtimeSnapshot?.status === "available"
                    ? isResident
                      ? "connected"
                      : "unavailable"
                    : "checking"
                }
                label={
                  runtimeSnapshot?.status === "available"
                    ? isResident
                      ? "Resident"
                      : "Not resident"
                    : "Unavailable"
                }
              />
            </div>
          </div>
          {reasoningModelInfo?.estimated_vram_mib !== null &&
            reasoningModelInfo?.estimated_vram_mib !== undefined && (
              <p className="field-hint mono">
                Estimated VRAM: {reasoningModelInfo.estimated_vram_mib.toLocaleString()} MiB
              </p>
            )}
        </div>
      </section>

      {error && (
        <div className="notice-banner notice-danger" role="alert">
          <IconAlert size={15} />
          <span>{error}</span>
        </div>
      )}

      {/* Proposed Plan Review & Explicit Approval */}
      {proposed && (
        <section className="panel-section reasoning-plan-panel" aria-live="polite">
          <div className="workflow-graph-header">
            <div>
              <div className="workflow-meta-pills">
                <span className="eyebrow-label">Review &amp; Approve</span>
                {proposed.plan.stages.map((stage) => (
                  <PipelineBadge key={stage.stage_id} pipeline={stage.pipeline} />
                ))}
                {!runResult && (
                  <span className="badge badge-neutral mono">
                    Expires in {proposed.expires_in_seconds}s
                  </span>
                )}
              </div>
              <h3>{proposed.plan.summary}</h3>
            </div>

            {!runResult && busyMode !== "executing" && (
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => void approveAndRun()}
              >
                <IconLock size={14} />
                <span>Approve &amp; Run</span>
                <IconPlay size={14} />
              </button>
            )}
            {!runResult && busyMode === "executing" && (
              <div className="workflow-code-btn-group">
                <span className="badge badge-info">
                  <span className="spinner" /> Running locally…
                </span>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => void cancelRun()}
                >
                  Cancel
                </button>
              </div>
            )}
          </div>

          {runResult && (
            <div className="reasoning-result-box">
              <div className="section-head" style={{ marginTop: 14 }}>
                <div>
                  <span className="eyebrow-label">Reasoning Result</span>
                  <h3>Analysis</h3>
                </div>
                <StageStatusBadge status={runResult.status} />
              </div>

              {runResult.status === "completed" && standaloneText ? (
                <>
                  <div className="reasoning-answer-body">{standaloneText}</div>
                  <div style={{ marginTop: 14 }}>
                    <ReportExportActions
                      title={proposed.plan.summary || "Reasoning Analysis"}
                      content={reportText({
                        subject: "Standalone reasoning",
                        executiveSummary: standaloneText,
                      })}
                    />
                  </div>
                </>
              ) : runResult.status === "completed" ? (
                <pre className="code-block">
                  {JSON.stringify(runResult.final_result, null, 2)}
                </pre>
              ) : (
                <div className="notice-banner notice-danger" role="alert">
                  <IconAlert size={15} />
                  <span>
                    {runResult.stages.find((s) => s.error_message)?.error_message ??
                      "The reasoning task did not complete."}
                  </span>
                </div>
              )}

              {(() => {
                const rawCitations = Array.isArray(standaloneRecord.citations)
                  ? standaloneRecord.citations
                  : [];
                const rawRefs = Array.isArray(standaloneRecord.source_refs)
                  ? standaloneRecord.source_refs.filter((r): r is string => typeof r === "string")
                  : [];
                const count = rawCitations.length || rawRefs.length;
                if (count === 0) return null;
                return (
                  <EvidenceAccordion
                    countLabel={`${count} reference${count === 1 ? "" : "s"}`}
                  >
                    <ul className="evidence-ref-list">
                      {rawCitations.length > 0
                        ? rawCitations.map((item, idx) => {
                            const c = asRecord(item) ?? {};
                            const id = String(c.evidence_id ?? c.source_ref ?? `source-${idx + 1}`);
                            const detail =
                              typeof c.excerpt === "string"
                                ? c.excerpt
                                : typeof c.text === "string"
                                  ? c.text
                                  : id;
                            return (
                              <li key={id}>
                                <code className="mono">{id}</code>
                                <span>{detail}</span>
                              </li>
                            );
                          })
                        : rawRefs.map((ref) => (
                            <li key={ref}>
                              <code className="mono">{ref}</code>
                            </li>
                          ))}
                    </ul>
                  </EvidenceAccordion>
                );
              })()}

              <details className="trace-accordion">
                <summary className="details-summary">
                  Model Orchestration Trace ({runResult.inference_trace.length})
                </summary>
                <ModelTracePanel events={runResult.inference_trace} />
              </details>
            </div>
          )}
        </section>
      )}

      <div className="boundary-grid">
        {latestWorkflowReasoning && (
          <section className="panel-section">
            <div className="section-head">
              <div>
                <span className="eyebrow-label">Completed Workflow Reasoning</span>
                <h3>{latestWorkflowReasoning.record.title}</h3>
              </div>
            </div>
            <p>{latestWorkflowReasoning.record.summary}</p>
            {Array.isArray(workflowOutputRecord.citations) &&
              workflowOutputRecord.citations.length > 0 && (
                <EvidenceAccordion
                  countLabel={`${workflowOutputRecord.citations.length} reference${workflowOutputRecord.citations.length === 1 ? "" : "s"}`}
                >
                  <ul className="evidence-ref-list">
                    {workflowOutputRecord.citations.map((item, idx) => {
                      const c = asRecord(item) ?? {};
                      const id = String(c.evidence_id ?? c.source_ref ?? `source-${idx + 1}`);
                      const page = c.page_number !== undefined ? `Page ${String(c.page_number)}` : "";
                      const detail = [
                        page,
                        typeof c.excerpt === "string" ? c.excerpt : "",
                      ]
                        .filter(Boolean)
                        .join(" — ");
                      return (
                        <li key={id}>
                          <code className="mono">{id}</code>
                          <span>{detail || id}</span>
                        </li>
                      );
                    })}
                  </ul>
                </EvidenceAccordion>
              )}
            <ReportExportActions
              title={latestWorkflowReasoning.record.title}
              content={reportText({
                subject: workflowSubject,
                executiveSummary:
                  typeof workflowOutputRecord.result === "string"
                    ? workflowOutputRecord.result
                    : undefined,
                structuredAnalysis: {
                  key_metrics: workflowOutputRecord.key_metrics ?? workflowOutputRecord.metrics,
                  comparisons: workflowOutputRecord.comparisons,
                  calculations: workflowOutputRecord.calculations,
                  findings: workflowOutputRecord.findings,
                },
                citations: reportCitations(
                  workflowOutputRecord.citations,
                  sourceNameByDocumentId(workflowSources),
                ),
              })}
            />
          </section>
        )}

        <section className="panel-section">
          <div className="section-head">
            <div>
              <span className="eyebrow-label">Capabilities</span>
              <h3>Reasoning Capabilities</h3>
            </div>
            <IconCheck size={16} />
          </div>
          <ul className="boundary-items">
            <li>
              <strong>Standalone analytical reasoning</strong>
              <p>
                Answer open-ended questions, evaluate trade-offs, and structure explanations locally
                without requiring uploaded documents.
              </p>
            </li>
            <li>
              <strong>Evidence-grounded synthesis</strong>
              <p>
                Synthesize findings across Document and Vision stages inside Unified Workspace
                workflows while preserving declared source references.
              </p>
            </li>
            <li>
              <strong>Document Q&amp;A &amp; summaries</strong>
              <p>
                Answer targeted document questions with page references and abstain when supporting
                evidence is insufficient.
              </p>
            </li>
          </ul>
        </section>

        <section className="panel-section">
          <div className="section-head">
            <div>
              <span className="eyebrow-label">Governance</span>
              <h3>Platform Safeguards</h3>
            </div>
            <IconLock size={16} />
          </div>
          <ul className="boundary-items">
            <li>
              <strong>Human approval before execution</strong>
              <p>
                Every standalone reasoning task and multi-stage workflow requires explicit approval
                before local model execution begins.
              </p>
            </li>
            <li>
              <strong>Source-reference validation for attached workflows</strong>
              <p>
                When documents or images are attached in Unified Workspace, reasoning outputs are
                validated against exact upstream references.
              </p>
            </li>
            <li>
              <strong>Model orchestration trace</strong>
              <p>
                Every inference records the selected model, duration, and point-in-time memory
                status.
              </p>
            </li>
          </ul>
        </section>
      </div>

      <p className="field-hint">
        AI-generated conclusions should always be reviewed carefully; when working with confidential
        documents, verify claims against the cited source pages.
      </p>
    </div>
  );
}
