import { useCallback, useEffect, useState } from "react";
import type {
  ExecutionDetail,
  ExecutionStageRecord,
  PersistedExecutionEvent,
  RuntimeSnapshot,
  SessionExecutionRecord,
} from "../types/api";
import type { ConfirmRequest } from "../components/ConfirmDialog";
import { IconAudit, IconLock } from "../components/Icons";
import {
  ModelTraceGroupEntry,
  ModelTracePanel,
  groupModelTraces,
  type TraceGroup,
} from "../components/ModelTracePanel";
import { PipelineBadge, StageStatusBadge, formatTime } from "../components/StatusBadge";
import { api } from "../api/client";

function historyBadgeStatus(outcome: string): string {
  if (outcome === "completed" || outcome === "allowed" || outcome === "approval_granted") {
    return "completed";
  }
  if (outcome === "failed" || outcome === "denied" || outcome === "validation_failed") {
    return "failed";
  }
  return "skipped";
}

function stageMatchesNonInferenceCapture(
  stageId: string,
  captureStage: string,
  captureKind: string,
): boolean {
  // Prompt/raw/parsed inference payloads are shown under Grouped Model Traces.
  if (
    captureKind === "prompt_template" ||
    captureKind === "assembled_prompt" ||
    captureKind === "raw_response" ||
    captureKind === "parsed_result"
  ) {
    return false;
  }
  if (stageId === captureStage) return true;
  if (stageId.startsWith(`${captureStage}.`) || captureStage.startsWith(`${stageId}.`)) return true;
  if (stageId === "document.answer" && captureStage === "document") return true;
  if (stageId === "vision.analyze" && captureStage === "vision") return true;
  if (stageId.startsWith("coding.") && captureStage.startsWith("coding")) return true;
  if (stageId === "reasoning.synthesize" && captureStage === "reasoning") return true;
  return false;
}

export type UnifiedTimelineItem =
  | {
      kind: "stage";
      timestamp: string;
      sortRank: number;
      order: number;
      stage: ExecutionStageRecord;
    }
  | {
      kind: "model_group";
      timestamp: string;
      sortRank: number;
      order: number;
      group: TraceGroup;
    };

export function filterExecutionTimelineStages(
  stages: ExecutionDetail["stages"],
  modelTrace: ExecutionDetail["model_trace"] = [],
): ExecutionDetail["stages"] {
  const tracedPipelines = new Set((modelTrace ?? []).map((item) => item.pipeline));
  // Exclude per-call inference.* audit events and redundant *.inference diagnostic events
  // already represented as grouped model calls in the unified timeline.
  return stages.filter((stage) => {
    if (stage.event_type === "audit_event" && stage.stage_id.startsWith("inference.")) {
      return false;
    }
    if (
      stage.event_type === "operational_stage" &&
      stage.stage_id.endsWith(".inference") &&
      stage.outcome !== "failed"
    ) {
      const pipeline = stage.stage_id.split(".", 1)[0];
      if (tracedPipelines.has(pipeline as "document" | "vision" | "coding" | "reasoning")) {
        return false;
      }
    }
    return true;
  });
}

export function buildUnifiedTimeline(executionDetail: ExecutionDetail): UnifiedTimelineItem[] {
  const items: UnifiedTimelineItem[] = [];
  const filteredStages = filterExecutionTimelineStages(
    executionDetail.stages,
    executionDetail.model_trace,
  );
  filteredStages.forEach((stage, index) => {
    const isCompletionAudit =
      stage.event_type === "audit_event" &&
      (stage.outcome === "completed" || stage.outcome === "failed");
    items.push({
      kind: "stage",
      timestamp: stage.timestamp,
      sortRank: stage.event_type === "audit_event" ? (isCompletionAudit ? 3 : 0) : 2,
      order: index,
      stage,
    });
  });

  const groups = groupModelTraces(executionDetail.model_trace ?? []);
  groups.forEach((group, index) => {
    const first = group.calls[0].event;
    items.push({
      kind: "model_group",
      timestamp: first.inference_started_at ?? first.completed_at,
      sortRank: 1,
      order: filteredStages.length + index,
      group,
    });
  });

  items.sort((a, b) => {
    const timeDiff = Date.parse(a.timestamp) - Date.parse(b.timestamp);
    if (!Number.isNaN(timeDiff) && timeDiff !== 0) return timeDiff;
    if (a.sortRank !== b.sortRank) return a.sortRank - b.sortRank;
    return a.order - b.order;
  });

  return items;
}

export function ExecutionDetailView({
  executionDetail,
}: {
  executionDetail: ExecutionDetail;
}) {
  const timelineItems = buildUnifiedTimeline(executionDetail);
  const hasModelGroups = timelineItems.some((item) => item.kind === "model_group");

  return (
    <div className="audit-detail-panel" style={{ marginTop: "1rem" }}>
      <div className="audit-detail-head">
        <div>
          <span className="eyebrow-label">Execution Overview</span>
          <h4>{executionDetail.overview.label ?? executionDetail.overview.action}</h4>
        </div>
        <StageStatusBadge status={historyBadgeStatus(executionDetail.overview.outcome)} />
      </div>
      <dl className="doc-meta-grid" style={{ marginBottom: "0.75rem" }}>
        <div>
          <dt>Execution ID</dt>
          <dd className="mono">{executionDetail.overview.execution_id ?? executionDetail.overview.request_id}</dd>
        </div>
        <div>
          <dt>Started</dt>
          <dd className="mono">{formatTime(executionDetail.overview.timestamp)}</dd>
        </div>
        <div>
          <dt>Execution Duration</dt>
          <dd className="mono">
            {executionDetail.overview.duration_ms === null
              ? "—"
              : `${(executionDetail.overview.duration_ms / 1000).toFixed(2)}s`}
          </dd>
        </div>
        {executionDetail.model_trace && executionDetail.model_trace.length > 0 && (
          <div>
            <dt>Cumulative Inference</dt>
            <dd className="mono">
              {(
                executionDetail.model_trace.reduce(
                  (sum, item) => sum + (item.duration_ms ?? 0),
                  0,
                ) / 1000
              ).toFixed(2)}
              s ({executionDetail.model_trace.length}{" "}
              {executionDetail.model_trace.length === 1 ? "call" : "calls"})
            </dd>
          </div>
        )}
        <div>
          <dt>Models</dt>
          <dd className="mono">
            {executionDetail.overview.models && executionDetail.overview.models.length > 0
              ? executionDetail.overview.models.join(", ")
              : "—"}
          </dd>
        </div>
        <div>
          <dt>Detailed Capture</dt>
          <dd>
            {executionDetail.overview.detailed_capture_enabled
              ? `Enabled (expires ${formatTime(executionDetail.overview.capture_expires_at)})`
              : "Not enabled (metadata only)"}
          </dd>
        </div>
      </dl>

      <div className="audit-stages-list">
        <span className="meta-label">Execution Timeline ({timelineItems.length} steps)</span>
        {timelineItems.map((item, idx) => {
          if (item.kind === "model_group") {
            return (
              <div key={`model-${item.group.key}-${idx}`} className="trace-timeline">
                <ModelTraceGroupEntry
                  group={item.group}
                  captureEvents={executionDetail.capture?.events}
                />
              </div>
            );
          }
          const { stage } = item;
          const matchedCaptures = executionDetail.capture
            ? executionDetail.capture.events.filter((ce) =>
                stageMatchesNonInferenceCapture(stage.stage_id, ce.stage, ce.kind),
              )
            : [];
          return (
            <details key={`${stage.stage_id}-${idx}`} className="trace-accordion">
              <summary>
                <code className="mono">{stage.stage_id}</code> · {stage.outcome}
                {stage.duration_ms !== null ? ` · ${(stage.duration_ms / 1000).toFixed(2)}s` : ""}
                {stage.model_id ? ` · ${stage.model_id}` : ""}
                {stage.error_category ? ` · ${stage.error_category}` : ""}
                {" · "}
                {formatTime(stage.timestamp)}
              </summary>
              <div style={{ padding: "0.5rem 0.75rem" }}>
                {stage.counts && Object.keys(stage.counts).length > 0 && (
                  <div className="mono muted-text">Counts: {JSON.stringify(stage.counts)}</div>
                )}
                {stage.details && (
                  <div className="mono muted-text">Metadata: {JSON.stringify(stage.details)}</div>
                )}
                {matchedCaptures.length > 0 && (
                  <div style={{ marginTop: "0.5rem" }}>
                    {matchedCaptures.map((capEv, capIdx) => (
                      <details key={`${capEv.stage}-${capIdx}`} className="trace-accordion">
                        <summary>
                          {capEv.stage} · {capEv.kind} · {formatTime(capEv.timestamp)}
                        </summary>
                        <pre className="code-block">
                          {typeof capEv.value === "string"
                            ? capEv.value
                            : JSON.stringify(capEv.value, null, 2)}
                        </pre>
                      </details>
                    ))}
                  </div>
                )}
              </div>
            </details>
          );
        })}
        {hasModelGroups && (
          <p className="trace-caveat">
            Model memory status reflects point-in-time checks and does not confirm exact load or
            unload events. Inference call counts reflect distinct model invocations recorded by the
            router.
          </p>
        )}
      </div>

      {!executionDetail.capture && (
        <p className="field-hint" style={{ marginTop: "0.75rem" }}>
          Detailed content was not captured for this execution (metadata-only trace shown above).
        </p>
      )}
    </div>
  );
}

export function ExecutionAuditWorkspace({
  sessionRecords,
  runtimeSnapshot,
  onClearSessionRecords,
  onRequestConfirm,
}: {
  sessionRecords: SessionExecutionRecord[];
  runtimeSnapshot: RuntimeSnapshot | null;
  onClearSessionRecords?: () => void;
  onRequestConfirm?: (request: ConfirmRequest) => void;
}) {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [history, setHistory] = useState<PersistedExecutionEvent[]>([]);
  const [selectedHistoryId, setSelectedHistoryId] = useState<string | null>(null);
  const [executionDetail, setExecutionDetail] = useState<ExecutionDetail | null>(null);
  const [captureMessage, setCaptureMessage] = useState("");
  const [captureError, setCaptureError] = useState("");
  const [busy, setBusy] = useState(false);
  const selectedRecord =
    sessionRecords.find((item) => item.id === selectedId) ?? sessionRecords[0] ?? null;

  const loadHistory = useCallback(async () => {
    try {
      const result = await api.executionHistory();
      setHistory(result.records);
    } catch {
      setHistory([]);
    }
  }, []);

  useEffect(() => {
    void loadHistory();
  }, [loadHistory, sessionRecords.length]);

  const inspectExecution = useCallback(async (executionId: string) => {
    setSelectedHistoryId(executionId);
    setBusy(true);
    setExecutionDetail(null);
    setCaptureMessage("");
    setCaptureError("");
    try {
      const detail = await api.executionDetail(executionId);
      setExecutionDetail(detail);
    } catch (cause) {
      setExecutionDetail(null);
      setCaptureError(
        cause instanceof Error ? cause.message : "Execution details could not be loaded.",
      );
    } finally {
      setBusy(false);
    }
  }, []);

  async function performClearCaptures() {
    setBusy(true);
    setCaptureMessage("");
    setCaptureError("");
    try {
      const result = await api.clearExecutionCaptures();
      if (selectedHistoryId) {
        try {
          setExecutionDetail(await api.executionDetail(selectedHistoryId));
        } catch {
          setExecutionDetail(null);
        }
      } else {
        setExecutionDetail(null);
      }
      await loadHistory();
      setCaptureMessage(
        result.cleared_captures > 0
          ? `Deleted ${result.cleared_captures} local detailed execution capture${result.cleared_captures === 1 ? "" : "s"}. Execution history, diagnostics, and security audit records were preserved.`
          : "No local detailed execution captures were stored.",
      );
    } catch (cause) {
      setCaptureError(
        cause instanceof Error ? cause.message : "Detailed captures could not be cleared.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function performClearAllObservability() {
    setBusy(true);
    setCaptureMessage("");
    setCaptureError("");
    try {
      const result = await api.clearAllObservabilityData();
      setHistory([]);
      setSelectedHistoryId(null);
      setSelectedId(null);
      setExecutionDetail(null);
      onClearSessionRecords?.();
      setCaptureMessage(
        `Cleared all local observability data: ${result.cleared_captures} capture(s), ${result.cleared_diagnostic_events} diagnostic event(s), and ${result.cleared_audit_events} audit/history record(s).`,
      );
    } catch (cause) {
      setCaptureError(
        cause instanceof Error ? cause.message : "Observability data could not be cleared.",
      );
    } finally {
      setBusy(false);
    }
  }

  function clearCaptures() {
    if (onRequestConfirm) {
      onRequestConfirm({
        title: "Clear detailed execution captures?",
        description:
          "This permanently deletes all opted-in detailed execution captures for your local account. Execution-history metadata, operational diagnostics, and security audit records are preserved.",
        confirmLabel: "Clear Detailed Captures",
        tone: "danger",
        onConfirm: performClearCaptures,
      });
      return;
    }
    if (!window.confirm("Delete all local detailed execution captures?")) return;
    void performClearCaptures();
  }

  function clearAllObservability() {
    if (onRequestConfirm) {
      onRequestConfirm({
        title: "Permanently delete ALL observability data?",
        description:
          "This permanently deletes all detailed execution captures, execution-history metadata, operational diagnostic logs, AND the local security audit trail for this account. This action cannot be undone.",
        confirmLabel: "Delete All Observability Data",
        tone: "danger",
        onConfirm: performClearAllObservability,
      });
      return;
    }
    if (
      !window.confirm(
        "Permanently delete ALL observability data including detailed captures, execution history, operational diagnostics, and security audit records?",
      )
    ) {
      return;
    }
    void performClearAllObservability();
  }

  return (
    <div className="audit-workspace">
      <p className="workspace-lead">
        Inspect logical executions, pipeline stage timelines, model orchestration traces, and opted-in
        detailed captures. All observability records are stored locally.
      </p>

      {/* Live Backend Execution Activity */}
      <section className="panel-section">
        <div className="section-head">
          <div>
            <span className="eyebrow-label">Live Activity</span>
            <h3>Current backend execution activity</h3>
          </div>
          <span className="mono muted-text">
            {runtimeSnapshot?.status === "available"
              ? `Observed ${formatTime(runtimeSnapshot.observed_at)}`
              : "Runtime unavailable"}
          </span>
        </div>

        <div className="audit-live-grid">
          <div className="audit-live-box">
            <span className="meta-label">Active Inferences</span>
            {runtimeSnapshot?.status === "available" &&
            runtimeSnapshot.activity.active_inferences.length > 0 ? (
              runtimeSnapshot.activity.active_inferences.map((inf) => (
                <div className="audit-live-row" key={`${inf.request_id}-${inf.started_at}`}>
                  <PipelineBadge pipeline={inf.pipeline} />
                  <code className="mono">{inf.model_id}</code>
                  <span className="mono muted-text">{formatTime(inf.started_at)}</span>
                </div>
              ))
            ) : (
              <p className="empty-inline">No active router inference at last poll.</p>
            )}
          </div>

          <div className="audit-live-box">
            <span className="meta-label">Last Traced Inference</span>
            {runtimeSnapshot?.status === "available" && runtimeSnapshot.activity.last_inference ? (
              <div className="audit-live-row">
                <PipelineBadge pipeline={runtimeSnapshot.activity.last_inference.pipeline} />
                <code className="mono">
                  {runtimeSnapshot.activity.last_inference.model_id ?? "No model selected"}
                </code>
                <StageStatusBadge status={runtimeSnapshot.activity.last_inference.status} />
                {runtimeSnapshot.activity.last_inference.duration_ms !== null && (
                  <span className="mono muted-text">
                    {(runtimeSnapshot.activity.last_inference.duration_ms / 1000).toFixed(2)}s
                  </span>
                )}
              </div>
            ) : (
              <p className="empty-inline">No completed inference reported by runtime snapshot.</p>
            )}
          </div>
        </div>
      </section>

      <section className="panel-section">
        <div className="section-head">
          <div>
            <span className="eyebrow-label">Persisted Executions</span>
            <h3>Local execution history</h3>
          </div>
          <div className="workflow-code-btn-group">
            <span className="count-pill mono">{history.length} executions</span>
            <button type="button" className="btn btn-ghost btn-sm" onClick={() => void loadHistory()}>
              Refresh
            </button>
            <button type="button" className="btn btn-secondary btn-sm" disabled={busy} onClick={() => clearCaptures()}>
              Clear Detailed Captures
            </button>
            <button type="button" className="btn btn-ghost btn-sm" disabled={busy} onClick={() => clearAllObservability()}>
              Clear All Observability Data
            </button>
          </div>
        </div>
        <p className="field-hint">
          One row per logical execution. Click <strong>Inspect</strong> to view stage timelines and any
          opted-in detailed capture. Security audit records (configuration/auth events) remain separate.
        </p>
        {captureError && (
          <div className="notice-banner notice-danger" role="alert">
            <span>{captureError}</span>
          </div>
        )}
        {captureMessage && (
          <div className="notice-banner notice-success" role="status">
            <span>{captureMessage}</span>
          </div>
        )}
        {history.length === 0 ? (
          <p className="empty-inline">No persisted AI executions are available.</p>
        ) : (
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Execution</th>
                  <th>Pipeline</th>
                  <th>Outcome</th>
                  <th>Model</th>
                  <th>Duration</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {[...history].reverse().map((event) => {
                  const execId = event.execution_id ?? event.request_id;
                  return (
                    <tr
                      key={execId}
                      className={selectedHistoryId === execId ? "row-selected" : ""}
                    >
                      <td className="mono">{formatTime(event.timestamp)}</td>
                      <td>
                        <code className="mono">{execId.slice(0, 8)}…</code>
                        <div className="mono muted-text">
                          {event.has_detailed_capture ? "Detailed capture" : "Metadata only"}
                        </div>
                      </td>
                      <td>
                        <strong>{event.label ?? event.pipeline ?? event.action}</strong>
                      </td>
                      <td>
                        <StageStatusBadge status={historyBadgeStatus(event.outcome)} />
                      </td>
                      <td className="mono">{event.model_id ?? "—"}</td>
                      <td className="mono">
                        {event.duration_ms === null ? "—" : `${(event.duration_ms / 1000).toFixed(2)}s`}
                      </td>
                      <td>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          disabled={busy}
                          onClick={() => void inspectExecution(execId)}
                        >
                          Inspect
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        {executionDetail && <ExecutionDetailView executionDetail={executionDetail} />}
      </section>

      {/* Current-Session Execution Traces */}
      <section className="panel-section">
        <div className="section-head">
          <div>
            <span className="eyebrow-label">Current Browser Session</span>
            <h3>Session execution traces</h3>
          </div>
          <span className="count-pill mono">{sessionRecords.length} recorded</span>
        </div>

        {sessionRecords.length === 0 ? (
          <div className="empty-panel">
            <IconAudit size={24} />
            <strong>No executions recorded in this session yet</strong>
            <p>
              Visible execution history is scoped to the current browser session. Run a Unified
              Workflow, Document query, Vision analysis, or Coding operation to inspect model
              selection, timing, and stage outcomes here.
            </p>
          </div>
        ) : (
          <div className="audit-split">
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>Category</th>
                    <th>Operation</th>
                    <th>Outcome</th>
                    <th>Traces</th>
                  </tr>
                </thead>
                <tbody>
                  {sessionRecords.map((record) => {
                    const isSelected = selectedRecord?.id === record.id;
                    return (
                      <tr
                        key={record.id}
                        className={isSelected ? "row-selected" : ""}
                        onClick={() => {
                          setSelectedId(record.id);
                          setExecutionDetail(null);
                          setCaptureMessage("");
                          setCaptureError("");
                        }}
                        style={{ cursor: "pointer" }}
                      >
                        <td className="mono">{formatTime(record.timestamp)}</td>
                        <td>
                          <span className="badge badge-neutral mono">{record.category}</span>
                        </td>
                        <td>
                          <strong>{record.title}</strong>
                        </td>
                        <td>
                          <StageStatusBadge status={record.status} />
                        </td>
                        <td className="mono">{record.model_trace.length}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {selectedRecord && (
              <div className="audit-detail-panel">
                <div className="audit-detail-head">
                  <div>
                    <span className="eyebrow-label">{selectedRecord.category}</span>
                    <h4>{selectedRecord.title}</h4>
                  </div>
                  <StageStatusBadge status={selectedRecord.status} />
                </div>
                <p className="audit-detail-summary">{selectedRecord.summary}</p>
                {selectedRecord.request_id && (
                  <div className="mono muted-text">Execution ID: {selectedRecord.request_id}</div>
                )}

                {selectedRecord.stages && selectedRecord.stages.length > 0 && (
                  <div className="audit-stages-list">
                    <span className="meta-label">Workflow stage outcomes</span>
                    {selectedRecord.stages.map((stage) => (
                      <div className="audit-stage-row" key={stage.stage_id}>
                        <PipelineBadge pipeline={stage.pipeline} />
                        <code className="mono">{stage.stage_id}</code>
                        <StageStatusBadge status={stage.status} />
                        {stage.error_code && (
                          <code className="runtime-err-code">{stage.error_code}</code>
                        )}
                      </div>
                    ))}
                  </div>
                )}

                <div className="audit-trace-section">
                  <span className="meta-label">Model Orchestration Trace</span>
                  <ModelTracePanel events={selectedRecord.model_trace} />
                </div>
                <div className="workflow-code-btn-group">
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={busy || !selectedRecord.request_id}
                    onClick={() => {
                      if (selectedRecord.request_id) {
                        void inspectExecution(selectedRecord.request_id);
                      }
                    }}
                  >
                    {busy ? "Loading…" : "Inspect execution & capture"}
                  </button>
                </div>
              </div>
            )}
          </div>
        )}
      </section>

      {/* Governance & Local Audit Storage */}
      <section className="panel-section">
        <div className="section-head">
          <div>
            <span className="eyebrow-label">Governance &amp; Provenance</span>
            <h3>Active execution controls</h3>
          </div>
          <IconLock size={15} />
        </div>
        <div className="controls-grid">
          <div className="control-cell">
            <strong>Policy-Gated Tool Gateway</strong>
            <p>
              Registered <code>document.search</code> operations run behind deny-by-default policy
              decisions inside isolated workers.
            </p>
          </div>
          <div className="control-cell">
            <strong>One-Use Human Approvals</strong>
            <p>
              Document deletion, artifact rendering, model removal, and Unified Workflow execution
              require explicit one-use approvals.
            </p>
          </div>
          <div className="control-cell">
            <strong>Private Local Audit Storage</strong>
            <p>
              Policy decisions, approvals, and inference metadata are persisted locally in private
              JSONL audit files without storing raw prompts or document contents.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
